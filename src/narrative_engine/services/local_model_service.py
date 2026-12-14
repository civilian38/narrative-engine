from collections import deque
import inspect
import json
import asyncio
import os
from dataclasses import dataclass, field
from itertools import count
import logging
from typing import Any, Callable, Iterator, AsyncIterator
from pydantic import TypeAdapter, BaseModel, ValidationError
import socket
import httpx
from openai import AsyncOpenAI

from narrative_engine.config import MAX_TOKENS, MAX_CONCURRENCY
from narrative_engine.exceptions import (
    InvalidModelResponseError,
    InvalidOperationError, ExceedMaxRetriesError, ExternalServiceError,
)
from narrative_engine.domain.schemas.llm_io import (
    StoryContentItem,
    StoryCreationResponse,
    CharacterUpdateResponse,
    StreamQueueItemType,
    StreamQueueItem,
    CharacterMemorySummaryResponse,
    StorySummaryResponse,
)
from narrative_engine.domain.database import Database
from narrative_engine.prompts import PromptPack, resolve_prompt_pack
from narrative_engine.services.llm_service import LLMService

from narrative_engine.llama_server_manager import ensure_llama_server


logger = logging.getLogger(__name__)
RETRY_PRIORITY = 1
SUMMARY_PRIORITY = 2
USER_INPUT_PRIORITY = 3

def find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return s.getsockname()[1]

class StreamJsonParser:
    """Incrementally parse streamed story JSON, yielding validated content items.

    Buffers the full stream so :meth:`finish` can validate the complete response.
    """

    def __init__(
        self,
        validation_context: Any | None = None,
    ):
        """Initialize the parser with an optional Pydantic validation context."""
        self.stack: list[str] = []
        self.raw_response: list[str] = []
        self.in_string = False
        self.escaped = False

        self.content_adapter = TypeAdapter(StoryContentItem)
        self.validation_context = validation_context

    def stream_in(
        self,
        chunk: str,
    ) -> Iterator[StoryContentItem]:
        """Consume a streamed text chunk and yield any completed story content items.

        Raises:
            InvalidModelResponseError: On malformed JSON or an invalid content item.
        """
        self.raw_response.append(chunk)

        for c in chunk:

            # Ignore JSON structural characters inside strings.
            if self.in_string:
                self.stack[-1] += c

                if self.escaped:
                    self.escaped = False
                elif c == "\\":
                    self.escaped = True
                elif c == '"':
                    self.in_string = False

                continue

            # Handle the beginning of a string.
            if c == '"':
                if self.stack:
                    self.stack[-1] += c
                    self.in_string = True
                continue

            # Handle the beginning of an object or array.
            if c in {"{", "["}:
                self.stack.append(c)
                continue

            # Handle the end of an object or array.
            if c in {"}", "]"}:
                if not self.stack:
                    raise InvalidModelResponseError(
                        "Unexpected JSON closing delimiter."
                    )

                expected = "{" if c == "}" else "["

                if self.stack[-1][0] != expected:
                    raise InvalidModelResponseError(
                        "Mismatched JSON delimiters."
                    )

                self.stack[-1] += c
                popped = self.stack.pop()

                # Append the completed structure to its parent object or array.
                if self.stack:
                    self.stack[-1] += popped

                # Validate only nested objects, excluding the root object.
                if c == "}" and self.stack:
                    try:
                        data = json.loads(popped)
                    except json.JSONDecodeError as e:
                        raise InvalidModelResponseError(
                            f"The model returned malformed JSON: {e.msg} at character {e.pos}."
                        ) from e

                    if isinstance(data, dict):
                        kind = data.get("kind")

                        if kind in {"Narration", "Dialogue"}:
                            try:
                                yield self.content_adapter.validate_python(
                                    data,
                                    context=self.validation_context,
                                )
                            except ValidationError as e:
                                error_summary = "; ".join(
                                    f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}"
                                    for err in e.errors()
                                )
                                raise InvalidModelResponseError(
                                    f"The model returned invalid story content: {error_summary}"
                                ) from e

                continue

            # Append ordinary characters to the current structure.
            if self.stack:
                self.stack[-1] += c

    def finish(self) -> StoryCreationResponse:
        """Validate and return the buffered story response.

        Raises:
            InvalidModelResponseError: If the JSON document is incomplete.
            InvalidOperationError: If no chunks were received.
            pydantic.ValidationError: If the document fails schema validation.
        """
        if self.stack or self.in_string:
            raise InvalidModelResponseError(
                "The model response ended before the JSON document was complete."
            )

        if not self.raw_response:
            raise InvalidOperationError(
                "chunk response not executed"
            )

        return StoryCreationResponse.model_validate_json(
            "".join(self.raw_response),
            context=self.validation_context,
        )


_TASK_SEQUENCE = count()


@dataclass
class QueueTask:
    priority: int
    sequence: int = field(
        default_factory=_TASK_SEQUENCE.__next__,
        init=False,
        repr=False,
        compare=False,
    )

    def __lt__(self, other: "QueueTask") -> bool:
        return (self.priority, self.sequence) < (other.priority, other.sequence)

    async def fail(self, exc: Exception) -> None:
        pass


@dataclass
class LLMTask(QueueTask):
    user_input: str
    response_model: type[BaseModel]
    error_history: str
    validation_context: Any | None = None
    retry_count: int = 0
    max_retries: int = 3


@dataclass(kw_only=True)
class StoryCreationTask(LLMTask):
    session_narrative_id: int
    prompt: str | None
    stream_queue: asyncio.Queue[StreamQueueItem]

    async def fail(self, exc: Exception) -> None:
        await self.stream_queue.put(
            StreamQueueItem(type=StreamQueueItemType.error_fail, content=None)
        )


@dataclass(kw_only=True)
class GeneralTask(LLMTask):
    future: asyncio.Future[Any]
    max_tokens: int | None = None
    temperature: float | None = None
    repeat_penalty: float | None = None

    async def fail(self, exc: Exception) -> None:
        if not self.future.done():
            self.future.set_exception(exc)


@dataclass(kw_only=True)
class SummaryStoryTask:
    prompt: str
    new_cutoff_index: int
    session_narrative_id: int
    response_model: type[StorySummaryResponse] = StorySummaryResponse
    validation_context: Any | None = None
    max_retries: int = 3


@dataclass(kw_only=True)
class SummaryCharacterMemoryTask:
    prompt: str
    new_cutoff_index: int
    character_id: int
    response_model: type[CharacterMemorySummaryResponse] = CharacterMemorySummaryResponse
    validation_context: Any | None = None
    max_retries: int = 3


@dataclass(kw_only=True)
class SummaryTask(QueueTask):
    story_task: SummaryStoryTask | None = None
    memory_tasks: list[SummaryCharacterMemoryTask] = field(default_factory=list)


class LocalModelService:
    """Run local GGUF inference via a priority worker queue with atomic DB commits.

    Streams story items as they arrive, runs involved character updates and
    post-turn compaction summaries concurrently up to ``max_concurrency``, and
    commits all turn and character changes together after validation.
    """

    def __init__(
        self,
        database: Database,
        model_path: str,
        n_gpu_layers: int,
        n_ctx: int,
        apply_kv_q8_quantization: bool = True,
        enable_thinking: bool = False,
        max_tokens: int = MAX_TOKENS,
        max_concurrency: int = MAX_CONCURRENCY,
        verbose: bool = False,
        temperature: float = 0.8,
        repeat_penalty: float = 1.1,
        language: str | None = None,
        prompt_pack: PromptPack | None = None,
    ):
        """Configure the local llama-server client and initialize the prompt service and task queue.

        ``prompt_pack`` takes precedence over ``language`` when provided.
        """
        if (
            isinstance(max_concurrency, bool)
            or not isinstance(max_concurrency, int)
            or max_concurrency < 1
        ):
            raise ValueError("max_concurrency must be a positive integer.")

        self._worker_task: asyncio.Task | None = None
        self.prompt_pack = resolve_prompt_pack(
            language=language,
            prompt_pack=prompt_pack,
        )
        self.database = database

        self.llm_service = LLMService(database, prompt_pack=self.prompt_pack)
        self.task_queue: asyncio.PriorityQueue[QueueTask] = asyncio.PriorityQueue()

        self._apply_kv_q8_quantization = apply_kv_q8_quantization
        self._enable_thinking = enable_thinking
        self.port = find_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.client = AsyncOpenAI(
            base_url=f"{self.base_url}/v1",
            api_key="not-needed"
        )
        self._sync_http = httpx.Client(base_url=self.base_url, timeout=30.0)

        self.n_ctx = n_ctx
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.repeat_penalty = repeat_penalty
        self.max_concurrency = max_concurrency
        self._model_path = model_path
        self._n_gpu_layers = n_gpu_layers
        self._verbose = verbose

        self._server_proc: asyncio.subprocess.Process | None = None
        self._stderr_lines: deque[str] = deque(maxlen=200)
        self._stderr_task: asyncio.Task | None = None

    async def _drain_server_stderr(self) -> None:
        proc = self._server_proc
        if proc is None or proc.stderr is None:
            return
        try:
            while True:
                line = await proc.stderr.readline()
                if not line:
                    break
                decoded = line.decode("utf-8", errors="replace").rstrip()
                self._stderr_lines.append(decoded)
                if self._verbose:
                    logger.info("[llama-server] %s", decoded)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("Error while reading llama-server stderr.", exc_info=True)

    async def _wait_for_server_ready(self, timeout: float = 60.0):
        async with httpx.AsyncClient() as client:
            deadline = asyncio.get_running_loop().time() + timeout
            while asyncio.get_running_loop().time() < deadline:
                if self._server_proc and self._server_proc.returncode is not None:
                    if self._stderr_task is not None:
                        await asyncio.gather(
                            asyncio.wait_for(self._stderr_task, timeout=1.0),
                            return_exceptions=True,
                        )
                    err_msg = "\n".join(self._stderr_lines)
                    raise ExternalServiceError(
                        f"llama-server exited early (code {self._server_proc.returncode}):\n{err_msg}"
                    )

                try:
                    resp = await client.get(f"{self.base_url}/health")
                    if resp.status_code == 200:
                        return
                except (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError):
                    pass
                await asyncio.sleep(0.5)

        raise ExternalServiceError("llama-server failed to start within timeout.")

    def count_tokens(self, text: str) -> int:
        resp = self._sync_http.post(
            "/tokenize",
            json={"content": text, "add_special": True},
        )
        resp.raise_for_status()
        return len(resp.json()["tokens"])

    def make_token_counter(self) -> Callable[[str], int]:
        return self.count_tokens

    def _make_token_counter(self) -> Callable[[str], int]:
        return self.make_token_counter()

    async def _start_server(self) -> None:
        if self._server_proc is not None and self._server_proc.returncode is None:
            return

        server_bin_path = await ensure_llama_server(release_tag=None)

        env = os.environ.copy()
        lib_dir = str(server_bin_path.parent)
        existing_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{existing_ld}" if existing_ld else lib_dir

        cmd = [
            str(server_bin_path),
            "-m", self._model_path,
            "-ngl", str(self._n_gpu_layers),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-np", str(self.max_concurrency),
            "-c", str(self.n_ctx * self.max_concurrency),
            "--reasoning", "on" if self._enable_thinking else "off",
        ]
        if self._apply_kv_q8_quantization:
            cmd.extend(["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"])

        self._stderr_lines.clear()
        self._server_proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        self._stderr_task = asyncio.create_task(self._drain_server_stderr())

        try:
            await self._wait_for_server_ready()
        except BaseException:
            await self._stop_server()
            raise

    async def _stop_server(self) -> None:
        if self._server_proc and self._server_proc.returncode is None:
            self._server_proc.terminate()
            try:
                await asyncio.wait_for(self._server_proc.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                self._server_proc.kill()
                await self._server_proc.wait()
        self._server_proc = None

        if self._stderr_task is not None:
            self._stderr_task.cancel()
            await asyncio.gather(self._stderr_task, return_exceptions=True)
            self._stderr_task = None

    def is_worker_running(self) -> bool:
        return self._worker_task is not None and not self._worker_task.done()

    async def join_task_queue(self) -> None:
        await self.task_queue.join()

    async def start(self):
        await self._start_server()

        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self.worker())

    async def stop(self):
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None
        await self.client.close()
        self._sync_http.close()
        await self._stop_server()

    async def generate_structured_output[T: BaseModel](
        self,
        user_input: str,
        response_model: type[T],
        max_tokens: int | None = None,
        temperature: float | None = None,
        repeat_penalty: float | None = None,
        max_retries: int = 3,
        validation_context: Any | None = None,
    ) -> T:
        error_history = ""
        for retry_count in range(max_retries + 1):
            response = await self.client.chat.completions.create(
                model="local-model",
                messages=[{"role": "user", "content": user_input + error_history}],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": response_model.__name__,
                        "schema": response_model.model_json_schema(),
                    },
                },
                max_tokens=self.max_tokens if max_tokens is None else max_tokens,
                temperature=self.temperature if temperature is None else temperature,
                extra_body={
                    "repeat_penalty": (
                        self.repeat_penalty if repeat_penalty is None else repeat_penalty
                    )
                },
            )
            response_text = response.choices[0].message.content or ""

            try:
                return response_model.model_validate_json(
                    response_text,
                    context=validation_context,
                )
            except ValidationError as e:
                error_summary = "; ".join(
                    f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}"
                    for err in e.errors()
                )
                if retry_count >= max_retries:
                    raise ExceedMaxRetriesError(
                        "Structured Generation validation retry limit exceeded."
                    ) from e

                error_history += (
                    "\n"
                    + self.llm_service.prompt_builder.build_validation_retry_feedback(error_summary)
                    + "\n"
                )

    async def _generate_character_update(
        self,
        character_id: int,
        prompt: str,
        validation_context: dict[str, object] | None,
        semaphore: asyncio.Semaphore,
        max_retries: int = 3,
    ) -> tuple[int, CharacterUpdateResponse]:
        async with semaphore:
            update_result = await self.generate_structured_output(
                prompt,
                CharacterUpdateResponse,
                max_retries=max_retries,
                validation_context=validation_context,
            )

        return character_id, update_result

    async def _generate_summary_result(
        self,
        task: SummaryStoryTask | SummaryCharacterMemoryTask,
        semaphore: asyncio.Semaphore,
    ) -> tuple[
        SummaryStoryTask | SummaryCharacterMemoryTask,
        StorySummaryResponse | CharacterMemorySummaryResponse,
    ]:
        async with semaphore:
            summary_result = await self.generate_structured_output(
                task.prompt,
                task.response_model,
                max_retries=task.max_retries,
                validation_context=task.validation_context,
            )

        return task, summary_result

    async def _build_story_summary_task_if_needed(
        self,
        session_narrative_id: int,
        sample_user_input: str,
    ) -> SummaryStoryTask | None:
        token_counter = self._make_token_counter()
        current_story_cutoff = await asyncio.to_thread(
            self.llm_service.get_session_narrative_cutoff_index,
            session_narrative_id,
        )
        story_cutoff_index = await asyncio.to_thread(
            self.llm_service.find_target_story_summary_cutoff_index,
            session_narrative_id,
            self.n_ctx,
            token_counter,
            sample_user_input=sample_user_input,  # sample as previous input
        )

        if story_cutoff_index > current_story_cutoff:
            prompt = await asyncio.to_thread(
                self.llm_service.create_story_summary_prompt,
                session_narrative_id,
                story_cutoff_index - 1,
                token_counter,
                self.n_ctx,
            )

            return SummaryStoryTask(
                prompt=prompt,
                validation_context=self.llm_service.build_validation_context(),
                new_cutoff_index=story_cutoff_index,
                session_narrative_id=session_narrative_id,
            )
        return None

    async def _build_character_memory_summary_tasks_if_needed(
        self,
        session_narrative_id: int,
        character_ids: list[int],
    ) -> list[SummaryCharacterMemoryTask]:
        token_counter = self._make_token_counter()
        character_cutoff_index_dict = await asyncio.to_thread(
            self.llm_service.get_character_id_to_cutoff_index_dictionary,
            session_narrative_id,
        )

        tasks: list[SummaryCharacterMemoryTask] = []
        for character_id in character_ids:
            memory_cutoff_index = await asyncio.to_thread(
                self.llm_service.find_target_character_memory_cutoff_index,
                character_id,
                self.n_ctx,
                token_counter,
            )

            if memory_cutoff_index > character_cutoff_index_dict[character_id]:
                prompt = await asyncio.to_thread(
                    self.llm_service.create_character_memory_summary_prompt,
                    character_id,
                    memory_cutoff_index - 1,
                    token_counter,
                    self.n_ctx,
                )

                tasks.append(
                    SummaryCharacterMemoryTask(
                        prompt=prompt,
                        validation_context=self.llm_service.build_validation_context(),
                        new_cutoff_index=memory_cutoff_index,
                        character_id=character_id,
                    )
                )

        return tasks

    async def _schedule_summaries_if_needed(
        self,
        session_narrative_id: int,
        sample_user_input: str,
        character_ids: list[int] | None = None,
    ) -> None:
        story_task = await self._build_story_summary_task_if_needed(
            session_narrative_id,
            sample_user_input,
        )
        memory_tasks = (
            await self._build_character_memory_summary_tasks_if_needed(
                session_narrative_id,
                character_ids,
            )
            if character_ids
            else []
        )

        if story_task is not None or memory_tasks:
            await self.task_queue.put(
                SummaryTask(
                    priority=SUMMARY_PRIORITY,
                    story_task=story_task,
                    memory_tasks=memory_tasks,
                )
            )

    async def schedule_story_creation(
        self,
        session_narrative_id: int,
        user_input: str
    ) -> asyncio.Queue[StreamQueueItem]:
        stream_queue: asyncio.Queue[StreamQueueItem] = asyncio.Queue()

        await self.task_queue.put(
            StoryCreationTask(
                priority=USER_INPUT_PRIORITY,
                session_narrative_id=session_narrative_id,
                prompt=None,
                response_model=StoryCreationResponse,
                error_history="",
                stream_queue=stream_queue,
                validation_context=None,
                user_input=user_input
            )
        )

        return stream_queue

    async def schedule_general_task[T: BaseModel](
            self,
            user_input: str,
            response_model: type[T],
            max_tokens: int | None = None,
            temperature: float | None = None,
            repeat_penalty: float | None = None,
            max_retries: int = 3,
            validation_context: Any | None = None,
    ) -> T:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[T] = loop.create_future()

        await self.task_queue.put(
            GeneralTask(
                priority=USER_INPUT_PRIORITY,
                user_input=user_input,
                response_model=response_model,
                error_history="",
                validation_context=validation_context,
                max_retries=max_retries,
                future=future,
                max_tokens=max_tokens,
                temperature=temperature,
                repeat_penalty=repeat_penalty,
            )
        )

        return await future

    async def worker(self):
        while True:
            task = await self.task_queue.get()

            try:
                await self.process_task(task)

            except asyncio.CancelledError:
                raise

            except Exception as e:
                logger.exception(f"LLM task processing failed: {e}")
                await task.fail(e)

            finally:
                self.task_queue.task_done()

    async def process_task(self, task: QueueTask):
        if isinstance(task, StoryCreationTask):
            session_narrative_id = task.session_narrative_id
            if task.prompt is None:
                prompt, validation_context = await asyncio.to_thread(
                    lambda: self.llm_service.create_story_prompt_and_validation_context(
                        session_narrative_id,
                        task.user_input,
                    )
                )

                task.prompt = prompt
                task.validation_context = validation_context

            try:
                parser = StreamJsonParser(task.validation_context)

                stream = await self.client.chat.completions.create(
                    model="local-model",
                    messages=[{"role": "user", "content": task.prompt + task.error_history}],
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": task.response_model.__name__,
                            "schema": task.response_model.model_json_schema(),
                        },
                    },
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    extra_body={"repeat_penalty": self.repeat_penalty},
                    stream=True,
                )

                try:
                    async for chunk in stream:
                        if not chunk.choices:
                            continue
                        content = chunk.choices[0].delta.content
                        if content is None:
                            continue
                        for item in parser.stream_in(content):
                            await task.stream_queue.put(
                                StreamQueueItem(
                                    type=StreamQueueItemType.content,
                                    content=item
                                )
                            )
                finally:
                    close_stream = (
                        getattr(stream, "close", None)
                        or getattr(stream, "aclose", None)
                    )
                    if callable(close_stream):
                        closed = close_stream()
                        if inspect.isawaitable(closed):
                            await closed

                story_validated_data = parser.finish()

            except (ValidationError, InvalidModelResponseError) as e:
                if isinstance(e, ValidationError):
                    error_summary = "; ".join(
                        f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}"
                        for err in e.errors()
                    )
                else:
                    error_summary = str(e)
                feedback = (
                    self.llm_service.prompt_builder.build_validation_retry_feedback(
                        error_summary
                    )
                )

                if task.retry_count < task.max_retries:
                    await task.stream_queue.put(
                        StreamQueueItem(
                            type=StreamQueueItemType.error_retry,
                            content=None
                        )
                    )

                    await self.task_queue.put(
                        StoryCreationTask(
                            priority=RETRY_PRIORITY,
                            session_narrative_id=task.session_narrative_id,
                            prompt=task.prompt,
                            response_model=task.response_model,
                            error_history=task.error_history + "\n" + feedback,
                            stream_queue=task.stream_queue,
                            validation_context=task.validation_context,
                            retry_count=task.retry_count + 1,
                            max_retries=task.max_retries,
                            user_input=task.user_input
                        )
                    )

                else:
                    await task.stream_queue.put(
                        StreamQueueItem(
                            type=StreamQueueItemType.error_fail,
                            content=None
                        )
                    )
                    logger.error("LLM validation retry limit exceeded")
                return

            character_ids = list(story_validated_data.involved_character_ids)

            if character_ids:
                character_update_inputs: list[tuple[int, str, dict[str, object] | None]] = []
                for cid in character_ids:
                    prompt, validation_context = await asyncio.to_thread(
                        self.llm_service.create_character_update_prompt_and_validation_context,
                        cid,
                        story_validated_data,
                    )
                    character_update_inputs.append((cid, prompt, validation_context))

                semaphore = asyncio.Semaphore(self.max_concurrency)
                character_update_tasks = [
                    asyncio.create_task(
                        self._generate_character_update(
                            cid,
                            prompt,
                            validation_context,
                            semaphore,
                            task.max_retries,
                        )
                    )
                    for cid, prompt, validation_context in character_update_inputs
                ]
                try:
                    character_updates = list(await asyncio.gather(*character_update_tasks))
                except BaseException as e:
                    for update_task in character_update_tasks:
                        if not update_task.done():
                            update_task.cancel()
                    await asyncio.gather(*character_update_tasks, return_exceptions=True)

                    if isinstance(e, ExceedMaxRetriesError):
                        await task.stream_queue.put(
                            StreamQueueItem(type=StreamQueueItemType.error_fail, content=None)
                        )
                        logger.error(f"Character update validation failed: {e}")
                        return
                    raise

                story_pushed_data = await asyncio.to_thread(
                    self.llm_service.push_story_and_character_updates,
                    session_narrative_id,
                    task.user_input,
                    story_validated_data,
                    character_updates,
                )
            else:
                story_pushed_data = await asyncio.to_thread(
                    self.llm_service.push_story_creation_result,
                    session_narrative_id=session_narrative_id,
                    user_input=task.user_input,
                    creation_result=story_validated_data,
                )

            await self._schedule_summaries_if_needed(
                session_narrative_id,
                task.user_input,
                character_ids,
            )

            await task.stream_queue.put(
                StreamQueueItem(type=StreamQueueItemType.done, content=story_pushed_data)
            )

        elif isinstance(task, GeneralTask):
            max_tokens = task.max_tokens
            temperature = task.temperature
            repeat_penalty = task.repeat_penalty
            requested_data = await self.generate_structured_output(
                task.user_input,
                task.response_model,
                max_tokens=max_tokens,
                temperature=temperature,
                repeat_penalty=repeat_penalty,
                max_retries=task.max_retries,
                validation_context=task.validation_context,
            )

            if not task.future.done():
                task.future.set_result(requested_data)

        elif isinstance(task, SummaryTask):
            subtasks: list[SummaryStoryTask | SummaryCharacterMemoryTask] = []
            if task.story_task is not None:
                subtasks.append(task.story_task)
            subtasks.extend(task.memory_tasks)

            if not subtasks:
                raise InvalidOperationError(
                    "Neither story nor memory task is provided in SummaryTask."
                )

            semaphore = asyncio.Semaphore(self.max_concurrency)
            running_tasks = [
                asyncio.create_task(
                    self._generate_summary_result(subtask, semaphore)
                )
                for subtask in subtasks
            ]

            try:
                results = await asyncio.gather(*running_tasks, return_exceptions=True)
            except asyncio.CancelledError:
                for running_task in running_tasks:
                    if not running_task.done():
                        running_task.cancel()
                await asyncio.gather(*running_tasks, return_exceptions=True)
                raise

            for subtask, outcome in zip(subtasks, results):
                if isinstance(outcome, BaseException):
                    if not isinstance(outcome, Exception):
                        raise outcome
                    if isinstance(subtask, SummaryStoryTask):
                        target_desc = f"story narrative_id={subtask.session_narrative_id}"
                    elif isinstance(subtask, SummaryCharacterMemoryTask):
                        target_desc = f"character memory character_id={subtask.character_id}"
                    else:
                        target_desc = f"summary subtask {type(subtask).__name__}"
                    if isinstance(outcome, ExceedMaxRetriesError):
                        logger.error(
                            "Summary task validation failed for %s: %s",
                            target_desc,
                            outcome,
                        )
                    else:
                        logger.exception(
                            "Summary task failed for %s: %s",
                            target_desc,
                            outcome,
                            exc_info=outcome,
                        )
                    continue

                completed_subtask, summary_result = outcome
                if isinstance(completed_subtask, SummaryStoryTask):
                    if not isinstance(summary_result, StorySummaryResponse):
                        raise InvalidOperationError(
                            "Story Summary Task not returning StorySummaryResponse"
                        )
                    try:
                        await asyncio.to_thread(
                            self.llm_service.push_story_summary_result,
                            completed_subtask.session_narrative_id,
                            completed_subtask.new_cutoff_index,
                            summary_result,
                        )
                    except Exception:
                        logger.exception(
                            "Failed to persist story summary for narrative_id=%s.",
                            completed_subtask.session_narrative_id,
                        )

                elif isinstance(completed_subtask, SummaryCharacterMemoryTask):
                    if not isinstance(summary_result, CharacterMemorySummaryResponse):
                        raise InvalidOperationError(
                            "Character Memory Summary Task not returning CharacterMemorySummaryResponse"
                        )
                    try:
                        await asyncio.to_thread(
                            self.llm_service.push_character_memory_summary_result,
                            completed_subtask.character_id,
                            completed_subtask.new_cutoff_index,
                            summary_result,
                        )
                    except Exception:
                        logger.exception(
                            "Failed to persist character memory summary for character_id=%s.",
                            completed_subtask.character_id,
                        )
                else:
                    raise InvalidOperationError(
                        "Invalid Task Type in Summary Task db update"
                    )


        else:
            raise InvalidOperationError(f"Unsupported task type: {type(task)}")

    @staticmethod
    async def pull_stream_output(stream_queue: asyncio.Queue[StreamQueueItem]) -> AsyncIterator[StreamQueueItem]:
        while True:
            item = await stream_queue.get()
            stream_queue.task_done()

            yield item

            if item.type in {StreamQueueItemType.done, StreamQueueItemType.error_fail}:
                break

    async def stream_story_creation(
            self,
            session_narrative_id: int,
            user_input: str,
    ) -> AsyncIterator[StreamQueueItem]:
        stream_queue = await self.schedule_story_creation(
            session_narrative_id,
            user_input,
        )
        async for item in self.pull_stream_output(stream_queue):
            yield item
