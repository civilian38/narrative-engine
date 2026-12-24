"""Local GGUF inference worker, incremental JSON stream parser, and ``llama-server`` client."""

from collections import deque
import inspect
import json
import asyncio
import os
from dataclasses import dataclass, field
from itertools import count
import logging
from pathlib import Path
from typing import Any, Callable, Iterator, AsyncIterator
from pydantic import TypeAdapter, BaseModel, ValidationError
import socket
import httpx
from openai import AsyncOpenAI

from narrative_engine.config import (
    BACKGROUND_TRANSITION_OUTPUT_TOKENS,
    BACKGROUND_TRANSITION_TEMPERATURE,
    BACKGROUND_TRANSITION_THINKING_BUDGET_CAP,
    MAX_CONCURRENCY,
    MAX_TOKENS,
)
from narrative_engine.exceptions import (
    ConfigurationError,
    InvalidModelResponseError,
    InvalidOperationError, ExceedMaxRetriesError, ExternalServiceError,
)
from narrative_engine.domain.schemas.llm_io import (
    BackdropOutput,
    BackdropValidationPayload,
    BackgroundTransitionResponse,
    DialogueOutput,
    LLMDialogueOutput,
    LLMStoryContentItem,
    StoryContentItem,
    StoryCreationResponse,
    CharacterUpdateResponse,
    StreamQueueItemType,
    StreamQueueItem,
    CharacterMemorySummaryResponse,
    StorySummaryResponse,
    TransitionBackgroundDecision,
)
from narrative_engine.domain.database import Database
from narrative_engine.prompts import PromptPack, resolve_prompt_pack
from narrative_engine.services.llm_service import LLMService, StoryStreamBackgroundMetadata

from narrative_engine.llama_server_manager import ensure_llama_server


logger = logging.getLogger(__name__)
RETRY_PRIORITY = 1
SUMMARY_PRIORITY = 2
USER_INPUT_PRIORITY = 3

def find_free_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral TCP socket and return an available local port number.

    Args:
        host: Host interface address to probe for a free port.

    Returns:
        Available TCP port number assigned by the OS.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return sock.getsockname()[1]

class StreamJsonParser:
    """Incrementally parse streamed story JSON, yielding validated content items.

    Buffers the full stream so :meth:`finish` can validate the complete response.
    """

    def __init__(
        self,
        validation_context: Any | None = None,
        background_metadata: StoryStreamBackgroundMetadata | None = None,
    ):
        """Initialize the parser with an optional Pydantic validation context.

        Args:
            validation_context: Context dictionary forwarded to Pydantic validators
                (e.g., ``allowed_ids``, ``allowed_character_names``, and length limits).
            background_metadata: Optional active narrative/character background snapshot
                used to enrich yielded ``BackdropOutput`` and ``DialogueOutput`` objects.
        """
        self.stack: list[str] = []
        self.raw_response: list[str] = []
        self.in_string = False
        self.escaped = False
        self._backdrop_emitted = False

        self.content_adapter = TypeAdapter(LLMStoryContentItem)
        self.validation_context = validation_context
        self.background_metadata = background_metadata

    def _try_extract_backdrop(self, candidate_json: str) -> BackdropOutput | None:
        """Parse and validate the top-level ``backdrop`` marker once it completes.

        Args:
            candidate_json: Synthetic JSON object string containing the completed
                ``backdrop`` field.

        Returns:
            Enriched :class:`BackdropOutput` when a non-null backdrop marker is present,
            or ``None`` when ``backdrop`` is absent or ``None``.

        Raises:
            InvalidModelResponseError: If JSON is malformed or backdrop validation fails.
        """
        try:
            data = json.loads(candidate_json)
        except json.JSONDecodeError as exc:
            raise InvalidModelResponseError(
                f"The model returned malformed JSON: {exc.msg} at character {exc.pos}."
            ) from exc

        if not isinstance(data, dict) or "backdrop" not in data:
            return None

        self._backdrop_emitted = True
        try:
            validated = BackdropValidationPayload.model_validate(
                {"backdrop": data["backdrop"]},
                context=self.validation_context,
            )
        except ValidationError as exc:
            error_summary = "; ".join(
                f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}"
                for err in exc.errors()
            )
            raise InvalidModelResponseError(
                f"The model returned invalid story backdrop: {error_summary}"
            ) from exc

        if validated.backdrop is None:
            return None
        return BackdropOutput(
            backdrop=validated.backdrop,
            background_id=(
                self.background_metadata.narrative_background_id
                if self.background_metadata is not None
                else None
            ),
            background_name=(
                self.background_metadata.narrative_background_name
                if self.background_metadata is not None
                else None
            ),
        )

    def stream_in(
        self,
        chunk: str,
    ) -> Iterator[StoryContentItem | BackdropOutput]:
        """Consume a streamed text chunk and yield any completed backdrop or story content items.

        Args:
            chunk: Next text fragment streamed from the LLM response.

        Yields:
            Validated :class:`BackdropOutput` or :class:`StoryContentItem` objects as they complete.

        Raises:
            InvalidModelResponseError: On malformed JSON or an invalid backdrop/content item.
        """
        self.raw_response.append(chunk)

        for char in chunk:

            # Ignore JSON structural characters inside strings.
            if self.in_string:
                self.stack[-1] += char

                if self.escaped:
                    self.escaped = False
                elif char == "\\":
                    self.escaped = True
                elif char == '"':
                    self.in_string = False

                continue

            # Handle the beginning of a string.
            if char == '"':
                if self.stack:
                    self.stack[-1] += char
                    self.in_string = True
                continue

            # Handle the beginning of an object or array.
            if char in {"{", "["}:
                self.stack.append(char)
                continue

            # Check top-level `backdrop` as soon as its root-object field ends with a comma.
            if (
                char == ","
                and len(self.stack) == 1
                and self.stack[0].startswith("{")
                and not self._backdrop_emitted
            ):
                backdrop_item = self._try_extract_backdrop(self.stack[0] + "}")
                if backdrop_item is not None:
                    yield backdrop_item
                self.stack[-1] += char
                continue

            # Handle the end of an object or array.
            if char in {"}", "]"}:
                if not self.stack:
                    raise InvalidModelResponseError(
                        "Unexpected JSON closing delimiter."
                    )

                expected = "{" if char == "}" else "["

                if self.stack[-1][0] != expected:
                    raise InvalidModelResponseError(
                        "Mismatched JSON delimiters."
                    )

                self.stack[-1] += char
                popped = self.stack.pop()

                # Append the completed structure to its parent object or array.
                if self.stack:
                    self.stack[-1] += popped
                elif char == "}" and not self._backdrop_emitted:
                    backdrop_item = self._try_extract_backdrop(popped)
                    if backdrop_item is not None:
                        yield backdrop_item

                # Validate only nested objects, excluding the root object.
                if char == "}" and self.stack:
                    try:
                        data = json.loads(popped)
                    except json.JSONDecodeError as exc:
                        raise InvalidModelResponseError(
                            f"The model returned malformed JSON: {exc.msg} at character {exc.pos}."
                        ) from exc

                    if isinstance(data, dict):
                        kind = data.get("kind")

                        if kind in {"Narration", "Dialogue"}:
                            try:
                                parsed_item = self.content_adapter.validate_python(
                                    data,
                                    context=self.validation_context,
                                )
                            except ValidationError as exc:
                                error_summary = "; ".join(
                                    f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}"
                                    for err in exc.errors()
                                )
                                raise InvalidModelResponseError(
                                    f"The model returned invalid story content: {error_summary}"
                                ) from exc

                            if isinstance(parsed_item, LLMDialogueOutput):
                                speaker_bg = (
                                    self.background_metadata.character_backgrounds.get(
                                        parsed_item.speaker_id
                                    )
                                    if self.background_metadata is not None
                                    else None
                                )
                                yield DialogueOutput.model_construct(
                                    kind=parsed_item.kind,
                                    speaker_name=parsed_item.speaker_name,
                                    speaker_id=parsed_item.speaker_id,
                                    emotion=parsed_item.emotion,
                                    content=parsed_item.content,
                                    speaker_background_id=(
                                        speaker_bg[0] if speaker_bg is not None else None
                                    ),
                                    speaker_background_name=(
                                        speaker_bg[1] if speaker_bg is not None else None
                                    ),
                                )
                            else:
                                yield parsed_item

                continue

            # Append ordinary characters to the current structure.
            if self.stack:
                self.stack[-1] += char

    def finish(self) -> StoryCreationResponse:
        """Validate and return the buffered story response.

        Returns:
            Validated :class:`StoryCreationResponse` parsed from the complete stream.

        Raises:
            InvalidModelResponseError: If the JSON document is incomplete or no
                content chunks were received (e.g., reasoning-only output).
            pydantic.ValidationError: If the document fails schema validation.
        """
        if self.stack or self.in_string:
            raise InvalidModelResponseError(
                "The model response ended before the JSON document was complete."
            )

        if not self.raw_response:
            raise InvalidModelResponseError(
                "The model response contained no JSON content."
            )

        return StoryCreationResponse.model_validate_json(
            "".join(self.raw_response),
            context=self.validation_context,
        )


_TASK_SEQUENCE = count()


@dataclass
class QueueTask:
    """Base priority-queue task ordered by ``(priority, sequence)``."""

    priority: int
    sequence: int = field(
        default_factory=_TASK_SEQUENCE.__next__,
        init=False,
        repr=False,
        compare=False,
    )

    def __lt__(self, other: "QueueTask") -> bool:
        """Compare queue ordering by ``(priority, sequence)``.

        Args:
            other: Another :class:`QueueTask` to compare against.

        Returns:
            ``True`` if this task should be dequeued before ``other``.
        """
        return (self.priority, self.sequence) < (other.priority, other.sequence)

    async def fail(self, exc: Exception) -> None:
        """Handle an unhandled worker exception for this task.

        Args:
            exc: Exception raised while processing the task.
        """
        pass


@dataclass
class LLMTask(QueueTask):
    """Base queue task carrying a structured-output prompt and retry state."""

    user_input: str
    response_model: type[BaseModel]
    error_history: str
    validation_context: Any | None = None
    retry_count: int = 0
    max_retries: int = 3


@dataclass(kw_only=True)
class StoryCreationTask(LLMTask):
    """Queue task for streaming a story turn and applying character updates."""

    session_narrative_id: int
    prompt: str | None
    stream_queue: asyncio.Queue[StreamQueueItem]
    background_metadata: StoryStreamBackgroundMetadata | None = None

    async def fail(self, exc: Exception) -> None:
        """Emit a terminal ``error_fail`` event to the consumer stream queue.

        Args:
            exc: Exception raised while processing the story task.
        """
        await self.stream_queue.put(
            StreamQueueItem(type=StreamQueueItemType.error_fail, content=None)
        )


@dataclass(kw_only=True)
class GeneralTask(LLMTask):
    """Queue task for ad-hoc structured LLM generation resolved via a future."""

    future: asyncio.Future[Any]
    max_tokens: int | None = None
    temperature: float | None = None
    repeat_penalty: float | None = None
    enable_thinking: bool = False

    async def fail(self, exc: Exception) -> None:
        """Propagate ``exc`` to the awaiting future if it is not yet resolved.

        Args:
            exc: Exception raised while processing the general task.
        """
        if not self.future.done():
            self.future.set_exception(exc)


@dataclass(kw_only=True)
class StorySummaryTask:
    """Subtask describing one story history compaction request."""

    prompt: str
    new_cutoff_index: int
    session_narrative_id: int
    response_model: type[StorySummaryResponse] = StorySummaryResponse
    validation_context: Any | None = None
    max_retries: int = 3


@dataclass(kw_only=True)
class CharacterMemorySummaryTask:
    """Subtask describing one character memory compaction request."""

    prompt: str
    new_cutoff_index: int
    session_character_id: int
    response_model: type[CharacterMemorySummaryResponse] = CharacterMemorySummaryResponse
    validation_context: Any | None = None
    max_retries: int = 3


@dataclass(kw_only=True)
class SummaryTask(QueueTask):
    """Background priority-queue batch grouping story and memory summary subtasks."""

    story_task: StorySummaryTask | None = None
    memory_tasks: list[CharacterMemorySummaryTask] = field(default_factory=list)


class LocalModelService:
    """Run local GGUF inference via a priority worker queue with atomic DB commits.

    Launches ``llama-server`` with ``--reasoning auto`` and ``--kv-unified`` over a
    shared ``n_ctx * max_concurrency`` KV-cache pool. Story creation runs solo on the
    worker and automatically enables bounded reasoning when spare context remains
    beyond the prompt, safety margin, and output limit; involved character updates
    (with reasoning disabled) and post-turn dynamic background transition evaluations
    (with bounded per-slot reasoning) run concurrently up to ``max_concurrency`` and
    commit atomically after validation.
    """

    def __init__(
        self,
        database: Database,
        model_path: str | Path | None,
        n_gpu_layers: int,
        n_ctx: int,
        apply_kv_q8_quantization: bool = True,
        max_tokens: int = MAX_TOKENS,
        max_concurrency: int = MAX_CONCURRENCY,
        verbose: bool = False,
        temperature: float = 0.8,
        repeat_penalty: float = 1.1,
        language: str | None = None,
        prompt_pack: PromptPack | None = None,
        bin_dir: str | Path | None = None,
        llama_server_path: str | Path | None = None,
    ):
        """Configure the local ``llama-server`` client, prompt service, and task queue.

        Args:
            database: Active :class:`Database` instance.
            model_path: Local filesystem path to the resolved ``.gguf`` model.
            n_gpu_layers: Number of model layers offloaded to GPU (``-1`` for all).
            n_ctx: Per-slot context window size in tokens. Combined with
                ``max_concurrency`` to size the unified ``llama-server`` KV cache
                (``-c n_ctx * max_concurrency --kv-unified``).
            apply_kv_q8_quantization: Whether to enable flash attention and ``q8_0`` KV quantization.
            max_tokens: Default maximum output tokens generated per LLM call (also
                caps the extra thinking token budget for story creation).
            max_concurrency: Positive integer capping concurrent requests and server slots.
            verbose: Whether to forward ``llama-server`` stderr lines to the logger.
            temperature: Default sampling temperature.
            repeat_penalty: Default repetition penalty.
            language: Optional built-in prompt language code.
            prompt_pack: Optional custom :class:`PromptPack` taking precedence over ``language``.
            bin_dir: Optional directory for caching the ``llama-server`` binary.
            llama_server_path: Optional explicit path to an existing ``llama-server`` executable.

        Raises:
            ValueError: If ``max_concurrency`` is not a positive integer.
            ConfigurationError: If ``language`` or ``prompt_pack`` is invalid.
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
        self._model_path = str(Path(model_path).expanduser()) if model_path is not None else None
        self._n_gpu_layers = n_gpu_layers
        self._verbose = verbose
        self._bin_dir = Path(bin_dir).expanduser() if bin_dir is not None else None
        self._llama_server_path = (
            Path(llama_server_path).expanduser() if llama_server_path is not None else None
        )

        self._server_proc: asyncio.subprocess.Process | None = None
        self._stderr_lines: deque[str] = deque(maxlen=200)
        self._stderr_task: asyncio.Task | None = None

    @property
    def model_path(self) -> str | None:
        """Return the local filesystem path to the configured ``.gguf`` model.

        Returns:
            Expanded model file path string, or ``None`` if not yet resolved.
        """
        return self._model_path

    @model_path.setter
    def model_path(self, value: str | Path | None) -> None:
        self._model_path = str(Path(value).expanduser()) if value is not None else None

    async def _drain_server_stderr(self) -> None:
        """Continuously read ``llama-server`` stderr into the rolling buffer."""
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
        """Poll the ``llama-server`` ``/health`` endpoint until ready or timed out.

        Args:
            timeout: Maximum number of seconds to wait for server startup.

        Raises:
            ExternalServiceError: If ``llama-server`` exits early or does not become
                healthy within ``timeout`` seconds.
        """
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
        """Count tokens for ``text`` via the running ``llama-server`` ``/tokenize`` endpoint.

        Args:
            text: Input text to tokenize.

        Returns:
            Token count returned by ``llama-server``.

        Raises:
            httpx.HTTPStatusError: If the ``/tokenize`` request returns an error status.
        """
        resp = self._sync_http.post(
            "/tokenize",
            json={"content": text, "add_special": True},
        )
        resp.raise_for_status()
        return len(resp.json()["tokens"])

    def make_token_counter(self) -> Callable[[str], int]:
        """Return a token-counting callback backed by :meth:`count_tokens`.

        Returns:
            Callable accepting a string and returning its token count.
        """
        return self.count_tokens

    async def _start_server(self) -> None:
        """Ensure ``llama-server`` is installed, spawn it with unified KV and auto reasoning, and wait until healthy."""
        if self._server_proc is not None and self._server_proc.returncode is None:
            return

        if not self._model_path:
            raise ConfigurationError(
                "Model path is not configured. Await engine.initialize() or pass model_path."
            )

        if self._llama_server_path is not None:
            server_bin_path = self._llama_server_path
        elif self._bin_dir is not None:
            server_bin_path = await ensure_llama_server(
                bin_dir=self._bin_dir,
                release_tag=None,
            )
        else:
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
            "--reasoning", "auto",
            "--kv-unified",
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
        """Terminate the ``llama-server`` subprocess and cancel stderr draining."""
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
        """Return whether the background queue worker task is currently running.

        Returns:
            ``True`` if the worker task exists and has not finished, otherwise ``False``.
        """
        return self._worker_task is not None and not self._worker_task.done()

    async def join_task_queue(self) -> None:
        """Wait until all currently queued LLM and summary tasks have finished."""
        await self.task_queue.join()

    async def start(self):
        """Start ``llama-server`` and spawn the background worker loop."""
        await self._start_server()

        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self.worker())

    async def stop(self):
        """Cancel the background worker, close HTTP clients, and stop ``llama-server``."""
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
        enable_thinking: bool = False,
        thinking_budget_tokens: int | None = None,
    ) -> T:
        """Execute a schema-constrained LLM completion with automatic validation retries.

        Args:
            user_input: Prompt text sent as the user message.
            response_model: Pydantic ``BaseModel`` subclass defining the JSON schema.
            max_tokens: Optional output token limit override.
            temperature: Optional sampling temperature override.
            repeat_penalty: Optional repetition penalty override.
            max_retries: Maximum validation retry attempts after the initial call.
            validation_context: Optional context dictionary passed to Pydantic validation.
            enable_thinking: Whether to enable per-request reasoning via
                ``chat_template_kwargs`` (defaults to ``False``).
            thinking_budget_tokens: Optional reasoning token cap forwarded in
                ``extra_body["thinking_budget_tokens"]`` when ``enable_thinking`` is ``True``.

        Returns:
            Validated instance of ``response_model``.

        Raises:
            ExceedMaxRetriesError: If output fails validation after ``max_retries`` retries.
        """
        error_history = ""
        for retry_count in range(max_retries + 1):
            extra_body: dict[str, Any] = {
                "repeat_penalty": (
                    self.repeat_penalty if repeat_penalty is None else repeat_penalty
                ),
                "chat_template_kwargs": {
                    "enable_thinking": enable_thinking
                },
            }
            if (
                enable_thinking
                and thinking_budget_tokens is not None
                and thinking_budget_tokens > 0
            ):
                extra_body["thinking_budget_tokens"] = thinking_budget_tokens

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
                extra_body=extra_body,
            )
            response_text = response.choices[0].message.content or ""

            try:
                return response_model.model_validate_json(
                    response_text,
                    context=validation_context,
                )
            except ValidationError as exc:
                error_summary = "; ".join(
                    f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}"
                    for err in exc.errors()
                )
                if retry_count >= max_retries:
                    raise ExceedMaxRetriesError(
                        "Structured Generation validation retry limit exceeded."
                    ) from exc

                error_history += (
                    "\n"
                    + self.llm_service.prompt_builder.build_validation_retry_feedback(error_summary)
                    + "\n"
                )

    async def _generate_character_update(
        self,
        session_character_id: int,
        prompt: str,
        validation_context: dict[str, object] | None,
        semaphore: asyncio.Semaphore,
        max_retries: int = 3,
    ) -> tuple[int, CharacterUpdateResponse]:
        """Run one character-update LLM request guarded by ``semaphore``.

        Args:
            session_character_id: Target ``SessionCharacter`` ID.
            prompt: Assembled character-update prompt string.
            validation_context: Pydantic validation context for allowed targets and limits.
            semaphore: Concurrency limiter shared across the turn's character batch.
            max_retries: Maximum validation retry attempts.

        Returns:
            Tuple of ``(session_character_id, CharacterUpdateResponse)``.
        """
        async with semaphore:
            update_result = await self.generate_structured_output(
                prompt,
                CharacterUpdateResponse,
                max_retries=max_retries,
                validation_context=validation_context,
            )

        return session_character_id, update_result

    async def _compute_slot_thinking_budget(
        self,
        prompt: str,
        *,
        output_tokens: int,
        cap: int,
    ) -> int:
        """Compute a safe per-slot thinking budget bounded within one ``n_ctx`` slice.

        Because background transition evaluations run concurrently alongside character
        updates and sibling transition checks (up to ``max_concurrency`` active slots),
        bounding each request inside a single ``n_ctx`` slice prevents unified KV-cache
        overflow regardless of what runs in the remaining slots.

        Args:
            prompt: Prompt text whose token count is subtracted from the slot budget.
            output_tokens: Reserved JSON output token allowance.
            cap: Upper cap on the returned thinking token budget.

        Returns:
            Non-negative thinking token budget (``0`` if no spare context remains).
        """
        safety_margin = self.llm_service.prompt_builder.calculate_context_safety_margin(
            self.n_ctx
        )
        max_possible_budget = self.n_ctx - safety_margin - output_tokens
        if max_possible_budget <= 0:
            return 0

        prompt_tokens = await asyncio.to_thread(self.count_tokens, prompt)
        available_tokens = max_possible_budget - prompt_tokens
        return max(0, min(available_tokens, cap))

    async def _evaluate_background_transition(
        self,
        prompt: str,
        validation_context: dict[str, object] | None,
        semaphore: asyncio.Semaphore,
        max_retries: int = 3,
    ) -> int | None:
        """Run one background transition evaluation guarded by ``semaphore``.

        Args:
            prompt: Assembled background transition evaluation prompt.
            validation_context: Pydantic validation context containing ``allowed_target_backgrounds``.
            semaphore: Concurrency limiter shared across post-story tasks.
            max_retries: Maximum validation retry attempts.

        Returns:
            Selected target background ID if a transition was triggered, otherwise ``None``.
        """
        thinking_budget = await self._compute_slot_thinking_budget(
            prompt,
            output_tokens=BACKGROUND_TRANSITION_OUTPUT_TOKENS,
            cap=min(BACKGROUND_TRANSITION_THINKING_BUDGET_CAP, self.max_tokens),
        )
        enable_thinking = thinking_budget > 0
        async with semaphore:
            response = await self.generate_structured_output(
                prompt,
                BackgroundTransitionResponse,
                max_tokens=BACKGROUND_TRANSITION_OUTPUT_TOKENS + thinking_budget,
                temperature=BACKGROUND_TRANSITION_TEMPERATURE,
                max_retries=max_retries,
                validation_context=validation_context,
                enable_thinking=enable_thinking,
                thinking_budget_tokens=thinking_budget if enable_thinking else None,
            )

        if isinstance(response.decision, TransitionBackgroundDecision):
            return response.decision.target_background_id
        return None

    async def _run_narrative_transition(
        self,
        session_narrative_id: int,
        story_result: StoryCreationResponse,
        semaphore: asyncio.Semaphore,
        max_retries: int = 3,
    ) -> int | None:
        """Evaluate outgoing narrative background transitions, skipping when none exist.

        Args:
            session_narrative_id: Target ``SessionNarrative`` ID.
            story_result: Newly generated story output for the current turn.
            semaphore: Concurrency limiter shared across post-story tasks.
            max_retries: Maximum validation retry attempts.

        Returns:
            Target ``SessionNarrativeBackground`` ID if transitioned, otherwise ``None``.
        """
        prepared = await asyncio.to_thread(
            self.llm_service.create_narrative_transition_prompt_and_validation_context,
            session_narrative_id,
            story_result,
        )
        if prepared is None:
            return None

        prompt, validation_context = prepared
        return await self._evaluate_background_transition(
            prompt,
            validation_context,
            semaphore,
            max_retries=max_retries,
        )

    async def _run_character_pipeline(
        self,
        session_character_id: int,
        story_result: StoryCreationResponse,
        semaphore: asyncio.Semaphore,
        max_retries: int = 3,
    ) -> tuple[int, CharacterUpdateResponse, int | None]:
        """Run one character's update followed immediately by its transition check on the shared pool.

        Args:
            session_character_id: Target ``SessionCharacter`` ID.
            story_result: Newly generated story output for the current turn.
            semaphore: Concurrency limiter shared across post-story tasks.
            max_retries: Maximum validation retry attempts.

        Returns:
            Tuple of ``(session_character_id, CharacterUpdateResponse, next_background_id)``.
        """
        update_prompt, update_validation_context = await asyncio.to_thread(
            self.llm_service.create_character_update_prompt_and_validation_context,
            session_character_id,
            story_result,
        )
        _, update_result = await self._generate_character_update(
            session_character_id,
            update_prompt,
            update_validation_context,
            semaphore,
            max_retries,
        )

        prepared_transition = await asyncio.to_thread(
            self.llm_service.create_character_transition_prompt_and_validation_context,
            session_character_id,
            story_result,
            update_result,
        )
        if prepared_transition is None:
            return session_character_id, update_result, None

        transition_prompt, transition_validation_context = prepared_transition
        next_background_id = await self._evaluate_background_transition(
            transition_prompt,
            transition_validation_context,
            semaphore,
            max_retries=max_retries,
        )
        return session_character_id, update_result, next_background_id

    async def _generate_summary_result(
        self,
        task: StorySummaryTask | CharacterMemorySummaryTask,
        semaphore: asyncio.Semaphore,
    ) -> tuple[
        StorySummaryTask | CharacterMemorySummaryTask,
        StorySummaryResponse | CharacterMemorySummaryResponse,
    ]:
        """Run one compaction summary subtask guarded by ``semaphore``.

        Args:
            task: Story or character-memory summary subtask to execute.
            semaphore: Concurrency limiter shared across the summary batch.

        Returns:
            Tuple pairing the executed subtask with its validated summary response.
        """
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
    ) -> StorySummaryTask | None:
        """Build a :class:`StorySummaryTask` if projected story tokens exceed the compaction trigger.

        Args:
            session_narrative_id: Target ``SessionNarrative`` ID.
            sample_user_input: Representative user input text used for token projection.

        Returns:
            A :class:`StorySummaryTask` if compaction is needed, otherwise ``None``.
        """
        token_counter = self.make_token_counter()
        current_story_cutoff = await asyncio.to_thread(
            self.llm_service.get_story_cutoff_index,
            session_narrative_id,
        )
        story_cutoff_index = await asyncio.to_thread(
            self.llm_service.find_target_story_cutoff_index,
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

            return StorySummaryTask(
                prompt=prompt,
                validation_context=self.llm_service.build_validation_context(),
                new_cutoff_index=story_cutoff_index,
                session_narrative_id=session_narrative_id,
            )
        return None

    async def _build_character_memory_summary_tasks_if_needed(
        self,
        session_narrative_id: int,
        session_character_ids: list[int],
    ) -> list[CharacterMemorySummaryTask]:
        """Build :class:`CharacterMemorySummaryTask` items for characters exceeding the compaction trigger.

        Args:
            session_narrative_id: Parent ``SessionNarrative`` ID.
            session_character_ids: IDs of involved ``SessionCharacter`` rows to evaluate.

        Returns:
            List of :class:`CharacterMemorySummaryTask` items for characters needing compaction.
        """
        token_counter = self.make_token_counter()
        character_cutoff_indices = await asyncio.to_thread(
            self.llm_service.get_character_memory_cutoff_indices,
            session_narrative_id,
        )

        tasks: list[CharacterMemorySummaryTask] = []
        for session_character_id in session_character_ids:
            memory_cutoff_index = await asyncio.to_thread(
                self.llm_service.find_target_character_memory_cutoff_index,
                session_character_id,
                self.n_ctx,
                token_counter,
            )

            if memory_cutoff_index > character_cutoff_indices[session_character_id]:
                prompt = await asyncio.to_thread(
                    self.llm_service.create_character_memory_summary_prompt,
                    session_character_id,
                    memory_cutoff_index - 1,
                    token_counter,
                    self.n_ctx,
                )

                tasks.append(
                    CharacterMemorySummaryTask(
                        prompt=prompt,
                        validation_context=self.llm_service.build_validation_context(),
                        new_cutoff_index=memory_cutoff_index,
                        session_character_id=session_character_id,
                    )
                )

        return tasks

    async def _schedule_summaries_if_needed(
        self,
        session_narrative_id: int,
        sample_user_input: str,
        session_character_ids: list[int] | None = None,
    ) -> None:
        """Check story and character context budgets and enqueue a :class:`SummaryTask` if needed.

        Args:
            session_narrative_id: Target ``SessionNarrative`` ID.
            sample_user_input: Representative user input text used for story token projection.
            session_character_ids: Optional list of involved ``SessionCharacter`` IDs to check.
        """
        story_task = await self._build_story_summary_task_if_needed(
            session_narrative_id,
            sample_user_input,
        )
        memory_tasks = (
            await self._build_character_memory_summary_tasks_if_needed(
                session_narrative_id,
                session_character_ids,
            )
            if session_character_ids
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
        """Enqueue a story-creation task and return its consumer stream queue.

        Args:
            session_narrative_id: Target ``SessionNarrative`` ID.
            user_input: User action or direction text driving the turn.

        Returns:
            Async queue receiving :class:`StreamQueueItem` events for the turn.
        """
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

    async def _compute_story_thinking_budget(self, prompt: str) -> int:
        """Compute the thinking token budget available for a solo story-creation request.

        Because ``llama-server`` runs with ``--kv-unified`` over a shared KV pool of
        ``n_ctx * max_concurrency`` tokens and story creation runs alone on the
        worker, any context left after reserving the prompt, context safety margin,
        and ``max_tokens`` for JSON output can be used for thinking (capped at
        ``max_tokens``). Returns ``0`` when no spare context remains.

        Args:
            prompt: Full user prompt sent to the model, including any retry feedback.

        Returns:
            Non-negative thinking token budget (``0`` when no spare context remains).
        """
        total_ctx = self.n_ctx * self.max_concurrency
        safety_margin = self.llm_service.prompt_builder.calculate_context_safety_margin(
            self.n_ctx
        )
        # Short-circuit before calling /tokenize if the pool cannot even fit output + margin.
        max_possible_budget = total_ctx - safety_margin - self.max_tokens
        if max_possible_budget <= 0:
            return 0

        prompt_tokens = await asyncio.to_thread(self.count_tokens, prompt)
        available_tokens = max_possible_budget - prompt_tokens
        return max(0, min(available_tokens, self.max_tokens))

    async def schedule_general_task[T: BaseModel](
            self,
            user_input: str,
            response_model: type[T],
            max_tokens: int | None = None,
            temperature: float | None = None,
            repeat_penalty: float | None = None,
            max_retries: int = 3,
            validation_context: Any | None = None,
            enable_thinking: bool = False,
    ) -> T:
        """Enqueue an ad-hoc structured generation task and await its validated result.

        Args:
            user_input: Prompt text sent to the local LLM.
            response_model: Pydantic ``BaseModel`` subclass defining the output schema.
            max_tokens: Optional output token limit override.
            temperature: Optional sampling temperature override.
            repeat_penalty: Optional repetition penalty override.
            max_retries: Maximum validation retry attempts.
            validation_context: Optional context dictionary passed to Pydantic validation.
            enable_thinking: Whether to enable per-request reasoning via
                ``chat_template_kwargs`` (defaults to ``False``).

        Returns:
            Validated instance of ``response_model``.

        Raises:
            ExceedMaxRetriesError: If output fails validation after ``max_retries`` retries.
        """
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
                enable_thinking=enable_thinking,
            )
        )

        return await future

    async def worker(self):
        """Continuously dequeue and execute tasks from :attr:`task_queue`."""
        while True:
            task = await self.task_queue.get()

            try:
                await self.process_task(task)

            except asyncio.CancelledError:
                raise

            except Exception as exc:
                logger.exception(f"LLM task processing failed: {exc}")
                await task.fail(exc)

            finally:
                self.task_queue.task_done()

    async def process_task(self, task: QueueTask):
        """Dispatch and execute one queued story, general, or summary task.

        Args:
            task: Dequeued :class:`QueueTask` instance to process.
        """
        if isinstance(task, StoryCreationTask):
            session_narrative_id = task.session_narrative_id
            if task.prompt is None:
                prompt, validation_context, background_metadata = await asyncio.to_thread(
                    lambda: self.llm_service.create_story_prompt_and_stream_context(
                        session_narrative_id,
                        task.user_input,
                    )
                )

                task.prompt = prompt
                task.validation_context = validation_context
                task.background_metadata = background_metadata

            try:
                parser = StreamJsonParser(
                    task.validation_context,
                    background_metadata=task.background_metadata,
                )
                full_prompt = task.prompt + task.error_history
                # Enable bounded thinking only when the unified KV cache has spare
                # room beyond the prompt, safety margin, and JSON output allowance.
                thinking_budget = await self._compute_story_thinking_budget(full_prompt)
                enable_thinking = thinking_budget > 0
                extra_body: dict[str, Any] = {
                    "repeat_penalty": self.repeat_penalty,
                    "chat_template_kwargs": {
                        "enable_thinking": enable_thinking,
                    },
                }
                if enable_thinking:
                    extra_body["thinking_budget_tokens"] = thinking_budget

                stream = await self.client.chat.completions.create(
                    model="local-model",
                    messages=[{"role": "user", "content": full_prompt}],
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": task.response_model.__name__,
                            "schema": task.response_model.model_json_schema(),
                        },
                    },
                    max_tokens=self.max_tokens + thinking_budget,
                    temperature=self.temperature,
                    extra_body=extra_body,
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
                            item_type = (
                                StreamQueueItemType.backdrop
                                if isinstance(item, BackdropOutput)
                                else StreamQueueItemType.content
                            )
                            await task.stream_queue.put(
                                StreamQueueItem(
                                    type=item_type,
                                    content=item,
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

                story_result = parser.finish()

            except (ValidationError, InvalidModelResponseError) as exc:
                if isinstance(exc, ValidationError):
                    error_summary = "; ".join(
                        f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}"
                        for err in exc.errors()
                    )
                else:
                    error_summary = str(exc)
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
                            background_metadata=task.background_metadata,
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

            session_character_ids = list(story_result.involved_character_ids)

            # Share one concurrency pool across narrative transition evaluation and
            # per-character (update -> transition) pipelines, then commit everything
            # atomically against pre-transition active background IDs BEFORE applying
            # post-turn background transitions for subsequent turns.
            semaphore = asyncio.Semaphore(self.max_concurrency)
            narrative_transition_task = asyncio.create_task(
                self._run_narrative_transition(
                    session_narrative_id,
                    story_result,
                    semaphore,
                    task.max_retries,
                )
            )
            character_pipeline_tasks = [
                asyncio.create_task(
                    self._run_character_pipeline(
                        session_character_id,
                        story_result,
                        semaphore,
                        task.max_retries,
                    )
                )
                for session_character_id in session_character_ids
            ]
            all_post_story_tasks: list[asyncio.Task[Any]] = [
                narrative_transition_task,
                *character_pipeline_tasks,
            ]

            try:
                gathered = await asyncio.gather(*all_post_story_tasks)
            except BaseException as exc:
                for post_task in all_post_story_tasks:
                    if not post_task.done():
                        post_task.cancel()
                await asyncio.gather(*all_post_story_tasks, return_exceptions=True)

                if isinstance(exc, ExceedMaxRetriesError):
                    await task.stream_queue.put(
                        StreamQueueItem(type=StreamQueueItemType.error_fail, content=None)
                    )
                    logger.error(f"Post-story update/transition validation failed: {exc}")
                    return
                raise

            narrative_next_background_id: int | None = gathered[0]
            character_results: list[tuple[int, CharacterUpdateResponse, int | None]] = list(
                gathered[1:]
            )
            character_updates = [
                (session_character_id, update_result)
                for session_character_id, update_result, _ in character_results
            ]
            character_next_background_ids = {
                session_character_id: next_background_id
                for session_character_id, _, next_background_id in character_results
                if next_background_id is not None
            }

            if (
                character_updates
                or narrative_next_background_id is not None
                or character_next_background_ids
            ):
                persisted_turn = await asyncio.to_thread(
                    self.llm_service.push_story_and_character_updates,
                    session_narrative_id,
                    task.user_input,
                    story_result,
                    character_updates,
                    narrative_next_background_id=narrative_next_background_id,
                    character_next_background_ids=character_next_background_ids or None,
                )
            else:
                persisted_turn = await asyncio.to_thread(
                    self.llm_service.push_story_creation_result,
                    session_narrative_id=session_narrative_id,
                    user_input=task.user_input,
                    story_result=story_result,
                )

            await self._schedule_summaries_if_needed(
                session_narrative_id,
                task.user_input,
                session_character_ids,
            )

            await task.stream_queue.put(
                StreamQueueItem(type=StreamQueueItemType.done, content=persisted_turn)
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
                enable_thinking=task.enable_thinking,
            )

            if not task.future.done():
                task.future.set_result(requested_data)

        elif isinstance(task, SummaryTask):
            subtasks: list[StorySummaryTask | CharacterMemorySummaryTask] = []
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
                    if isinstance(subtask, StorySummaryTask):
                        target_desc = f"story narrative_id={subtask.session_narrative_id}"
                    elif isinstance(subtask, CharacterMemorySummaryTask):
                        target_desc = f"character memory session_character_id={subtask.session_character_id}"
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
                if isinstance(completed_subtask, StorySummaryTask):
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

                elif isinstance(completed_subtask, CharacterMemorySummaryTask):
                    if not isinstance(summary_result, CharacterMemorySummaryResponse):
                        raise InvalidOperationError(
                            "Character Memory Summary Task not returning CharacterMemorySummaryResponse"
                        )
                    try:
                        await asyncio.to_thread(
                            self.llm_service.push_character_memory_summary_result,
                            completed_subtask.session_character_id,
                            completed_subtask.new_cutoff_index,
                            summary_result,
                        )
                    except Exception:
                        logger.exception(
                            "Failed to persist character memory summary for session_character_id=%s.",
                            completed_subtask.session_character_id,
                        )
                else:
                    raise InvalidOperationError(
                        "Invalid Task Type in Summary Task db update"
                    )


        else:
            raise InvalidOperationError(f"Unsupported task type: {type(task)}")

    @staticmethod
    async def pull_stream_output(stream_queue: asyncio.Queue[StreamQueueItem]) -> AsyncIterator[StreamQueueItem]:
        """Yield events from ``stream_queue`` until a terminal ``done`` or ``error_fail`` event arrives.

        Args:
            stream_queue: Async queue populated by :meth:`process_task`.

        Yields:
            :class:`StreamQueueItem` events until ``done`` or ``error_fail``.
        """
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
        """Schedule story creation and yield streamed events until terminal completion.

        Args:
            session_narrative_id: Target ``SessionNarrative`` ID.
            user_input: User action or direction text driving the turn.

        Yields:
            :class:`StreamQueueItem` events until ``done`` or ``error_fail``.
        """
        stream_queue = await self.schedule_story_creation(
            session_narrative_id,
            user_input,
        )
        async for item in self.pull_stream_output(stream_queue):
            yield item
