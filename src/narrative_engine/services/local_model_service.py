import json
import asyncio
from dataclasses import dataclass, field
from itertools import count
import logging
from llama_cpp import Llama
from typing import Any, Iterator, AsyncIterator
from pydantic import TypeAdapter, BaseModel, ValidationError

from narrative_engine.config import MAX_TOKENS
from narrative_engine.exceptions import (
    InvalidModelResponseError,
    InvalidOperationError, ExceedMaxRetriesError,
)
from narrative_engine.domain.schemas.llm_io import (
    StoryContentItem,
    StoryCreationResponse,
    CharacterUpdateResponse,
    StreamQueueItemType,
    StreamQueueItem,
    LMSStatus, CharacterMemorySummaryResponse, StorySummaryResponse
)
from narrative_engine.domain.database import Database
from narrative_engine.prompts import PromptPack, resolve_prompt_pack
from narrative_engine.services.llm_service import LLMService


logger = logging.getLogger(__name__)
WORK_PRIORITY = 1
WAIT_PRIORITY = 2
SCHEDULE_PRIORITY = 3
USER_INPUT_PRIORITY = 4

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
                                raise InvalidModelResponseError(
                                    f"The model returned invalid story content: {e}"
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
class LLMTask:
    priority: int
    user_input: str
    response_model: type[BaseModel]
    error_history: str
    validation_context: Any | None = None
    retry_count: int = 0
    max_retries: int = 3
    sequence: int = field(
        default_factory=_TASK_SEQUENCE.__next__,
        init=False,
        repr=False,
        compare=False,
    )

    def __lt__(self, other: "LLMTask") -> bool:
        return (self.priority, self.sequence) < (other.priority, other.sequence)

    async def fail(self, exc: Exception) -> None:
        pass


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
class SummaryStoryTask(LLMTask):
    new_cutoff_index: int
    session_narrative_id: int


@dataclass(kw_only=True)
class SummaryCharacterMemoryTask(LLMTask):
    new_cutoff_index: int
    character_id: int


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
class CharacterUpdateTask(LLMTask):
    session_narrative_id: int
    prompt: str
    stream_queue: asyncio.Queue[StreamQueueItem]
    target_character_id: int
    remaining_character_ids: list[int]
    story_data: StoryCreationResponse
    character_data: list[tuple[int, CharacterUpdateResponse]]

    async def fail(self, exc: Exception) -> None:
        await self.stream_queue.put(
            StreamQueueItem(type=StreamQueueItemType.error_fail, content=None)
        )


class LocalModelService:
    """Run local GGUF inference via a priority worker queue with atomic DB commits.

    Streams story items as they arrive, collects character updates in memory,
    and commits all turn and character changes together after validation.
    """

    def __init__(
        self,
        database: Database,
        model_path: str,
        n_gpu_layers: int,
        n_ctx: int,
        verbose: bool = False,
        max_tokens: int = MAX_TOKENS,
        temperature: float = 0.8,
        repeat_penalty: float = 1.1,
        language: str | None = None,
        prompt_pack: PromptPack | None = None,
    ):
        """Load the local GGUF model and initialize the prompt service and task queue.

        ``prompt_pack`` takes precedence over ``language`` when provided.
        """
        self._worker_task = None
        self.prompt_pack = resolve_prompt_pack(
            language=language,
            prompt_pack=prompt_pack,
        )
        self.database = database
        self.llm = Llama(
            model_path=model_path,
            n_gpu_layers=n_gpu_layers,
            n_ctx=n_ctx,
            verbose=verbose,
        )
        self.n_ctx = n_ctx
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.repeat_penalty = repeat_penalty
        self.llm_service = LLMService(database, prompt_pack=self.prompt_pack)
        self.task_queue: asyncio.PriorityQueue[LLMTask] = asyncio.PriorityQueue()

    def _make_token_counter(self):
        def count_tokens(text: str) -> int:
            return len(self.llm.tokenize(text.encode("utf-8"), add_bos=True, special=True))

        return count_tokens

    async def _schedule_story_summary_if_needed(
        self,
        session_narrative_id: int,
        sample_user_input: str,
    ) -> None:
        token_counter = self._make_token_counter()
        current_story_cutoff = await asyncio.to_thread(
            lambda: self.llm_service.get_session_narrative_cutoff_index(session_narrative_id)
        )
        story_cutoff_index = await asyncio.to_thread(
            lambda: self.llm_service.find_target_story_summary_cutoff_index(
                session_narrative_id,
                self.n_ctx,
                token_counter,
                sample_user_input=sample_user_input,  # sample as previous input
            )
        )

        if story_cutoff_index > current_story_cutoff:
            prompt = await asyncio.to_thread(
                lambda: self.llm_service.create_story_summary_prompt(
                    session_narrative_id,
                    story_cutoff_index - 1,
                    token_counter,
                    self.n_ctx,
                )
            )

            await self.task_queue.put(
                SummaryStoryTask(
                    priority=SCHEDULE_PRIORITY,
                    user_input=prompt,
                    response_model=StorySummaryResponse,
                    error_history="",
                    validation_context=self.llm_service.build_validation_context(),
                    new_cutoff_index=story_cutoff_index,
                    session_narrative_id=session_narrative_id,
                )
            )

    async def _schedule_character_memory_summaries_if_needed(
        self,
        session_narrative_id: int,
        character_ids: list[int],
    ) -> None:
        token_counter = self._make_token_counter()
        character_cutoff_index_dict = await asyncio.to_thread(
            lambda: self.llm_service.get_character_id_to_cutoff_index_dictionary(session_narrative_id)
        )

        for character_id in character_ids:
            memory_cutoff_index = await asyncio.to_thread(
                lambda cid=character_id: self.llm_service.find_target_character_memory_cutoff_index(
                    cid,
                    self.n_ctx,
                    token_counter,
                )
            )

            if memory_cutoff_index > character_cutoff_index_dict[character_id]:
                prompt = await asyncio.to_thread(
                    lambda cid=character_id, cutoff=memory_cutoff_index: (
                        self.llm_service.create_character_memory_summary_prompt(
                            cid,
                            cutoff - 1,
                            token_counter,
                            self.n_ctx,
                        )
                    )
                )

                await self.task_queue.put(
                    SummaryCharacterMemoryTask(
                        priority=SCHEDULE_PRIORITY,
                        user_input=prompt,
                        response_model=CharacterMemorySummaryResponse,
                        error_history="",
                        validation_context=self.llm_service.build_validation_context(),
                        new_cutoff_index=memory_cutoff_index,
                        character_id=character_id,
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

    async def process_task(self, task: LLMTask):
        if isinstance(task, StoryCreationTask):
            session_narrative_id = task.session_narrative_id
            if task.prompt is None:
                allowed_ids, prompt = await asyncio.to_thread(
                    lambda: self.llm_service.create_story_prompt(
                        session_narrative_id,
                        task.user_input,
                        return_allowed_ids=True,
                    )
                )

                task.prompt = prompt
                task.validation_context = self.llm_service.build_validation_context(allowed_ids)

            try:
                parser = StreamJsonParser(task.validation_context)
                loop = asyncio.get_running_loop()
                stream_queue = task.stream_queue

                def _run_stream():
                    model_response = self.llm.create_chat_completion(
                        messages=[{"role": "user", "content": task.prompt + task.error_history}],
                        response_format={
                            "type": "json_object",
                            "schema": task.response_model.model_json_schema(),
                        },
                        max_tokens=self.max_tokens,
                        temperature=self.temperature,
                        repeat_penalty=self.repeat_penalty,
                        stream=True
                    )

                    for chunk in model_response:
                        content = chunk["choices"][0]["delta"].get("content")
                        if content is None:
                            continue
                        for item in parser.stream_in(content):
                            queue_item = StreamQueueItem(
                                type=StreamQueueItemType.content,
                                content=item
                            )
                            loop.call_soon_threadsafe(stream_queue.put_nowait, queue_item)

                await asyncio.to_thread(_run_stream)
                story_validated_data = parser.finish()

                character_ids = list(story_validated_data.involved_character_ids)
                if character_ids:
                    character_id = character_ids.pop()
                    allowed_ids, prompt = await asyncio.to_thread(
                        lambda: self.llm_service.create_character_update_prompt(
                            character_id,
                            story_validated_data,
                            return_allowed_ids=True,
                        )
                    )
                    validation_context = self.llm_service.build_validation_context(allowed_ids)
                    await self.task_queue.put(
                        CharacterUpdateTask(
                            priority=WAIT_PRIORITY,
                            session_narrative_id=task.session_narrative_id,
                            user_input=task.user_input,
                            prompt=prompt,
                            response_model=CharacterUpdateResponse,
                            error_history="",
                            stream_queue=task.stream_queue,
                            validation_context=validation_context,
                            max_retries=task.max_retries,
                            target_character_id=character_id,
                            remaining_character_ids=character_ids,
                            story_data=story_validated_data,
                            character_data=[]
                        )
                    )

                else:
                    session_narrative_id = task.session_narrative_id
                    story_pushed_data = await asyncio.to_thread(
                        lambda: self.llm_service.push_story_creation_result(
                            session_narrative_id=session_narrative_id,
                            user_input=task.user_input,
                            creation_result=story_validated_data
                        )
                    )

                    await self._schedule_story_summary_if_needed(
                        session_narrative_id,
                        task.user_input,
                    )

                    await task.stream_queue.put(
                        StreamQueueItem(
                            type=StreamQueueItemType.done,
                            content=story_pushed_data
                        )
                    )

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
                            priority=WORK_PRIORITY,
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

        elif isinstance(task, CharacterUpdateTask):
            try:
                character_update_data = await asyncio.to_thread(
                    lambda: self.generate_structured_output(
                        task.prompt,
                        CharacterUpdateResponse,
                        max_retries=task.max_retries,
                        validation_context=task.validation_context,
                    )
                )
                character_data_list = task.character_data
                character_data_list.append((task.target_character_id, character_update_data))
                story_data = task.story_data

                if task.remaining_character_ids:
                    # schedule another character update
                    remaining_character_ids = task.remaining_character_ids
                    to_update_character_id = remaining_character_ids.pop()
                    allowed_ids, prompt = await asyncio.to_thread(
                        lambda: self.llm_service.create_character_update_prompt(
                            to_update_character_id,
                            story_data,
                            return_allowed_ids=True
                        )
                    )
                    validation_context = self.llm_service.build_validation_context(allowed_ids)
                    await self.task_queue.put(
                        CharacterUpdateTask(
                            priority=WAIT_PRIORITY,
                            session_narrative_id=task.session_narrative_id,
                            user_input=task.user_input,
                            prompt=prompt,
                            response_model=CharacterUpdateResponse,
                            error_history="",
                            stream_queue=task.stream_queue,
                            validation_context=validation_context,
                            max_retries=task.max_retries,
                            target_character_id=to_update_character_id,
                            remaining_character_ids=remaining_character_ids,
                            story_data=story_data,
                            character_data=character_data_list
                        )
                    )

                else:
                    # update DB
                    session_narrative_id = task.session_narrative_id
                    story_pushed_data = await asyncio.to_thread(
                        lambda: self.llm_service.push_story_and_character_updates(
                            session_narrative_id,
                            task.user_input,
                            story_data,
                            character_data_list
                        )
                    )

                    await self._schedule_story_summary_if_needed(
                        session_narrative_id,
                        task.user_input,
                    )
                    await self._schedule_character_memory_summaries_if_needed(
                        session_narrative_id,
                        [character_id for character_id, _ in character_data_list],
                    )

                    await task.stream_queue.put(
                        StreamQueueItem(
                            type=StreamQueueItemType.done,
                            content=story_pushed_data
                        )
                    )

            except ExceedMaxRetriesError as e:
                await task.stream_queue.put(
                    StreamQueueItem(
                        type=StreamQueueItemType.error_fail,
                        content=None
                    )
                )
                logger.error(f"LLM validation retry limit exceeded: {e}")

        elif isinstance(task, GeneralTask):
            max_tokens = task.max_tokens
            temperature = task.temperature
            repeat_penalty = task.repeat_penalty
            requested_data = await asyncio.to_thread(
                lambda: self.generate_structured_output(
                    task.user_input,
                    task.response_model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    repeat_penalty=repeat_penalty,
                    max_retries=task.max_retries,
                    validation_context=task.validation_context,
                )
            )

            if not task.future.done():
                task.future.set_result(requested_data)

        elif isinstance(task, SummaryStoryTask):
            summary_result = await asyncio.to_thread(
                lambda: self.generate_structured_output(
                    task.user_input,
                    task.response_model,
                    validation_context=task.validation_context,
                )
            )

            await asyncio.to_thread(
                lambda: self.llm_service.push_story_summary_result(
                    task.session_narrative_id,
                    task.new_cutoff_index,
                    summary_result,
                )
            )

        elif isinstance(task, SummaryCharacterMemoryTask):
            summary_result = await asyncio.to_thread(
                lambda: self.generate_structured_output(
                    task.user_input,
                    task.response_model,
                    validation_context=task.validation_context,
                )
            )

            await asyncio.to_thread(
                lambda: self.llm_service.push_character_memory_summary_result(
                    task.character_id,
                    task.new_cutoff_index,
                    summary_result,
                )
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

    async def start(self):
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self.worker())

    async def stop(self):
        if self._worker_task:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None

    def generate_structured_output[T: BaseModel](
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
            response = self.llm.create_chat_completion(
                messages=[{"role": "user", "content": user_input + error_history}],
                response_format={
                    "type": "json_object",
                    "schema": response_model.model_json_schema()
                },
                max_tokens = self.max_tokens if max_tokens is None else max_tokens,
                temperature = self.temperature if temperature is None else temperature,
                repeat_penalty = self.repeat_penalty if repeat_penalty is None else repeat_penalty,
            )
            response_text = response["choices"][0]["message"]["content"]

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
                    + self.llm_service.prompt_builder.build_validation_retry_feedback(
                        error_summary
                    )
                    + "\n"
                )
