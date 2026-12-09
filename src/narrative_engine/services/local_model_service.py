import json
import asyncio
from dataclasses import dataclass
import logging
from llama_cpp import Llama
from typing import Any, Iterator, AsyncIterator
from pydantic import TypeAdapter, BaseModel, ValidationError

from narrative_engine.config import MAX_TOKENS
from narrative_engine.exceptions import (
    InvalidModelResponseError,
    InvalidOperationError,
)
from narrative_engine.domain.schemas.llm_io import (
    StoryContentItem,
    StoryCreationResponse,
    CharacterUpdateResponse,
    StreamQueueItemType,
    StreamQueueItem,
    LMSStatus
)
from narrative_engine.domain.database import Database
from narrative_engine.prompts import PromptPack, resolve_prompt_pack
from narrative_engine.services.llm_service import LLMService


logger = logging.getLogger(__name__)


class StreamJsonParser:
    """Parse streamed story JSON and emit validated content items as they complete.

    The parser retains the complete response so :meth:`finish` can validate the
    final document after its individual content items have been streamed.
    """

    def __init__(
        self,
        validation_context: Any | None = None,
    ):
        """Initialize the parser with an optional Pydantic validation context.

        Args:
            validation_context: Context passed to Pydantic when validating story
                content and the completed story response.
        """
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
        """Consume a response chunk and yield each complete story content item.

        Args:
            chunk: The next text fragment from the model's streamed response.

        Yields:
            Validated narration or dialogue items completed by this chunk.

        Raises:
            InvalidModelResponseError: If the chunk completes malformed JSON or
                an invalid story content item.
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
        """Validate and return the complete story response.

        Raises:
            InvalidModelResponseError: If the response is incomplete.
            InvalidOperationError: If no response chunks were received.
            pydantic.ValidationError: If the complete JSON document does not
                match the story response schema.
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

@dataclass
class LLMTask:
    """Describe a prompt and validation settings for one model-generation task.

    Attributes:
        user_input: User-provided input associated with the task, if any.
        prompt: Prompt sent to the language model.
        response_model: Pydantic model used to validate the response.
        error_history: Validation feedback appended to a retry prompt.
        kwargs: Task-specific values consumed when processing the result.
        yield_response_type: Optional response types intended for incremental
            output handling.
        validation_context: Context supplied to Pydantic validators.
        retry_count: Number of retries already attempted.
        max_retries: Maximum number of retries allowed for the task.
    """

    user_input: str | None
    prompt: str
    response_model: type[BaseModel]
    error_history: str
    kwargs: dict[str, int]
    yield_response_type: list[type[BaseModel]] | None = None
    validation_context: Any | None = None
    retry_count: int = 0
    max_retries: int = 3


class LocalModelService:
    """Coordinate local model calls, streamed output, and atomic story updates.

    Story content is streamed as it is generated. Character updates are collected
    in memory and persisted together with the story after all required model
    responses have been validated.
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
        """Create the local model service and initialize its work queues.

        Args:
            database: Database used to build prompts and persist generated data.
            model_path: Filesystem path to the local language model.
            n_gpu_layers: Number of model layers to place on the GPU.
            n_ctx: Context window size configured for the model.
            verbose: Whether the model runtime should emit verbose logs.
            max_tokens: Maximum number of tokens requested per generation.
            temperature: Sampling temperature used for model generation.
            repeat_penalty: Penalty applied to repeated tokens.
            language: Optional built-in prompt language code (e.g. ``"en"``,
                ``"ko"``). Ignored when ``prompt_pack`` is provided.
            prompt_pack: Optional custom :class:`PromptPack` overriding
                ``language``.
        """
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
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.repeat_penalty = repeat_penalty
        self.llm_service = LLMService(database, prompt_pack=self.prompt_pack)
        self.status = LMSStatus.idle
        self._idle_event = asyncio.Event()
        self._idle_event.set()
        self._schedule_lock = asyncio.Lock()
        self.queue: asyncio.Queue[LLMTask] = asyncio.Queue()
        self.stream_queue: asyncio.Queue[StreamQueueItem] = asyncio.Queue()

    async def schedule_story_creation(
            self,
            session_narrative_id: int,
            user_input: str,
    ):
        """Build and enqueue a story-generation task for a session narrative.

        This method waits until the service is idle, clears stale stream events,
        and creates a prompt before adding the task to the worker queue.

        Args:
            session_narrative_id: Identifier of the narrative to continue.
            user_input: Direction or event supplied for the next story turn.

        Prompt-building errors are propagated after the service state is restored
        to idle.
        """
        async with self._schedule_lock:
            await self._idle_event.wait()
            self._idle_event.clear()
            self.status = LMSStatus.creating_story

            try:
                if not self.stream_queue.empty():
                    logger.info("Stream Queue is not empty before calling schedule_story_creation")
                    while not self.stream_queue.empty():
                        try:
                            self.stream_queue.get_nowait()
                            self.stream_queue.task_done()
                        except asyncio.QueueEmpty:
                            break

                allowed_ids, prompt = await asyncio.to_thread(
                    lambda: self.llm_service.create_story_prompt(
                        session_narrative_id,
                        user_input,
                        return_allowed_ids=True,
                    )
                )
                await self.queue.put(
                    LLMTask(
                        user_input=user_input,
                        prompt=prompt,
                        response_model=StoryCreationResponse,
                        error_history="",
                        kwargs={"session_narrative_id": session_narrative_id},
                        yield_response_type=None,
                        validation_context=self.llm_service.build_validation_context(allowed_ids),
                    )
                )
            except Exception:
                self.status = LMSStatus.idle
                self._idle_event.set()
                raise

    async def schedule_worker(self):
        """Continuously process queued tasks until the worker is cancelled.

        Task failures are logged and reported through the stream queue. The
        worker marks each task complete and signals when the service becomes idle.
        """
        while True:
            task = await self.queue.get()

            try:
                await self.process_task(task)

            except asyncio.CancelledError:
                raise

            except Exception as e:
                logger.exception(f"LLM task processing failed: {e}")

                if task.response_model == StoryCreationResponse:
                    await self.stream_queue.put(
                        StreamQueueItem(type=StreamQueueItemType.error_fail, content=None)
                    )

            finally:
                self.queue.task_done()

                if self.queue.empty():
                    self.status = LMSStatus.idle
                    self._idle_event.set()

    async def process_task(self, task: LLMTask):
        """Generate a story, collect character updates, and persist them atomically.

        Story content is streamed while the model generates it. Once the complete
        response validates, character update responses are generated and retained
        in memory. The story and all character updates are written in one database
        transaction only after every required response succeeds.

        Args:
            task: Story-generation task to process.

        Raises:
            InvalidOperationError: If required task data is missing or the task
                uses an unsupported response model.
        """
        if task.response_model == StoryCreationResponse:
            self.status = LMSStatus.creating_story
            try:
                parser = StreamJsonParser(task.validation_context)

                loop = asyncio.get_running_loop()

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
                        stream=True,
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
                            loop.call_soon_threadsafe(self.stream_queue.put_nowait, queue_item)

                await asyncio.to_thread(_run_stream)
                story_validated_data = parser.finish()

                if task.user_input is None:
                    raise InvalidOperationError(
                        "user input is None in story creation"
                    )
                if task.kwargs.get("session_narrative_id") is None:
                    raise InvalidOperationError(
                        "session narrative id is None in story creation"
                    )
                character_updates: list[tuple[int, CharacterUpdateResponse]] = []
                for character_id in story_validated_data.involved_character_ids:
                    character_update = await self._create_character_update(
                        character_id,
                        story_validated_data,
                    )
                    character_updates.append((character_id, character_update))

                self.status = LMSStatus.updating_db
                story_pushed_data = await asyncio.to_thread(
                    lambda: self.llm_service.push_story_and_character_updates(
                        task.kwargs["session_narrative_id"],
                        task.user_input,
                        story_validated_data,
                        character_updates,
                    )
                )

                await self.stream_queue.put(
                    StreamQueueItem(
                        type=StreamQueueItemType.done,
                        content=story_pushed_data,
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
                    await self.stream_queue.put(
                        StreamQueueItem(
                            type=StreamQueueItemType.error_retry,
                            content=None
                        )
                    )

                    await self.queue.put(
                        LLMTask(
                            user_input=task.user_input,
                            prompt=task.prompt,
                            response_model=task.response_model,
                            error_history=task.error_history + '\n' + feedback,
                            kwargs=task.kwargs,
                            yield_response_type=task.yield_response_type,
                            validation_context=task.validation_context,
                            retry_count=task.retry_count + 1,
                            max_retries=task.max_retries,
                        )
                    )

                else:
                    await self.stream_queue.put(
                        StreamQueueItem(
                            type=StreamQueueItemType.error_fail,
                            content=None
                        )
                    )
                    logger.error("LLM validation retry limit exceeded")

        else:
            raise InvalidOperationError(
                f"Invalid task added to asyncio queue: {str(task.response_model)}"
            )

    async def _create_character_update(
        self,
        session_character_id: int,
        story_result: StoryCreationResponse,
        max_retries: int = 3,
    ) -> CharacterUpdateResponse:
        """Generate and validate one character's response to a new story turn.

        The prompt includes the unpersisted story result after the narrative's
        stored turns. Schema validation failures are retried with feedback; other
        model or prompt errors are propagated to abort the pending batch write.

        Args:
            session_character_id: Identifier of the character to update.
            story_result: Newly generated story data used as the latest turn.
            max_retries: Maximum number of validation retries.

        Returns:
            The validated character status, memory, and opinion changes.

        Raises:
            InvalidOperationError: If all validation attempts fail or no response
                is produced.
        """
        self.status = LMSStatus.updating_character
        allowed_ids, prompt = await asyncio.to_thread(
            lambda: self.llm_service.create_character_update_prompt(
                session_character_id,
                story_result,
                return_allowed_ids=True,
            )
        )
        validation_context = self.llm_service.build_validation_context(allowed_ids)
        return await asyncio.to_thread(
            asyncio.run,
            self.generate_structured_output(
                prompt,
                CharacterUpdateResponse,
                max_retries=max_retries,
                validation_context=validation_context,
            ),
        )

    async def pull_stream_output(self) -> AsyncIterator[StreamQueueItem]:
        """Consume the active generation's events until it succeeds or fails.

        Call this after scheduling a story-generation task. Each yielded item is
        identified by :attr:`StreamQueueItem.type`:

        * ``content``: A complete, validated narration or dialogue item has just
          been produced. ``content`` contains a ``StoryContentItem`` that can be
          rendered or accumulated. It is streamed before persistence, so it is
          provisional until a later ``done`` event arrives.
        * ``error_retry``: The story response failed validation and the service
          has queued a regenerated story attempt. ``content`` is ``None``. Keep
          consuming the iterator to receive that attempt's output and eventual
          terminal event. Character-response validation retries happen inside
          the character update step and are not exposed as stream events.
        * ``done``: Story generation and all required character updates succeeded,
          and their database transaction committed. ``content`` contains the
          resulting ``SessionTurnRetrieve``. This is the success signal for the
          whole operation.
        * ``error_fail``: The operation could not complete, including its
          character updates or database write. ``content`` is ``None`` and the
          story and character changes were not committed. Any earlier ``content``
          events were provisional.

        The iterator ends after ``done`` or ``error_fail``. In a consumer, handle
        ``content`` for incremental display, continue after ``error_retry``, and
        treat only ``done`` as successful completion. The method waits until an
        event is available, so a producer must be active and eventually emit a
        terminal event for iteration to finish.

        Yields:
            The next content, retry, completion, or failure event from the worker.
        """
        while True:
            item = await self.stream_queue.get()
            self.stream_queue.task_done()

            yield item

            if item.type in {StreamQueueItemType.done, StreamQueueItemType.error_fail}:
                break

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
                    raise InvalidOperationError(
                        "Structured Generation validation retry limit exceeded."
                    ) from e

                error_history += (
                    "\n"
                    + self.llm_service.prompt_builder.build_validation_retry_feedback(
                        error_summary
                    )
                    + "\n"
                )
