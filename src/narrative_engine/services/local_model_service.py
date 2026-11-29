import json
import asyncio
from dataclasses import dataclass
import logging
from llama_cpp import Llama
from typing import Any, Iterator, AsyncIterator
from pydantic import TypeAdapter, BaseModel, ValidationError
from enum import Enum

from narrative_engine.domain.schemas.session_turn import SessionTurnRetrieve
from narrative_engine.exceptions import (
    ExternalServiceError,
    InvalidModelResponseError,
    InvalidOperationError,
    NarrativeEngineError,
)
from narrative_engine.domain.schemas.llm_io import StoryContentItem, StoryCreationResponse, CharacterUpdateResponse
from narrative_engine.domain.database import Database
from narrative_engine.services.llm_service import LLMService


logger = logging.getLogger(__name__)


class StreamJsonParser:
    def __init__(
        self,
        validation_context: Any | None = None,
    ):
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
    user_input: str | None
    prompt: str
    response_model: type[BaseModel]
    error_history: str
    kwargs: dict[str, int]
    yield_response_type: list[type[BaseModel]] | None = None
    validation_context: Any | None = None
    retry_count: int = 0
    max_retries: int = 3


class StreamQueueItemType(str, Enum):
    content = "content"
    done = "done"
    error_retry = "error_retry"
    error_fail = "error_fail"


class StreamQueueItem(BaseModel):
    type: StreamQueueItemType
    content: StoryContentItem | SessionTurnRetrieve | None


class LMSStatus(str, Enum):
    idle = "idle"
    creating_story = "creating_story"
    updating_character = "updating_character"


class LocalModelService:
    def __init__(
        self,
        database: Database,
        model_path: str,
        n_gpu_layers: int,
        n_ctx: int,
        verbose: bool = False,
        max_tokens: int = 128000,
        temperature: float = 0.8,
        repeat_penalty: float = 1.1,
    ):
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
        self.llm_service = LLMService(database)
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
                        validation_context=LLMService.allowed_id_config_generator(allowed_ids),
                    )
                )
            except Exception:
                self.status = LMSStatus.idle
                self._idle_event.set()
                raise

    async def schedule_character_update(
        self,
        session_character_id: int,
        session_turn_id: int,
    ):
        allowed_ids, prompt = await asyncio.to_thread(
            lambda: self.llm_service.create_character_update_prompt(
                session_character_id,
                return_allowed_ids=True
            )
        )
        await self.queue.put(
            LLMTask(
                user_input=None,
                prompt=prompt,
                response_model=CharacterUpdateResponse,
                error_history="",
                kwargs={
                    "session_turn_id": session_turn_id,
                    "session_character_id": session_character_id,
                },
                yield_response_type=None,
                validation_context=LLMService.allowed_id_config_generator(allowed_ids)
            )
        )

    async def schedule_worker(self):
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
                story_pushed_data = await asyncio.to_thread(
                    lambda: self.llm_service.push_story_creation_result(
                        task.kwargs["session_narrative_id"],
                        task.user_input,
                        story_validated_data
                    )
                )

                item_done = StreamQueueItem(type=StreamQueueItemType.done, content=story_pushed_data)
                await self.stream_queue.put(item_done)

                for character_id in story_validated_data.involved_character_ids:
                    await self.schedule_character_update(character_id, story_pushed_data.id)

            except (ValidationError, InvalidModelResponseError) as e:
                if isinstance(e, ValidationError):
                    error_summary = "; ".join(
                        f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}"
                        for err in e.errors()
                    )
                else:
                    error_summary = str(e)
                feedback = (
                    "=====\n"
                    "The previous JSON model_response failed schema validation.\n"
                    f"Validation errors: {error_summary}\n"
                    "Correct the errors and regenerate the complete model_response.\n"
                    "Return a JSON object only."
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

        elif task.response_model == CharacterUpdateResponse:
            self.status = LMSStatus.updating_character
            try:
                response = await asyncio.to_thread(
                    lambda: self.llm.create_chat_completion(
                        messages=[
                            {
                                "role": "user",
                                "content": task.prompt + task.error_history,
                            }
                        ],
                        response_format={
                            "type": "json_object",
                            "schema": task.response_model.model_json_schema(),
                        },
                        max_tokens=self.max_tokens,
                        temperature=self.temperature,
                        repeat_penalty=self.repeat_penalty,
                    )
                )

                response_text = response["choices"][0]["message"]["content"]

                character_validated_data = CharacterUpdateResponse.model_validate_json(
                    response_text,
                    context=task.validation_context
                )

                if task.kwargs.get("session_character_id") is None:
                    raise InvalidOperationError(
                        "session_character_id is None in character update"
                    )
                if task.kwargs.get("session_turn_id") is None:
                    raise InvalidOperationError(
                        "session_turn_id is None in character update"
                    )
                character_pushed_data = await asyncio.to_thread(
                    lambda: self.llm_service.push_character_update_result(
                        task.kwargs["session_character_id"],
                        task.kwargs["session_turn_id"],
                        character_validated_data
                    )
                )

            except ValidationError as e:
                error_summary = "; ".join(
                    f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}"
                    for err in e.errors()
                )
                feedback = (
                    "=====\n"
                    "The previous JSON model_response failed schema validation.\n"
                    f"Validation errors: {error_summary}\n"
                    "Correct the errors and regenerate the complete model_response.\n"
                    "Return a JSON object only."
                )
                if task.retry_count < task.max_retries:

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
                    logger.error("LLM validation retry limit exceeded")

        else:
            raise InvalidOperationError(
                f"Invalid task added to asyncio queue: {str(task.response_model)}"
            )

    async def pull_stream_output(self) -> AsyncIterator[StreamQueueItem]:
        while True:
            item = await self.stream_queue.get()
            self.stream_queue.task_done()

            yield item

            if item.type in {StreamQueueItemType.done, StreamQueueItemType.error_fail}:
                break