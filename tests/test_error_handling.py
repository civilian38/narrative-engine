import asyncio
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, ValidationError

from narrative_engine.domain.models import DialogueType
from narrative_engine.domain.schemas.llm_io import (
    CharacterUpdateResponse,
    StoryCreationResponse,
    StreamQueueItemType,
)
from narrative_engine.domain.schemas.session_dialogue import SessionDialogueCreate
from narrative_engine.exceptions import (
    ConfigurationError,
    ExternalServiceError,
    InvalidModelResponseError,
    OuterAPIError,
)
from narrative_engine.services import gemini_service, local_model_service
from narrative_engine.services.local_model_service import LLMTask


class ExampleResponse(BaseModel):
    value: int


def test_outer_api_error_remains_an_alias_for_external_service_error():
    assert OuterAPIError is ExternalServiceError


def test_invalid_dialogue_schema_raises_pydantic_validation_error():
    with pytest.raises(ValidationError, match="A dialogue must have a speaker"):
        SessionDialogueCreate(
            session_turn_id=1,
            kind=DialogueType.Dialogue,
            content="Hello",
            position=0,
        )


def test_gemini_requires_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(gemini_service, "load_dotenv", lambda: None)

    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY is not set"):
        gemini_service.generate_structured_response(
            prompt="Return a value.",
            response_model=ExampleResponse,
        )


def test_gemini_request_failure_is_reported_as_external_service_error(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    class FakeModels:
        @staticmethod
        def generate_content(**kwargs):
            raise RuntimeError("connection refused")

    class FakeClient:
        def __init__(self, **kwargs):
            self.models = FakeModels()

    monkeypatch.setattr(gemini_service.genai, "Client", FakeClient)

    with pytest.raises(ExternalServiceError, match="The Gemini request failed: connection refused"):
        gemini_service.generate_structured_response(
            prompt="Return a value.",
            response_model=ExampleResponse,
            max_retries=0,
        )


def test_gemini_invalid_model_response_has_its_own_error_type(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    class FakeModels:
        @staticmethod
        def generate_content(**kwargs):
            return SimpleNamespace(text='{"value": "not-an-integer"}')

    class FakeClient:
        def __init__(self, **kwargs):
            self.models = FakeModels()

    monkeypatch.setattr(gemini_service.genai, "Client", FakeClient)

    with pytest.raises(InvalidModelResponseError, match="invalid response after 1 attempts"):
        gemini_service.generate_structured_response(
            prompt="Return a value.",
            response_model=ExampleResponse,
            max_retries=0,
        )


def _run_local_story_task(monkeypatch, model, *, max_retries=0):
    monkeypatch.setattr(local_model_service, "Llama", lambda **kwargs: model)
    service = local_model_service.LocalModelService(
        database=None,
        model_path="unused.gguf",
        n_gpu_layers=0,
        n_ctx=128,
    )
    task = LLMTask(
        user_input="Continue the story.",
        prompt="Return a story.",
        response_model=StoryCreationResponse,
        error_history="",
        kwargs={"session_narrative_id": 1},
        validation_context={"allowed_ids": set()},
        max_retries=max_retries,
    )

    async def run():
        worker = asyncio.create_task(service.schedule_worker())
        await service.queue.put(task)
        try:
            return await asyncio.wait_for(service.stream_queue.get(), timeout=2)
        finally:
            worker.cancel()
            try:
                await worker
            except asyncio.CancelledError:
                pass

    return asyncio.run(run())


def test_local_model_request_failure_produces_stream_failure(monkeypatch):
    class FakeModel:
        @staticmethod
        def create_chat_completion(**kwargs):
            raise RuntimeError("server unavailable")

    result = _run_local_story_task(monkeypatch, FakeModel())

    assert result.type is StreamQueueItemType.error_fail


def test_local_model_invalid_response_produces_stream_failure(monkeypatch):
    class FakeModel:
        @staticmethod
        def create_chat_completion(**kwargs):
            return iter([
                {"choices": [{"delta": {"content": "{"}}]},
            ])

    result = _run_local_story_task(monkeypatch, FakeModel())

    assert result.type is StreamQueueItemType.error_fail


def test_local_model_character_update_retries_validation_failure(monkeypatch):
    class FakeModel:
        def __init__(self):
            self.responses = iter([
                '{"new_status": 3}',
                '{"new_status":"Alert", "new_memory":"The gate opened.", '
                '"opinion_alter":{"alter_data":[]}}',
            ])
            self.messages = []

        def create_chat_completion(self, **kwargs):
            self.messages.append(kwargs["messages"][0]["content"])
            return {"choices": [{"message": {"content": next(self.responses)}}]}

    fake_model = FakeModel()
    monkeypatch.setattr(local_model_service, "Llama", lambda **kwargs: fake_model)
    service = local_model_service.LocalModelService(
        database=None,
        model_path="unused.gguf",
        n_gpu_layers=0,
        n_ctx=128,
    )
    monkeypatch.setattr(
        service.llm_service,
        "create_character_update_prompt",
        lambda *args, **kwargs: ([2], "Update this character."),
    )

    result = asyncio.run(
        service._create_character_update(
            1,
            StoryCreationResponse.model_validate(
                {
                    "contents": [{"kind": "Narration", "content": "The gate opened."}],
                    "new_world_situation": "The gate is open.",
                    "involved_character_ids": [],
                },
                context={"allowed_ids": set()},
            ),
        )
    )

    assert isinstance(result, CharacterUpdateResponse)
    assert result.new_status == "Alert"
    assert len(fake_model.messages) == 2
    assert fake_model.messages[0] == "Update this character."
    assert "failed schema validation" in fake_model.messages[1]


def test_local_model_discards_partial_character_updates_when_later_update_fails(engine, monkeypatch):
    template = engine.create_template_narrative("Quest", "World", "Before")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Scout", "Calm")
    bob = engine.create_session_character(story.id, "Bob", "Guard", "Calm")
    engine.create_session_character_opinion(story.id, alice.id, bob.id, "Trust")
    engine.create_session_character_opinion(story.id, bob.id, alice.id, "Respect")

    class FakeModel:
        def __init__(self):
            self.character_calls = 0

        def create_chat_completion(self, **kwargs):
            if kwargs.get("stream"):
                response = (
                    '{"contents":[{"kind":"Narration","content":"The gate opens."}],'
                    f'"new_world_situation":"The gate is open.","involved_character_ids":[{alice.id},{bob.id}]'
                    '}'
                )
                return iter([
                    {"choices": [{"delta": {"content": response}}]},
                ])

            self.character_calls += 1
            if self.character_calls == 1:
                return {"choices": [{"message": {"content":
                    '{"new_status":"Alert","new_memory":"Alice saw the gate open.",'
                    '"opinion_alter":{"alter_data":[]}}'
                }}]}

            return {"choices": [{"message": {"content": "{}"}}]}

    monkeypatch.setattr(local_model_service, "Llama", lambda **kwargs: FakeModel())
    service = local_model_service.LocalModelService(
        database=engine.database,
        model_path="unused.gguf",
        n_gpu_layers=0,
        n_ctx=128,
    )

    async def run_task():
        worker = asyncio.create_task(service.schedule_worker())
        await service.queue.put(LLMTask(
            user_input="Open the gate.",
            prompt="Continue the story.",
            response_model=StoryCreationResponse,
            error_history="",
            kwargs={"session_narrative_id": story.id},
            validation_context={"allowed_ids": {alice.id, bob.id}},
            max_retries=0,
        ))
        try:
            return [item async for item in service.pull_stream_output()]
        finally:
            worker.cancel()
            try:
                await worker
            except asyncio.CancelledError:
                pass

    events = asyncio.run(run_task())

    assert [event.type for event in events][-1] is StreamQueueItemType.error_fail
    assert any(event.type is StreamQueueItemType.content for event in events)
    assert engine.list_session_turns(session_narrative_id=story.id) == []
    assert engine.get_session_narrative(story.id).situation == "Before"
    assert engine.get_session_character(alice.id).status == "Calm"
    assert engine.get_session_character(bob.id).status == "Calm"
    assert engine.list_session_character_memories_for_character(alice.id) == []
    assert engine.list_session_character_memories_for_character(bob.id) == []
