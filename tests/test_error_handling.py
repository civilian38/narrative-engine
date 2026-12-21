import asyncio

import pytest
from pydantic import BaseModel, ValidationError

from narrative_engine.domain.models import DialogueType
from narrative_engine.domain.schemas.llm_io import (
    CharacterUpdateResponse,
    StoryCreationResponse,
    StreamQueueItemType,
)
from narrative_engine.domain.schemas.session_dialogue import SessionDialogueCreate
from narrative_engine.engine import NarrativeEngine
from narrative_engine.exceptions import (
    ExceedMaxRetriesError,
    ExternalServiceError,
    OuterAPIError,
)
from narrative_engine.services import local_model_service
from narrative_engine.services.local_model_service import (
    StoryCreationTask,
    USER_INPUT_PRIORITY,
)
from tests._fake_llm import (
    attach_fake_llm,
    make_completion,
    make_stream,
    patch_llama_server,
)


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


def _run_local_story_task(monkeypatch, create_fn, *, max_retries=0):
    patch_llama_server(monkeypatch)
    service = local_model_service.LocalModelService(
        database=None,
        model_path="unused.gguf",
        n_gpu_layers=0,
        n_ctx=128,
    )
    attach_fake_llm(service, create=create_fn)

    async def run():
        stream_queue = asyncio.Queue()
        task = StoryCreationTask(
            priority=USER_INPUT_PRIORITY,
            session_narrative_id=1,
            user_input="Continue the story.",
            prompt="Return a story.",
            response_model=StoryCreationResponse,
            error_history="",
            stream_queue=stream_queue,
            validation_context={"allowed_ids": set()},
            max_retries=max_retries,
        )
        await service.start()
        await service.task_queue.put(task)
        try:
            return await asyncio.wait_for(stream_queue.get(), timeout=2)
        finally:
            await service.stop()

    return asyncio.run(run())


def test_local_model_request_failure_produces_stream_failure(monkeypatch):
    async def failing_create(**kwargs):
        raise RuntimeError("server unavailable")

    result = _run_local_story_task(monkeypatch, failing_create)

    assert result.type is StreamQueueItemType.error_fail


def test_local_model_invalid_response_produces_stream_failure(monkeypatch):
    async def invalid_stream_create(**kwargs):
        return make_stream(["{"])

    result = _run_local_story_task(monkeypatch, invalid_stream_create)

    assert result.type is StreamQueueItemType.error_fail


def test_local_model_character_update_retries_validation_failure(monkeypatch):
    responses = iter([
        '{"new_status": 3}',
        '{"new_status":"Alert", "new_memory":"The gate opened.", '
        '"opinion_alter":{"alter_data":[]}}',
    ])
    messages = []

    async def fake_create(**kwargs):
        messages.append(kwargs["messages"][0]["content"])
        return make_completion(next(responses))

    patch_llama_server(monkeypatch)
    service = local_model_service.LocalModelService(
        database=None,
        model_path="unused.gguf",
        n_gpu_layers=0,
        n_ctx=128,
    )
    attach_fake_llm(service, create=fake_create)

    async def run():
        try:
            return await service.generate_structured_output(
                "Update this character.",
                CharacterUpdateResponse,
                validation_context={"allowed_ids": {2}},
            )
        finally:
            await service.stop()

    result = asyncio.run(run())

    assert isinstance(result, CharacterUpdateResponse)
    assert result.new_status == "Alert"
    assert len(messages) == 2
    assert messages[0] == "Update this character."
    assert "failed schema validation" in messages[1]


def test_generate_structured_output_raises_exceed_max_retries_error(monkeypatch):
    calls = 0

    async def always_invalid_create(**kwargs):
        nonlocal calls
        calls += 1
        return make_completion('{"new_status": 123}')

    patch_llama_server(monkeypatch)
    service = local_model_service.LocalModelService(
        database=None,
        model_path="unused.gguf",
        n_gpu_layers=0,
        n_ctx=128,
    )
    attach_fake_llm(service, create=always_invalid_create)

    async def run():
        try:
            await service.generate_structured_output(
                "Update this character.",
                CharacterUpdateResponse,
                max_retries=2,
                validation_context={"allowed_ids": set()},
            )
        finally:
            await service.stop()

    with pytest.raises(ExceedMaxRetriesError, match="retry limit exceeded"):
        asyncio.run(run())

    assert calls == 3


def test_local_model_discards_partial_character_updates_when_later_update_fails(engine, monkeypatch):
    template = engine.create_template_narrative_with_background("Quest", "World", "Before")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Scout", "Calm")
    bob = engine.create_session_character(story.id, "Bob", "Guard", "Calm")
    engine.create_session_character_opinion(story.id, alice.id, bob.id, "Trust")
    engine.create_session_character_opinion(story.id, bob.id, alice.id, "Respect")

    character_calls = 0

    async def fake_create(**kwargs):
        nonlocal character_calls
        if kwargs.get("stream"):
            response = (
                '{"contents":[{"kind":"Narration","content":"The gate opens."}],'
                '"event_summary":"The gate opened.",'
                f'"new_world_situation":"The gate is open.","involved_character_ids":[{alice.id},{bob.id}]'
                '}'
            )
            return make_stream([response])

        character_calls += 1
        if character_calls == 1:
            return make_completion(
                '{"new_status":"Alert","new_memory":"Alice saw the gate open.",'
                '"opinion_alter":{"alter_data":[]}}'
            )

        return make_completion("{}")

    patch_llama_server(monkeypatch)
    service = local_model_service.LocalModelService(
        database=engine.database,
        model_path="unused.gguf",
        n_gpu_layers=0,
        n_ctx=128,
    )
    attach_fake_llm(service, create=fake_create)

    async def run_task():
        stream_queue = asyncio.Queue()
        await service.start()
        await service.task_queue.put(
            StoryCreationTask(
                priority=USER_INPUT_PRIORITY,
                session_narrative_id=story.id,
                user_input="Open the gate.",
                prompt="Continue the story.",
                response_model=StoryCreationResponse,
                error_history="",
                stream_queue=stream_queue,
                validation_context={"allowed_ids": {alice.id, bob.id}},
                max_retries=0,
            )
        )
        try:
            return [item async for item in service.pull_stream_output(stream_queue)]
        finally:
            await service.stop()

    events = asyncio.run(run_task())

    assert [event.type for event in events][-1] is StreamQueueItemType.error_fail
    assert any(event.type is StreamQueueItemType.content for event in events)
    assert engine.list_session_turns(session_narrative_id=story.id) == []
    assert engine.get_session_narrative(story.id).situation == "Before"
    assert engine.get_session_character(alice.id).status == "Calm"
    assert engine.get_session_character(bob.id).status == "Calm"
    assert engine.list_session_character_memories_for_character(alice.id) == []
    assert engine.list_session_character_memories_for_character(bob.id) == []


def test_engine_async_lifecycle_and_general_structured_output(tmp_path, monkeypatch):
    class SummaryOutput(BaseModel):
        mood: str
        location: str

    responses = iter([
        '{"mood": 123}',
        '{"mood": "tense", "location": "lighthouse"}',
        '{"mood": 123}',
        '{"mood": 456}',
    ])

    async def fake_create(**kwargs):
        return make_completion(next(responses))

    patch_llama_server(monkeypatch, create=fake_create)
    monkeypatch.setattr(
        "narrative_engine.engine.resolve_model_path",
        lambda **kwargs: str(tmp_path / "test-model.gguf"),
    )

    async def run():
        async with NarrativeEngine(
            db_path=str(tmp_path / "async_test.db"),
            repo_id="test/model",
        ) as engine:
            await engine.initialize()
            assert engine.local_model_service._worker_task is not None
            assert not engine.local_model_service._worker_task.done()

            result = await engine.generate_structured_output(
                user_input="Summarize the scene.",
                response_model=SummaryOutput,
                max_retries=1,
            )
            assert result == SummaryOutput(mood="tense", location="lighthouse")

            with pytest.raises(ExceedMaxRetriesError):
                await engine.generate_structured_output(
                    user_input="Summarize again.",
                    response_model=SummaryOutput,
                    max_retries=1,
                )

            # Prompt construction failure on missing session produces error_fail.
            events = [
                event
                async for event in engine.stream_story_creation(99999, "Continue.")
            ]
            assert [event.type for event in events] == [StreamQueueItemType.error_fail]

        assert engine.local_model_service._worker_task is None

    asyncio.run(run())
