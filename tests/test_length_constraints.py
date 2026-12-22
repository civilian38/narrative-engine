import asyncio
from pathlib import Path
import re

from alembic import command
from alembic.config import Config
from pydantic import ValidationError
import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from narrative_engine.config import (
    MAX_BACKDROP_LENGTH,
    MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH,
    MAX_CHARACTER_BACKGROUND_LENGTH,
    MAX_CHARACTER_STATUS_LENGTH,
    MAX_EMOTION_LENGTH,
    MAX_MEMORY_LENGTH,
    MAX_MEMORY_SUMMARY_BLOCK_LENGTH,
    MAX_OPINION_LENGTH,
    MAX_STORY_SUMMARY_BLOCK_LENGTH,
    MAX_TURN_EVENT_SUMMARY_LENGTH,
    MAX_WORLD_BACKGROUND_LENGTH,
    MAX_WORLD_SITUATION_LENGTH,
)
from narrative_engine.domain.database import Database
from narrative_engine.domain.models import (
    DialogueType,
    SessionCharacter,
    SessionCharacterMemory,
    SessionCharacterOpinion,
    SessionDialogue,
    SessionNarrative,
    SessionTurn,
    TemplateCharacter,
    TemplateNarrative,
)
from narrative_engine.domain.schemas.llm_io import (
    CharacterMemorySummaryResponse,
    CharacterUpdateResponse,
    OpinionAlter,
    StoryCreationResponse,
    StorySummaryResponse,
)
from narrative_engine.prompts import EN_PROMPT_PACK, KO_PROMPT_PACK
from narrative_engine.services import local_model_service
from narrative_engine.services.llm_service import LLMService
from narrative_engine.services.local_model_service import (
    StoryCreationTask,
    CharacterMemorySummaryTask,
    StorySummaryTask,
    SummaryTask,
    USER_INPUT_PRIORITY,
)
from tests._fake_llm import (
    attach_fake_llm,
    make_completion,
    make_stream,
    patch_llama_server,
)


def test_crud_length_constraints_for_situation_status_opinion_and_memory(engine):
    # TemplateNarrative.initial_situation (max 1000)
    template = engine.create_template_narrative_with_background(
        "World",
        "Description",
        "s" * MAX_WORLD_SITUATION_LENGTH,
    )
    assert len(template.initial_situation) == MAX_WORLD_SITUATION_LENGTH

    with pytest.raises(ValidationError):
        engine.create_template_narrative_with_background(
            "World Too Long",
            "Description",
            "s" * (MAX_WORLD_SITUATION_LENGTH + 1),
        )
    with pytest.raises(ValidationError):
        engine.update_template_narrative(
            template.id,
            initial_situation="s" * (MAX_WORLD_SITUATION_LENGTH + 1),
        )

    # TemplateCharacter.initial_status (max 500)
    template_char = engine.create_template_character_with_background(
        template.id,
        "Mira",
        "Cartographer",
        "c" * MAX_CHARACTER_STATUS_LENGTH,
    )
    assert len(template_char.initial_status) == MAX_CHARACTER_STATUS_LENGTH

    with pytest.raises(ValidationError):
        engine.create_template_character_with_background(
            template.id,
            "Too Long",
            "Desc",
            "c" * (MAX_CHARACTER_STATUS_LENGTH + 1),
        )
    with pytest.raises(ValidationError):
        engine.create_template_character_with_background(template.id, "Empty BG", "", "Calm")
    with pytest.raises(ValidationError):
        engine.create_template_character_with_background(
            template.id,
            "Long BG",
            "b" * (MAX_CHARACTER_BACKGROUND_LENGTH + 1),
            "Calm",
        )
    char_bg_max = engine.create_template_character_background(
        template_char.id,
        "max_bg",
        "b" * MAX_CHARACTER_BACKGROUND_LENGTH,
    )
    assert len(char_bg_max.background) == MAX_CHARACTER_BACKGROUND_LENGTH
    with pytest.raises(ValidationError):
        engine.create_template_character_background(template_char.id, "empty_bg", "")
    with pytest.raises(ValidationError):
        engine.create_template_character_background(
            template_char.id,
            "too_long_bg",
            "b" * (MAX_CHARACTER_BACKGROUND_LENGTH + 1),
        )
    with pytest.raises(ValidationError):
        engine.update_template_character_background(char_bg_max.id, background="")
    with pytest.raises(ValidationError):
        engine.update_template_character_background(
            char_bg_max.id,
            background="b" * (MAX_CHARACTER_BACKGROUND_LENGTH + 1),
        )
    assert template_char.initial_background_id is not None
    char_tr_max = engine.create_template_character_background_transition(
        template_char.id,
        template_char.initial_background_id,
        char_bg_max.id,
        "c" * MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH,
    )
    assert len(char_tr_max.condition) == MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH
    with pytest.raises(ValidationError):
        engine.create_template_character_background_transition(
            template_char.id,
            char_bg_max.id,
            template_char.initial_background_id,
            "",
        )
    with pytest.raises(ValidationError):
        engine.create_template_character_background_transition(
            template_char.id,
            char_bg_max.id,
            template_char.initial_background_id,
            "c" * (MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH + 1),
        )
    with pytest.raises(ValidationError):
        engine.update_template_character_background_transition(char_tr_max.id, condition="")
    with pytest.raises(ValidationError):
        engine.update_template_character_background_transition(
            char_tr_max.id,
            condition="c" * (MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH + 1),
        )
    with pytest.raises(ValidationError):
        engine.update_template_character(
            template_char.id,
            initial_status="c" * (MAX_CHARACTER_STATUS_LENGTH + 1),
        )

    # SessionNarrative.situation (max 1000) and pre_cutoff_story_summary (max 1200)
    story = engine.create_session_narrative(template.id)
    assert len(story.situation) == MAX_WORLD_SITUATION_LENGTH
    with pytest.raises(ValidationError):
        engine.update_session_narrative(
            story.id,
            situation="s" * (MAX_WORLD_SITUATION_LENGTH + 1),
        )
    assert len(
        engine.update_session_narrative_story_compaction(
            story.id,
            story_cutoff_index=1,
            pre_cutoff_story_summary="p" * MAX_STORY_SUMMARY_BLOCK_LENGTH,
        ).pre_cutoff_story_summary
    ) == MAX_STORY_SUMMARY_BLOCK_LENGTH
    with pytest.raises(ValidationError):
        engine.update_session_narrative_story_compaction(
            story.id,
            story_cutoff_index=1,
            pre_cutoff_story_summary="p" * (MAX_STORY_SUMMARY_BLOCK_LENGTH + 1),
        )

    # SessionCharacter.status (max 500) and pre_cutoff_memory_summary (max 900)
    mira = engine.list_session_characters(session_narrative_id=story.id)[0]
    assert len(mira.status) == MAX_CHARACTER_STATUS_LENGTH
    with pytest.raises(ValidationError):
        engine.create_session_character(
            story.id,
            "Invalid",
            "Desc",
            "c" * (MAX_CHARACTER_STATUS_LENGTH + 1),
        )
    with pytest.raises(ValidationError):
        engine.update_session_character(
            mira.id,
            status="c" * (MAX_CHARACTER_STATUS_LENGTH + 1),
        )
    assert len(
        engine.update_session_character_memory_compaction(
            mira.id,
            memory_cutoff_index=1,
            pre_cutoff_memory_summary="m" * MAX_MEMORY_SUMMARY_BLOCK_LENGTH,
        ).pre_cutoff_memory_summary
    ) == MAX_MEMORY_SUMMARY_BLOCK_LENGTH
    with pytest.raises(ValidationError):
        engine.update_session_character_memory_compaction(
            mira.id,
            memory_cutoff_index=1,
            pre_cutoff_memory_summary="m" * (MAX_MEMORY_SUMMARY_BLOCK_LENGTH + 1),
        )

    doyoon = engine.create_session_character(story.id, "Doyoon", "Guard", "Watchful")

    # SessionCharacterOpinion.opinion (1 to 300; previously 150)
    opinion = engine.create_session_character_opinion(
        story.id,
        mira.id,
        doyoon.id,
        "o" * MAX_OPINION_LENGTH,
    )
    assert len(opinion.opinion) == MAX_OPINION_LENGTH

    with pytest.raises(ValidationError):
        engine.update_session_character_opinion(
            opinion.id,
            opinion="o" * (MAX_OPINION_LENGTH + 1),
        )

    # SessionTurn.event_summary (0 to 400)
    turn = engine.create_session_turn(
        story.id,
        "Look around",
        [],
        event_summary="e" * MAX_TURN_EVENT_SUMMARY_LENGTH,
    )
    assert len(turn.event_summary) == MAX_TURN_EVENT_SUMMARY_LENGTH

    with pytest.raises(ValidationError):
        engine.create_session_turn(
            story.id,
            "Too long summary",
            [],
            event_summary="e" * (MAX_TURN_EVENT_SUMMARY_LENGTH + 1),
        )
    with pytest.raises(ValidationError):
        engine.update_session_turn(
            turn.id,
            event_summary="e" * (MAX_TURN_EVENT_SUMMARY_LENGTH + 1),
        )
    with pytest.raises(ValidationError):
        engine.update_session_turn(
            turn.id,
            event_summary=None,
        )

    # TemplateNarrativeBackground.background (1 to 1000) & Transition.condition (1 to 500)
    bg_max = engine.create_template_narrative_background(
        template.id,
        "max_world_bg",
        "b" * MAX_WORLD_BACKGROUND_LENGTH,
    )
    assert len(bg_max.background) == MAX_WORLD_BACKGROUND_LENGTH
    with pytest.raises(ValidationError):
        engine.create_template_narrative_with_background("Empty BG", "", "Start")
    with pytest.raises(ValidationError):
        engine.create_template_narrative_with_background(
            "Long BG",
            "b" * (MAX_WORLD_BACKGROUND_LENGTH + 1),
            "Start",
        )
    with pytest.raises(ValidationError):
        engine.create_template_narrative_background(template.id, "empty_world_bg", "")
    with pytest.raises(ValidationError):
        engine.create_template_narrative_background(
            template.id,
            "too_long_world_bg",
            "b" * (MAX_WORLD_BACKGROUND_LENGTH + 1),
        )
    with pytest.raises(ValidationError):
        engine.update_template_narrative_background(bg_max.id, background="")
    with pytest.raises(ValidationError):
        engine.update_template_narrative_background(
            bg_max.id,
            background="b" * (MAX_WORLD_BACKGROUND_LENGTH + 1),
        )

    assert template.initial_background_id is not None
    tr_max = engine.create_template_narrative_background_transition(
        template.id,
        template.initial_background_id,
        bg_max.id,
        "c" * MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH,
    )
    assert len(tr_max.condition) == MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH
    with pytest.raises(ValidationError):
        engine.create_template_narrative_background_transition(
            template.id,
            bg_max.id,
            template.initial_background_id,
            "",
        )
    with pytest.raises(ValidationError):
        engine.create_template_narrative_background_transition(
            template.id,
            bg_max.id,
            template.initial_background_id,
            "c" * (MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH + 1),
        )
    with pytest.raises(ValidationError):
        engine.update_template_narrative_background_transition(tr_max.id, condition="")
    with pytest.raises(ValidationError):
        engine.update_template_narrative_background_transition(
            tr_max.id,
            condition="c" * (MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH + 1),
        )

    # SessionCharacterMemory.memory (1 to 500)
    memory = engine.create_session_character_memory(
        mira.id,
        turn.id,
        "m" * MAX_MEMORY_LENGTH,
    )
    assert len(memory.memory) == MAX_MEMORY_LENGTH

    with pytest.raises(ValidationError):
        engine.update_session_character_memory(
            memory.id,
            memory="m" * (MAX_MEMORY_LENGTH + 1),
        )


def test_llm_io_schema_length_validators_and_english_descriptions():
    # Output schema descriptions must be English-only and non-empty.
    for schema_cls in (
        StoryCreationResponse,
        CharacterUpdateResponse,
        StorySummaryResponse,
        CharacterMemorySummaryResponse,
    ):
        schema = schema_cls.model_json_schema()
        schema_text = str(schema)
        assert re.search(r"[\uAC00-\uD7A3]", schema_text) is None
        for prop in schema["properties"].values():
            assert prop.get("description", "").strip() != ""

    # Verify JSON field ordering enforces backdrop + streaming first (story) and memory-first causality (character update).
    assert list(StoryCreationResponse.model_fields) == [
        "backdrop",
        "contents",
        "event_summary",
        "new_world_situation",
        "involved_character_ids",
    ]
    assert list(CharacterUpdateResponse.model_fields) == [
        "new_memory",
        "opinion_alter",
        "new_status",
    ]

    # StoryCreationResponse.event_summary and new_world_situation boundaries
    valid_story = StoryCreationResponse.model_validate(
        {
            "contents": [{"kind": "Narration", "content": "A bell tolls."}],
            "event_summary": "e" * MAX_TURN_EVENT_SUMMARY_LENGTH,
            "new_world_situation": "w" * MAX_WORLD_SITUATION_LENGTH,
            "involved_character_ids": [1],
        },
        context={"allowed_ids": {1}},
    )
    assert len(valid_story.event_summary) == MAX_TURN_EVENT_SUMMARY_LENGTH
    assert len(valid_story.new_world_situation) == MAX_WORLD_SITUATION_LENGTH

    with pytest.raises(ValidationError, match="event_summary"):
        StoryCreationResponse.model_validate(
            {
                "contents": [{"kind": "Narration", "content": "A bell tolls."}],
                "event_summary": "",
                "new_world_situation": "ok",
                "involved_character_ids": [1],
            },
            context={"allowed_ids": {1}},
        )

    with pytest.raises(ValidationError, match="event_summary"):
        StoryCreationResponse.model_validate(
            {
                "contents": [{"kind": "Narration", "content": "A bell tolls."}],
                "event_summary": "e" * (MAX_TURN_EVENT_SUMMARY_LENGTH + 1),
                "new_world_situation": "ok",
                "involved_character_ids": [1],
            },
            context={"allowed_ids": {1}},
        )

    with pytest.raises(ValidationError, match="new_world_situation"):
        StoryCreationResponse.model_validate(
            {
                "contents": [{"kind": "Narration", "content": "A bell tolls."}],
                "event_summary": "A bell tolled.",
                "new_world_situation": "w" * (MAX_WORLD_SITUATION_LENGTH + 1),
                "involved_character_ids": [1],
            },
            context={"allowed_ids": {1}},
        )

    # CharacterUpdateResponse.new_status, new_memory, and OpinionAlter.new_opinion boundaries
    valid_update = CharacterUpdateResponse.model_validate(
        {
            "new_status": "c" * MAX_CHARACTER_STATUS_LENGTH,
            "new_memory": "m" * MAX_MEMORY_LENGTH,
            "opinion_alter": {
                "alter_data": [
                    {
                        "target_character_name": "Bob",
                        "target_character_id": 2,
                        "new_opinion": "o" * MAX_OPINION_LENGTH,
                    }
                ]
            },
        },
        context={"allowed_ids": {2}},
    )
    assert len(valid_update.new_status) == MAX_CHARACTER_STATUS_LENGTH
    assert len(valid_update.new_memory) == MAX_MEMORY_LENGTH
    assert len(valid_update.opinion_alter.alter_data[0].new_opinion) == MAX_OPINION_LENGTH

    with pytest.raises(ValidationError, match="new_status"):
        CharacterUpdateResponse.model_validate(
            {
                "new_status": "c" * (MAX_CHARACTER_STATUS_LENGTH + 1),
                "new_memory": "ok",
                "opinion_alter": {"alter_data": []},
            },
            context={"allowed_ids": {2}},
        )

    with pytest.raises(ValidationError, match="new_memory"):
        CharacterUpdateResponse.model_validate(
            {
                "new_status": "ok",
                "new_memory": "m" * (MAX_MEMORY_LENGTH + 1),
                "opinion_alter": {"alter_data": []},
            },
            context={"allowed_ids": {2}},
        )

    with pytest.raises(ValidationError, match="new_memory"):
        CharacterUpdateResponse.model_validate(
            {
                "new_status": "ok",
                "new_memory": "",
                "opinion_alter": {"alter_data": []},
            },
            context={"allowed_ids": {2}},
        )

    with pytest.raises(ValidationError, match="new_opinion"):
        OpinionAlter.model_validate(
            {
                "target_character_name": "Bob",
                "target_character_id": 2,
                "new_opinion": "o" * (MAX_OPINION_LENGTH + 1),
            },
            context={"allowed_ids": {2}},
        )

    with pytest.raises(ValidationError, match="new_opinion"):
        OpinionAlter.model_validate(
            {
                "target_character_name": "Bob",
                "target_character_id": 2,
                "new_opinion": "",
            },
            context={"allowed_ids": {2}},
        )

    # StorySummaryResponse.new_summary boundaries (1 to MAX_STORY_SUMMARY_BLOCK_LENGTH)
    valid_story_summary = StorySummaryResponse.model_validate(
        {"new_summary": "s" * MAX_STORY_SUMMARY_BLOCK_LENGTH}
    )
    assert len(valid_story_summary.new_summary) == MAX_STORY_SUMMARY_BLOCK_LENGTH
    assert str(MAX_STORY_SUMMARY_BLOCK_LENGTH) in (
        StorySummaryResponse.model_json_schema()["properties"]["new_summary"]["description"]
    )

    for invalid_value in ("", "   ", "s" * (MAX_STORY_SUMMARY_BLOCK_LENGTH + 1)):
        with pytest.raises(ValidationError, match="new_summary"):
            StorySummaryResponse.model_validate({"new_summary": invalid_value})

    # CharacterMemorySummaryResponse.new_summary boundaries (1 to MAX_MEMORY_SUMMARY_BLOCK_LENGTH)
    valid_memory_summary = CharacterMemorySummaryResponse.model_validate(
        {"new_summary": "m" * MAX_MEMORY_SUMMARY_BLOCK_LENGTH}
    )
    assert len(valid_memory_summary.new_summary) == MAX_MEMORY_SUMMARY_BLOCK_LENGTH
    assert str(MAX_MEMORY_SUMMARY_BLOCK_LENGTH) in (
        CharacterMemorySummaryResponse.model_json_schema()["properties"]["new_summary"]["description"]
    )

    for invalid_value in ("", "   ", "m" * (MAX_MEMORY_SUMMARY_BLOCK_LENGTH + 1)):
        with pytest.raises(ValidationError, match="new_summary"):
            CharacterMemorySummaryResponse.model_validate({"new_summary": invalid_value})


def test_llm_io_schema_enforces_per_language_prompt_pack_limits():
    ko_context = LLMService.create_validation_context([1, 2], prompt_pack=KO_PROMPT_PACK)
    en_context = LLMService.create_validation_context([1, 2], prompt_pack=EN_PROMPT_PACK)

    # Korean exact boundaries pass.
    valid_ko_story = StoryCreationResponse.model_validate(
        {
            "contents": [{"kind": "Narration", "content": "종이 울렸다."}],
            "event_summary": "e" * KO_PROMPT_PACK.max_turn_event_summary_length,
            "new_world_situation": "w" * KO_PROMPT_PACK.max_world_situation_length,
            "involved_character_ids": [1],
        },
        context=ko_context,
    )
    assert len(valid_ko_story.event_summary) == 200
    assert len(valid_ko_story.new_world_situation) == 600

    # Values exceeding KO limits fail under KO context but pass under EN context.
    over_ko_story_payload = {
        "contents": [{"kind": "Narration", "content": "Bell."}],
        "event_summary": "e" * (KO_PROMPT_PACK.max_turn_event_summary_length + 1),
        "new_world_situation": "w" * (KO_PROMPT_PACK.max_world_situation_length + 1),
        "involved_character_ids": [1],
    }
    with pytest.raises(ValidationError, match="200"):
        StoryCreationResponse.model_validate(over_ko_story_payload, context=ko_context)
    assert StoryCreationResponse.model_validate(over_ko_story_payload, context=en_context)

    valid_ko_update = CharacterUpdateResponse.model_validate(
        {
            "new_status": "c" * KO_PROMPT_PACK.max_character_status_length,
            "new_memory": "m" * KO_PROMPT_PACK.max_memory_length,
            "opinion_alter": {
                "alter_data": [
                    {
                        "target_character_name": "Bob",
                        "target_character_id": 2,
                        "new_opinion": "o" * KO_PROMPT_PACK.max_opinion_length,
                    }
                ]
            },
        },
        context=ko_context,
    )
    assert len(valid_ko_update.new_status) == 300
    assert len(valid_ko_update.new_memory) == 250
    assert len(valid_ko_update.opinion_alter.alter_data[0].new_opinion) == 150

    over_ko_update_payload = {
        "new_status": "c" * (KO_PROMPT_PACK.max_character_status_length + 1),
        "new_memory": "m" * (KO_PROMPT_PACK.max_memory_length + 1),
        "opinion_alter": {
            "alter_data": [
                {
                    "target_character_name": "Bob",
                    "target_character_id": 2,
                    "new_opinion": "o" * (KO_PROMPT_PACK.max_opinion_length + 1),
                }
            ]
        },
    }
    with pytest.raises(ValidationError, match="250"):
        CharacterUpdateResponse.model_validate(over_ko_update_payload, context=ko_context)
    assert CharacterUpdateResponse.model_validate(over_ko_update_payload, context=en_context)

    # Summary validation contexts work without allowed_ids and enforce per-language caps.
    ko_summary_context = LLMService.create_validation_context(prompt_pack=KO_PROMPT_PACK)
    en_summary_context = LLMService.create_validation_context(prompt_pack=EN_PROMPT_PACK)
    assert ko_summary_context is not None and "allowed_ids" not in ko_summary_context
    assert en_summary_context is not None and "allowed_ids" not in en_summary_context

    valid_ko_story_summary = StorySummaryResponse.model_validate(
        {"new_summary": "s" * KO_PROMPT_PACK.max_story_summary_length},
        context=ko_summary_context,
    )
    assert len(valid_ko_story_summary.new_summary) == 700

    over_ko_story_summary = {"new_summary": "s" * (KO_PROMPT_PACK.max_story_summary_length + 1)}
    with pytest.raises(ValidationError, match="700"):
        StorySummaryResponse.model_validate(over_ko_story_summary, context=ko_summary_context)
    assert StorySummaryResponse.model_validate(over_ko_story_summary, context=en_summary_context)

    valid_ko_memory_summary = CharacterMemorySummaryResponse.model_validate(
        {"new_summary": "m" * KO_PROMPT_PACK.max_memory_summary_length},
        context=ko_summary_context,
    )
    assert len(valid_ko_memory_summary.new_summary) == 500

    over_ko_memory_summary = {"new_summary": "m" * (KO_PROMPT_PACK.max_memory_summary_length + 1)}
    with pytest.raises(ValidationError, match="500"):
        CharacterMemorySummaryResponse.model_validate(
            over_ko_memory_summary,
            context=ko_summary_context,
        )
    assert CharacterMemorySummaryResponse.model_validate(
        over_ko_memory_summary,
        context=en_summary_context,
    )


def test_local_model_service_attaches_validation_context_to_summary_tasks(engine, monkeypatch):
    template = engine.create_template_narrative_with_background("Quest", "World", "Before")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Scout", "Calm")

    class FakeModel:
        def __init__(self):
            self.calls = 0
            self.story_summary_prompts: list[str] = []
            self.memory_summary_prompts: list[str] = []

        def count_tokens(self, text: str) -> int:
            return len(text.encode("utf-8"))

        async def create(self, **kwargs):
            self.calls += 1
            if kwargs.get("stream"):
                return make_stream(
                    [
                        '{"contents":[{"kind":"Narration","content":"The lantern flickered."}],'
                        '"event_summary":"The lantern flickered.",'
                        '"new_world_situation":"Dim hall.",'
                        f'"involved_character_ids":[{alice.id}]}}'
                    ]
                )
            if self.calls == 2:
                return make_completion(
                    '{"new_memory":"Alice noticed the lantern.",'
                    '"opinion_alter":{"alter_data":[]},'
                    '"new_status":"Alert"}'
                )

            prompt_text = kwargs["messages"][0]["content"]
            if prompt_text.startswith("Summarize story."):
                self.story_summary_prompts.append(prompt_text)
                if len(self.story_summary_prompts) == 1:
                    # Exceeds KO limit (700) while within global bound (1200).
                    text = "이" * (KO_PROMPT_PACK.max_story_summary_length + 1)
                else:
                    text = "이" * KO_PROMPT_PACK.max_story_summary_length
                return make_completion(f'{{"new_summary":"{text}"}}')

            if prompt_text.startswith("Summarize memory."):
                self.memory_summary_prompts.append(prompt_text)
                if len(self.memory_summary_prompts) == 1:
                    # Exceeds KO limit (500) while within global bound (900).
                    text = "기" * (KO_PROMPT_PACK.max_memory_summary_length + 1)
                else:
                    text = "기" * KO_PROMPT_PACK.max_memory_summary_length
                return make_completion(f'{{"new_summary":"{text}"}}')

            raise AssertionError(f"Unexpected LLM call {self.calls}: {prompt_text}")

    fake_model = FakeModel()
    patch_llama_server(monkeypatch)
    service = local_model_service.LocalModelService(
        database=engine.database,
        model_path="unused.gguf",
        n_gpu_layers=0,
        n_ctx=128,
        language="ko",
    )
    attach_fake_llm(service, create=fake_model.create, count_tokens=fake_model.count_tokens)

    captured_story_target_turn_indices: list[int] = []
    captured_memory_target_turn_indices: list[int] = []

    monkeypatch.setattr(
        service.llm_service,
        "find_target_story_cutoff_index",
        lambda *args, **kwargs: 3,
    )
    monkeypatch.setattr(
        service.llm_service,
        "create_story_summary_prompt",
        lambda narrative_id, target_turn_index, *args, **kwargs: (
            captured_story_target_turn_indices.append(target_turn_index)
            or "Summarize story."
        ),
    )
    monkeypatch.setattr(
        service.llm_service,
        "find_target_character_memory_cutoff_index",
        lambda *args, **kwargs: 2,
    )
    monkeypatch.setattr(
        service.llm_service,
        "create_character_memory_summary_prompt",
        lambda character_id, target_turn_index, *args, **kwargs: (
            captured_memory_target_turn_indices.append(target_turn_index)
            or "Summarize memory."
        ),
    )

    async def run():
        stream_queue = asyncio.Queue()
        task = StoryCreationTask(
            priority=USER_INPUT_PRIORITY,
            session_narrative_id=story.id,
            user_input="Check the hall.",
            prompt="Continue the story.",
            response_model=StoryCreationResponse,
            error_history="",
            stream_queue=stream_queue,
            validation_context=service.llm_service.build_validation_context([alice.id]),
        )
        try:
            await service.process_task(task)
            queued = []
            while not service.task_queue.empty():
                queued.append(service.task_queue.get_nowait())
            return queued
        finally:
            await service.stop()

    queued_tasks = asyncio.run(run())
    summary_tasks = [t for t in queued_tasks if isinstance(t, SummaryTask)]

    assert len(summary_tasks) == 1
    batch_task = summary_tasks[0]
    assert isinstance(batch_task.story_task, StorySummaryTask)
    assert len(batch_task.memory_tasks) == 1
    assert isinstance(batch_task.memory_tasks[0], CharacterMemorySummaryTask)
    # target_turn_index is inclusive (cutoff_index - 1), while new_cutoff_index is exclusive.
    assert captured_story_target_turn_indices == [2]
    assert captured_memory_target_turn_indices == [1]
    assert batch_task.story_task.new_cutoff_index == 3
    assert batch_task.memory_tasks[0].new_cutoff_index == 2

    expected_context = service.llm_service.build_validation_context()
    assert batch_task.story_task.validation_context == expected_context
    assert batch_task.memory_tasks[0].validation_context == expected_context
    assert batch_task.story_task.validation_context["max_story_summary_length"] == (
        KO_PROMPT_PACK.max_story_summary_length
    )
    assert batch_task.memory_tasks[0].validation_context["max_memory_summary_length"] == (
        KO_PROMPT_PACK.max_memory_summary_length
    )

    # Processing the queued SummaryTask enforces the KO limits via retry and persists both results.
    async def run_summaries():
        try:
            await service.process_task(batch_task)
        finally:
            await service.stop()

    asyncio.run(run_summaries())

    assert len(fake_model.story_summary_prompts) == 2
    assert len(fake_model.memory_summary_prompts) == 2
    assert (
        f"at most {KO_PROMPT_PACK.max_story_summary_length} characters"
        in fake_model.story_summary_prompts[1]
    )
    assert (
        f"at most {KO_PROMPT_PACK.max_memory_summary_length} characters"
        in fake_model.memory_summary_prompts[1]
    )

    updated_story = engine.get_session_narrative(story.id)
    assert updated_story.story_cutoff_index == 3
    assert len(updated_story.pre_cutoff_story_summary) == KO_PROMPT_PACK.max_story_summary_length

    updated_alice = engine.get_session_character(alice.id)
    assert updated_alice.memory_cutoff_index == 2
    assert len(updated_alice.pre_cutoff_memory_summary) == KO_PROMPT_PACK.max_memory_summary_length


def test_summary_cutoff_preserves_existing_index_when_untriggered_and_runs_without_characters(
    engine,
    monkeypatch,
):
    template = engine.create_template_narrative_with_background("Quest", "World", "Before")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Scout", "Calm")
    engine.update_session_narrative_story_compaction(
        story.id,
        story_cutoff_index=4,
        pre_cutoff_story_summary="Existing story summary.",
    )
    engine.update_session_character_memory_compaction(
        alice.id,
        memory_cutoff_index=3,
        pre_cutoff_memory_summary="Existing memory summary.",
    )

    llm_service = LLMService(engine.database)
    # Large n_ctx ensures compaction is not triggered; existing cutoffs must be preserved (not 0).
    assert (
        llm_service.find_target_story_cutoff_index(
            story.id,
            n_ctx=100_000,
            token_counter=len,
        )
        == 4
    )
    assert (
        llm_service.find_target_character_memory_cutoff_index(
            alice.id,
            n_ctx=100_000,
            token_counter=len,
        )
        == 3
    )

    # StoryCreationTask with empty involved_character_ids still checks and schedules story summary.
    class FakeNoCharModel:
        def count_tokens(self, text: str) -> int:
            return len(text.encode("utf-8"))

        async def create(self, **kwargs):
            payload = (
                '{"contents":[{"kind":"Narration","content":"Wind howls outside."}],'
                '"event_summary":"Wind howled outside.",'
                '"new_world_situation":"Stormy night.",'
                '"involved_character_ids":[]}'
            )
            return make_stream([payload])

    fake_no_char = FakeNoCharModel()
    patch_llama_server(monkeypatch)
    service = local_model_service.LocalModelService(
        database=engine.database,
        model_path="unused.gguf",
        n_gpu_layers=0,
        n_ctx=100_000,
        language="ko",
    )
    attach_fake_llm(service, create=fake_no_char.create, count_tokens=fake_no_char.count_tokens)
    captured_target_turn_indices: list[int] = []
    monkeypatch.setattr(
        service.llm_service,
        "find_target_story_cutoff_index",
        lambda *args, **kwargs: 5,
    )
    monkeypatch.setattr(
        service.llm_service,
        "create_story_summary_prompt",
        lambda narrative_id, target_turn_index, *args, **kwargs: (
            captured_target_turn_indices.append(target_turn_index)
            or "Summarize story."
        ),
    )

    async def run():
        stream_queue = asyncio.Queue()
        task = StoryCreationTask(
            priority=USER_INPUT_PRIORITY,
            session_narrative_id=story.id,
            user_input="Listen to the storm.",
            prompt="Continue.",
            response_model=StoryCreationResponse,
            error_history="",
            stream_queue=stream_queue,
            validation_context=service.llm_service.build_validation_context([alice.id]),
        )
        try:
            await service.process_task(task)
            queued = []
            while not service.task_queue.empty():
                queued.append(service.task_queue.get_nowait())
            return queued
        finally:
            await service.stop()

    queued_tasks = asyncio.run(run())
    summary_tasks = [t for t in queued_tasks if isinstance(t, SummaryTask)]
    assert len(summary_tasks) == 1
    assert isinstance(summary_tasks[0].story_task, StorySummaryTask)
    assert summary_tasks[0].memory_tasks == []
    assert captured_target_turn_indices == [4]
    assert summary_tasks[0].story_task.new_cutoff_index == 5
    assert summary_tasks[0].story_task.validation_context == service.llm_service.build_validation_context()


def test_sqlite_check_constraints_enforce_text_lengths(engine):
    template = engine.create_template_narrative_with_background("World", "Desc", "Start")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Scout", "Calm")
    bob = engine.create_session_character(story.id, "Bob", "Guard", "Calm")
    turn = engine.create_session_turn(story.id, "Move", [])

    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                TemplateNarrative(
                    name="BadTemplate",
                    initial_situation="x" * (MAX_WORLD_SITUATION_LENGTH + 1),
                )
            )

    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                TemplateCharacter(
                    name="BadChar",
                    initial_status="x" * (MAX_CHARACTER_STATUS_LENGTH + 1),
                    template_narrative_id=template.id,
                )
            )

    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                SessionNarrative(
                    title="BadSession",
                    situation="x" * (MAX_WORLD_SITUATION_LENGTH + 1),
                )
            )

    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                SessionNarrative(
                    title="BadStoryCutoff",
                    situation="Ok",
                    story_cutoff_index=-1,
                )
            )

    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                SessionNarrative(
                    title="BadStorySummary",
                    situation="Ok",
                    pre_cutoff_story_summary="x" * (MAX_STORY_SUMMARY_BLOCK_LENGTH + 1),
                )
            )

    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                SessionCharacter(
                    name="BadSessionChar",
                    status="x" * (MAX_CHARACTER_STATUS_LENGTH + 1),
                    session_narrative_id=story.id,
                )
            )

    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                SessionCharacter(
                    name="BadMemoryCutoff",
                    status="Ok",
                    memory_cutoff_index=-1,
                    session_narrative_id=story.id,
                )
            )

    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                SessionCharacter(
                    name="BadMemorySummary",
                    status="Ok",
                    pre_cutoff_memory_summary="x" * (MAX_MEMORY_SUMMARY_BLOCK_LENGTH + 1),
                    session_narrative_id=story.id,
                )
            )

    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                SessionTurn(
                    turn_index=99,
                    user_input="Bad turn",
                    event_summary="x" * (MAX_TURN_EVENT_SUMMARY_LENGTH + 1),
                    session_narrative_id=story.id,
                    background_id=story.background_id,
                )
            )

    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                SessionCharacterMemory(
                    memory="x" * (MAX_MEMORY_LENGTH + 1),
                    session_character_id=alice.id,
                    session_turn_id=turn.id,
                )
            )

    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                SessionCharacterOpinion(
                    opinion="x" * (MAX_OPINION_LENGTH + 1),
                    session_narrative_id=story.id,
                    from_character_id=alice.id,
                    to_character_id=bob.id,
                )
            )

    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                SessionNarrative(
                    title="BadBackdropLen",
                    situation="Ok",
                    current_backdrop="b" * (MAX_BACKDROP_LENGTH + 1),
                )
            )

    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                SessionCharacter(
                    name="BadEmotionLen",
                    status="Ok",
                    current_emotion="e" * (MAX_EMOTION_LENGTH + 1),
                    session_narrative_id=story.id,
                )
            )

    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                SessionTurn(
                    turn_index=100,
                    user_input="Bad backdrop",
                    backdrop="b" * (MAX_BACKDROP_LENGTH + 1),
                    session_narrative_id=story.id,
                    background_id=story.background_id,
                )
            )

    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                SessionDialogue(
                    content="Bad emotion len",
                    position=10,
                    kind=DialogueType.Dialogue,
                    speaker_id=alice.id,
                    speaker_background_id=alice.background_id,
                    emotion="e" * (MAX_EMOTION_LENGTH + 1),
                    session_turn_id=turn.id,
                )
            )

    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                SessionDialogue(
                    content="Narration with emotion",
                    position=11,
                    kind=DialogueType.Narration,
                    speaker_id=None,
                    emotion="happy",
                    session_turn_id=turn.id,
                )
            )


def test_alembic_migration_preserves_existing_data_and_supports_downgrade(tmp_path):
    db_path = tmp_path / "migration_test.db"
    database = Database(str(db_path))
    src_pkg_dir = Path(__file__).resolve().parents[1] / "src" / "narrative_engine"

    alembic_cfg = Config(str(src_pkg_dir / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(src_pkg_dir / "migrations"))

    try:
        # 1. Initialize database at the previous revision (0e5e7b6e9383).
        with database.engine.connect().execution_options(
            isolation_level="AUTOCOMMIT"
        ) as connection:
            alembic_cfg.attributes["connection"] = connection
            command.upgrade(alembic_cfg, "0e5e7b6e9383")

        # 2. Populate every table with related rows using 0e5e7b6e9383 column layout.
        with database.session() as session:
            template_id = session.execute(
                text(
                    "INSERT INTO template_narrative "
                    "(name, world_description, initial_situation) "
                    "VALUES (:name, :world_description, :initial_situation)"
                ),
                {
                    "name": "Harbor",
                    "world_description": "Old port",
                    "initial_situation": "Foggy night",
                },
            ).lastrowid

            session.execute(
                text(
                    "INSERT INTO template_character "
                    "(name, background_description, initial_status, template_narrative_id) "
                    "VALUES (:name, :background_description, :initial_status, :template_narrative_id)"
                ),
                {
                    "name": "Mira",
                    "background_description": "Cartographer",
                    "initial_status": "Alert",
                    "template_narrative_id": template_id,
                },
            )
            story_id = session.execute(
                text(
                    "INSERT INTO session_narrative "
                    "(title, world_description, situation, template_narrative_id) "
                    "VALUES (:title, :world_description, :situation, :template_narrative_id)"
                ),
                {
                    "title": "Harbor Run",
                    "world_description": "Old port",
                    "situation": "Foggy night",
                    "template_narrative_id": template_id,
                },
            ).lastrowid

            alice_id = session.execute(
                text(
                    "INSERT INTO session_character "
                    "(name, background_description, status, session_narrative_id) "
                    "VALUES (:name, :background_description, :status, :session_narrative_id)"
                ),
                {
                    "name": "Alice",
                    "background_description": "Scout",
                    "status": "Calm",
                    "session_narrative_id": story_id,
                },
            ).lastrowid
            bob_id = session.execute(
                text(
                    "INSERT INTO session_character "
                    "(name, background_description, status, session_narrative_id) "
                    "VALUES (:name, :background_description, :status, :session_narrative_id)"
                ),
                {
                    "name": "Bob",
                    "background_description": "Guard",
                    "status": "Watchful",
                    "session_narrative_id": story_id,
                },
            ).lastrowid

            session.add(
                SessionCharacterOpinion(
                    opinion="Trustworthy",
                    session_narrative_id=story_id,
                    from_character_id=alice_id,
                    to_character_id=bob_id,
                )
            )
            turn_id = session.execute(
                text(
                    "INSERT INTO session_turn "
                    "(turn_index, user_input, session_narrative_id) "
                    "VALUES (:turn_index, :user_input, :session_narrative_id)"
                ),
                {
                    "turn_index": 0,
                    "user_input": "Begin",
                    "session_narrative_id": story_id,
                },
            ).lastrowid

            session.execute(
                text(
                    "INSERT INTO session_dialogue "
                    "(content, position, kind, speaker_id, session_turn_id) "
                    "VALUES (:content, :position, :kind, :speaker_id, :session_turn_id)"
                ),
                {
                    "content": "Hello",
                    "position": 0,
                    "kind": DialogueType.Dialogue.value,
                    "speaker_id": alice_id,
                    "session_turn_id": turn_id,
                },
            )
            session.add(
                SessionCharacterMemory(
                    memory="Met Bob at the pier.",
                    session_character_id=alice_id,
                    session_turn_id=turn_id,
                )
            )

        # 3. Upgrade to head through Database.migrate().
        database.migrate()

        # 4. Confirm PRAGMA foreign_keys is still ON and all rows survived intact.
        with database.session() as session:
            fk_enabled = session.execute(text("PRAGMA foreign_keys")).scalar_one()
            assert fk_enabled == 1
            assert session.query(TemplateNarrative).count() == 1
            assert session.query(TemplateCharacter).count() == 1
            assert session.query(SessionNarrative).count() == 1
            assert session.query(SessionCharacter).count() == 2
            assert session.query(SessionCharacterOpinion).count() == 1
            assert session.query(SessionTurn).count() == 1
            assert session.query(SessionDialogue).count() == 1
            assert session.query(SessionCharacterMemory).count() == 1

            # Confirm 300-char opinion is now accepted.
            opinion = session.query(SessionCharacterOpinion).one()
            opinion.opinion = "a" * MAX_OPINION_LENGTH

            # Confirm backdrop, emotion marker, and dynamic background columns were added properly.
            migrated_template = session.query(TemplateNarrative).one()
            assert migrated_template.initial_background_id is not None
            assert migrated_template.initial_background is not None
            assert migrated_template.initial_background.name == "default"
            assert migrated_template.initial_background.background == "Old port"
            assert migrated_template.initial_background.available_backdrops == []
            migrated_template_char = session.query(TemplateCharacter).one()
            assert migrated_template_char.initial_background_id is not None
            assert migrated_template_char.initial_background is not None
            assert migrated_template_char.initial_background.name == "default"
            assert migrated_template_char.initial_background.background == "Cartographer"
            assert migrated_template_char.initial_background.available_emotions == []

            # Confirm user_note, dynamic background, and story compaction columns were added properly.
            migrated_story = session.query(SessionNarrative).one()
            assert migrated_story.background_id is not None
            assert migrated_story.background is not None
            assert migrated_story.background.name == "default"
            assert migrated_story.background.background == "Old port"
            assert migrated_story.background.available_backdrops == []
            assert migrated_story.user_note is None
            assert migrated_story.current_backdrop is None
            migrated_story.background.available_backdrops = ["harbor_night"]
            migrated_story.current_backdrop = "harbor_night"
            migrated_story.user_note = "Keep the tone tense and atmospheric."
            assert migrated_story.story_cutoff_index == 0
            assert migrated_story.pre_cutoff_story_summary is None
            migrated_story.story_cutoff_index = 1
            migrated_story.pre_cutoff_story_summary = "s" * MAX_STORY_SUMMARY_BLOCK_LENGTH

            # Confirm memory compaction columns were added with proper defaults.
            migrated_characters = session.query(SessionCharacter).order_by(SessionCharacter.id).all()
            assert [c.background.background for c in migrated_characters] == ["Scout", "Guard"]
            for migrated_character in migrated_characters:
                assert migrated_character.memory_cutoff_index == 0
                assert migrated_character.pre_cutoff_memory_summary is None
                assert migrated_character.background.name == "default"
                assert migrated_character.background.available_emotions == []
                assert migrated_character.current_emotion is None
            migrated_characters[0].background.available_emotions = ["calm", "alert"]
            migrated_characters[0].current_emotion = "alert"
            migrated_characters[0].memory_cutoff_index = 1
            migrated_characters[0].pre_cutoff_memory_summary = (
                "m" * MAX_MEMORY_SUMMARY_BLOCK_LENGTH
            )

            # Confirm event_summary, backdrop, and background_id columns were added properly.
            migrated_turn = session.query(SessionTurn).one()
            assert migrated_turn.background_id == migrated_story.background_id
            assert migrated_turn.event_summary == ""
            assert migrated_turn.backdrop is None
            migrated_turn.backdrop = "harbor_night"
            migrated_turn.event_summary = "e" * MAX_TURN_EVENT_SUMMARY_LENGTH

            migrated_dialogue = session.query(SessionDialogue).one()
            assert migrated_dialogue.speaker_background_id == migrated_characters[0].background_id
            assert migrated_dialogue.emotion is None
            migrated_dialogue.emotion = "calm"

            # Confirm 500-char memory is now accepted.
            migrated_memory = session.query(SessionCharacterMemory).one()
            migrated_memory.memory = "m" * MAX_MEMORY_LENGTH
            session.flush()
            # Shorten memory back within legacy 300-char limit before testing downgrade.
            migrated_memory.memory = "Met Bob at the pier."

        # 5. Confirm downgrade back to previous revision succeeds cleanly.
        with database.engine.connect().execution_options(
            isolation_level="AUTOCOMMIT"
        ) as connection:
            connection.exec_driver_sql("PRAGMA foreign_keys=OFF")
            try:
                alembic_cfg.attributes["connection"] = connection
                command.downgrade(alembic_cfg, "0e5e7b6e9383")
            finally:
                connection.exec_driver_sql("PRAGMA foreign_keys=ON")
    finally:
        database.close()
