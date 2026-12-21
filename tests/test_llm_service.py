import pytest
from sqlalchemy import event

from narrative_engine.domain.models import DialogueType
from narrative_engine.domain.schemas.llm_io import (
    CharacterUpdateResponse,
    StoryCreationResponse,
)
from narrative_engine.exceptions import InvalidOperationError
from narrative_engine.services.llm_service import LLMService


def test_create_story_prompt_includes_state_history_and_allowed_ids(engine):
    template = engine.create_template_narrative_with_background("Quest", "A mountain town", "A storm is coming")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "A scout", "Worried")
    bob = engine.create_session_character(story.id, "Bob", "A keeper", "Calm")
    engine.create_session_character_opinion(story.id, alice.id, bob.id, "Trust")
    engine.create_session_character_opinion(story.id, bob.id, alice.id, "Respect")
    turn = engine.create_session_turn(story.id, "Find shelter", [])
    engine.create_session_dialogue(turn.id, "The inn is open.", 0, DialogueType.Narration)
    engine.create_session_character_memory(alice.id, turn.id, "Alice noticed warm lantern light from the inn.")
    engine.create_session_character_memory(bob.id, turn.id, "Bob checked that the storm shutters were latched.")

    allowed_ids, prompt = LLMService(engine.database).create_story_prompt(
        story.id,
        "Let's go inside.",
        return_allowed_ids=True,
    )

    assert allowed_ids == [alice.id, bob.id]
    assert "A mountain town" in prompt
    assert "Alice" in prompt and "Bob" in prompt
    # Story creation omits raw character memories and relies on character status/opinions.
    assert "Alice noticed warm lantern light from the inn." not in prompt
    assert "Bob checked that the storm shutters were latched." not in prompt
    assert "The inn is open." in prompt
    assert "Find shelter" not in prompt
    assert "Let's go inside." in prompt
    assert f"Alice(id:{alice.id})" in prompt


def test_push_story_and_character_updates_persists_complete_turn(engine):
    template = engine.create_template_narrative_with_background("Quest", "World", "Before")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Scout", "Calm")
    bob = engine.create_session_character(story.id, "Bob", "Guard", "Calm")
    story_result = StoryCreationResponse.model_validate(
        {
            "contents": [
                {"kind": "Narration", "content": "The gate opens."},
                {
                    "kind": "Dialogue",
                    "speaker_name": "Alice",
                    "speaker_id": alice.id,
                    "content": "We can enter.",
                },
            ],
            "event_summary": "The gate opened and Alice stated they could enter.",
            "new_world_situation": "The gate is open.",
            "involved_character_ids": [alice.id],
        },
        context={"allowed_ids": {alice.id, bob.id}},
    )
    character_result = CharacterUpdateResponse.model_validate(
        {
            "new_status": "Alert",
            "new_memory": "Alice watched the gate open.",
            "opinion_alter": {
                "alter_data": [{
                    "target_character_name": "Bob",
                    "target_character_id": bob.id,
                    "new_opinion": "Trustworthy",
                }]
            },
        },
        context={"allowed_ids": {bob.id}},
    )

    turn = LLMService(engine.database).push_story_and_character_updates(
        story.id,
        "Open the gate.",
        story_result,
        [(alice.id, character_result)],
    )

    assert turn.turn_index == 0
    assert turn.event_summary == "The gate opened and Alice stated they could enter."
    assert [dialogue.content for dialogue in turn.session_dialogues] == [
        "The gate opens.",
        "We can enter.",
    ]
    assert engine.get_session_narrative(story.id).situation == "The gate is open."
    assert engine.get_session_character(alice.id).status == "Alert"
    assert engine.list_session_character_opinions(story.id, alice.id)[0].opinion == "Trustworthy"
    assert engine.list_session_character_memories_for_character(alice.id)[0].memory == (
        "Alice watched the gate open."
    )


def test_push_story_and_character_updates_rolls_back_on_invalid_opinion_target(engine):
    template = engine.create_template_narrative_with_background("Quest", "World", "Before")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Scout", "Calm")
    other_story = engine.create_session_narrative(template.id, title="Other")
    outsider = engine.create_session_character(other_story.id, "Eve", "Traveler", "Calm")
    story_result = StoryCreationResponse.model_validate(
        {
            "contents": [{"kind": "Narration", "content": "A door opens."}],
            "event_summary": "A door opened.",
            "new_world_situation": "The door is open.",
            "involved_character_ids": [alice.id],
        },
        context={"allowed_ids": {alice.id}},
    )
    character_result = CharacterUpdateResponse.model_validate(
        {
            "new_status": "Changed",
            "new_memory": "A new memory",
            "opinion_alter": {
                "alter_data": [{
                    "target_character_name": "Eve",
                    "target_character_id": outsider.id,
                    "new_opinion": "Unknown",
                }]
            },
        },
        context={"allowed_ids": {outsider.id}},
    )

    with pytest.raises(InvalidOperationError, match="does not belong to the current session"):
        LLMService(engine.database).push_story_and_character_updates(
            story.id,
            "Open it.",
            story_result,
            [(alice.id, character_result)],
        )

    assert engine.list_session_turns(session_narrative_id=story.id) == []
    assert engine.get_session_narrative(story.id).situation == "Before"
    assert engine.get_session_character(alice.id).status == "Calm"
    assert engine.list_session_character_memories_for_character(alice.id) == []


def test_llm_service_prompt_loaders_avoid_n_plus_one_queries(engine):
    template = engine.create_template_narrative_with_background("Harbor", "Foggy port", "Storm incoming")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Scout", "Alert")
    bob = engine.create_session_character(story.id, "Bob", "Guard", "Calm")
    engine.create_session_character_opinion(story.id, alice.id, bob.id, "Trust")
    engine.create_session_character_opinion(story.id, bob.id, alice.id, "Respect")

    def seed_turns(count: int, *, empty_summary: bool = False) -> None:
        existing = len(engine.list_session_turns(session_narrative_id=story.id))
        for i in range(existing, existing + count):
            turn = engine.create_session_turn(
                story.id,
                f"Action {i}",
                [],
                event_summary="" if empty_summary else f"Event {i}.",
            )
            engine.create_session_dialogue(turn.id, f"Narration {i}", 0, DialogueType.Narration)
            engine.create_session_dialogue(
                turn.id,
                f"Alice says {i}",
                1,
                DialogueType.Dialogue,
                speaker_id=alice.id,
            )
            engine.create_session_dialogue(
                turn.id,
                f"Bob says {i}",
                2,
                DialogueType.Dialogue,
                speaker_id=bob.id,
            )
            engine.create_session_character_memory(alice.id, turn.id, f"Alice memory {i}")
            engine.create_session_character_memory(bob.id, turn.id, f"Bob memory {i}")

    service = LLMService(engine.database)
    story_result = StoryCreationResponse.model_validate(
        {
            "contents": [{"kind": "Narration", "content": "Next beat."}],
            "event_summary": "Next beat happened.",
            "new_world_situation": "Updated.",
            "involved_character_ids": [alice.id, bob.id],
        },
        context={"allowed_ids": {alice.id, bob.id}},
    )

    def count_queries(fn) -> int:
        queries: list[str] = []

        def _before_execute(conn, cursor, statement, parameters, context, executemany):
            queries.append(statement)

        event.listen(engine.database.engine, "before_cursor_execute", _before_execute)
        try:
            fn()
        finally:
            event.remove(engine.database.engine, "before_cursor_execute", _before_execute)
        return len(queries)

    # Measure query counts with 3 turns.
    seed_turns(3)
    story_q_small = count_queries(lambda: service.create_story_prompt(story.id, "Move"))
    update_q_small = count_queries(
        lambda: service.create_character_update_prompt(alice.id, story_result)
    )
    summary_q_small = count_queries(
        lambda: service.create_character_memory_summary_prompt(alice.id, 2, len)
    )
    story_summary_q_small = count_queries(
        lambda: service.create_story_summary_prompt(story.id, 2, len)
    )
    # Character memory summary uses only 2 queries (character PK + JOIN turn/memory).
    assert summary_q_small == 2
    # Story summary uses constant bounded queries (narrative + turns + dialogues + speakers).
    assert story_summary_q_small <= 4

    # Scale to 18 turns -> query counts must stay strictly constant (zero N+1).
    seed_turns(15)
    story_q_large = count_queries(lambda: service.create_story_prompt(story.id, "Move"))
    update_q_large = count_queries(
        lambda: service.create_character_update_prompt(alice.id, story_result)
    )
    summary_q_large = count_queries(
        lambda: service.create_character_memory_summary_prompt(alice.id, 17, len)
    )
    story_summary_q_large = count_queries(
        lambda: service.create_story_summary_prompt(story.id, 17, len)
    )

    assert story_q_large == story_q_small
    assert update_q_large == update_q_small
    assert summary_q_large == 2
    assert story_summary_q_large == story_summary_q_small

    # Legacy empty event_summary turns also stay O(1) via batched dialogue/speaker fetch.
    seed_turns(4, empty_summary=True)
    summary_q_legacy = count_queries(
        lambda: service.create_character_memory_summary_prompt(alice.id, 21, len)
    )
    assert summary_q_legacy <= 4


def test_story_and_opinion_schema_validate_character_name_against_db_mapping():
    from pydantic import ValidationError

    context = LLMService.create_validation_context(
        [1, 2],
        allowed_character_names={1: "미라", 2: "도윤"},
    )
    assert context == {
        "allowed_ids": {1, 2},
        "allowed_character_names": {1: "미라", 2: "도윤"},
    }

    # Exact match passes.
    valid_story = StoryCreationResponse.model_validate(
        {
            "contents": [
                {
                    "kind": "Dialogue",
                    "speaker_name": "도윤",
                    "speaker_id": 2,
                    "content": "열쇠를 내놔라.",
                }
            ],
            "event_summary": "도윤이 열쇠를 요구했다.",
            "new_world_situation": "대치 중이다.",
            "involved_character_ids": [1, 2],
        },
        context=context,
    )
    assert valid_story.contents[0].speaker_name == "도윤"

    # Extra character ('선원') using a valid character's ID (2 -> '도윤') must fail.
    with pytest.raises(ValidationError) as exc_info:
        StoryCreationResponse.model_validate(
            {
                "contents": [
                    {
                        "kind": "Dialogue",
                        "speaker_name": "선원",
                        "speaker_id": 2,
                        "content": "찾았다. 열쇠를 내놔라.",
                    }
                ],
                "event_summary": "선원이 열쇠를 요구했다.",
                "new_world_situation": "대치 중이다.",
                "involved_character_ids": [1, 2],
            },
            context=context,
        )
    message = str(exc_info.value)
    assert "speaker_name '선원' does not match speaker_id 2 (expected '도윤')" in message
    assert "Use Narration for speakers not in the allowed list." in message

    # Context with only allowed_character_names also derives allowed_ids.
    valid_opinion = CharacterUpdateResponse.model_validate(
        {
            "new_status": "경계 중",
            "new_memory": "도윤의 배신을 목격했다.",
            "opinion_alter": {
                "alter_data": [
                    {
                        "target_character_name": "도윤",
                        "target_character_id": 2,
                        "new_opinion": "배신자다.",
                    }
                ]
            },
        },
        context={"allowed_character_names": {2: "도윤"}},
    )
    assert valid_opinion.opinion_alter.alter_data[0].target_character_name == "도윤"

    # Opinion target name mismatch must also fail.
    with pytest.raises(ValidationError) as opinion_exc:
        CharacterUpdateResponse.model_validate(
            {
                "new_status": "경계 중",
                "new_memory": "선원들을 목격했다.",
                "opinion_alter": {
                    "alter_data": [
                        {
                            "target_character_name": "선원",
                            "target_character_id": 2,
                            "new_opinion": "위협적이다.",
                        }
                    ]
                },
            },
            context={"allowed_character_names": {2: "도윤"}},
        )
    assert (
        "target_character_name '선원' does not match target_character_id 2 (expected '도윤')"
        in str(opinion_exc.value)
    )


def test_create_prompts_with_validation_context_include_db_character_names(engine):
    template = engine.create_template_narrative_with_background("항구", "안개 낀 항구", "초기 상황")
    story = engine.create_session_narrative(template.id)
    mira = engine.create_session_character(story.id, "미라", "지도 제작자", "긴장")
    doyun = engine.create_session_character(story.id, "도윤", "경비대원", "침착")
    engine.create_session_character_opinion(story.id, mira.id, doyun.id, "신뢰")
    engine.create_session_character_opinion(story.id, doyun.id, mira.id, "경계")

    service = LLMService(engine.database, language="ko")
    story_prompt, story_ctx = service.create_story_prompt_and_validation_context(
        story.id,
        "지하 수로로 들어간다.",
    )
    assert f"미라(id:{mira.id})" in story_prompt
    assert story_ctx is not None
    assert story_ctx["allowed_ids"] == {mira.id, doyun.id}
    assert story_ctx["allowed_character_names"] == {mira.id: "미라", doyun.id: "도윤"}

    story_result = StoryCreationResponse.model_validate(
        {
            "contents": [{"kind": "Narration", "content": "수로에 발소리가 울렸다."}],
            "event_summary": "지하 수로에서 발소리가 울렸다.",
            "new_world_situation": "대치 직전.",
            "involved_character_ids": [mira.id, doyun.id],
        },
        context=story_ctx,
    )
    _, update_ctx = service.create_character_update_prompt_and_validation_context(
        mira.id,
        story_result,
    )
    assert update_ctx is not None
    assert update_ctx["allowed_ids"] == {doyun.id}
    assert update_ctx["allowed_character_names"] == {doyun.id: "도윤"}


def test_push_story_and_character_updates_rejects_mismatched_db_character_names(engine):
    template = engine.create_template_narrative_with_background("항구", "세계관", "초기 상황")
    story = engine.create_session_narrative(template.id)
    mira = engine.create_session_character(story.id, "미라", "지도 제작자", "긴장")
    doyun = engine.create_session_character(story.id, "도윤", "경비대원", "침착")
    engine.create_session_character_opinion(story.id, mira.id, doyun.id, "신뢰")

    # Even if constructed without allowed_character_names in Pydantic context,
    # persistence still rejects speaker_name mismatch against DB.
    mismatched_story = StoryCreationResponse.model_validate(
        {
            "contents": [
                {
                    "kind": "Dialogue",
                    "speaker_name": "선원",
                    "speaker_id": doyun.id,
                    "content": "열쇠를 내놔라.",
                }
            ],
            "event_summary": "선원이 열쇠를 요구했다.",
            "new_world_situation": "위기",
            "involved_character_ids": [mira.id],
        },
        context={"allowed_ids": {mira.id, doyun.id}},
    )
    with pytest.raises(InvalidOperationError, match="speaker_name '선원' does not match"):
        LLMService(engine.database).push_story_creation_result(
            story.id,
            "진행",
            mismatched_story,
        )
    assert engine.list_session_turns(session_narrative_id=story.id) == []
    assert engine.get_session_narrative(story.id).situation == "초기 상황"

    # Persistence also rejects target_character_name mismatch and rolls back the whole turn.
    valid_story = StoryCreationResponse.model_validate(
        {
            "contents": [{"kind": "Narration", "content": "선원들이 나타났다."}],
            "event_summary": "선원들이 나타났다.",
            "new_world_situation": "포위됨",
            "involved_character_ids": [mira.id],
        },
        context={"allowed_ids": {mira.id, doyun.id}},
    )
    mismatched_update = CharacterUpdateResponse.model_validate(
        {
            "new_status": "충격",
            "new_memory": "선원들이 나타났다.",
            "opinion_alter": {
                "alter_data": [
                    {
                        "target_character_name": "선원",
                        "target_character_id": doyun.id,
                        "new_opinion": "적대적이다.",
                    }
                ]
            },
        },
        context={"allowed_ids": {doyun.id}},
    )
    with pytest.raises(
        InvalidOperationError,
        match="target_character_name '선원' does not match",
    ):
        LLMService(engine.database).push_story_and_character_updates(
            story.id,
            "진행",
            valid_story,
            [(mira.id, mismatched_update)],
        )
    assert engine.list_session_turns(session_narrative_id=story.id) == []
    assert engine.get_session_narrative(story.id).situation == "초기 상황"
    assert engine.list_session_character_opinions(story.id, mira.id)[0].opinion == "신뢰"
