import pytest

from narrative_engine.domain.models import DialogueType
from narrative_engine.domain.schemas.llm_io import (
    CharacterUpdateResponse,
    StoryCreationResponse,
)
from narrative_engine.exceptions import InvalidOperationError
from narrative_engine.services.llm_service import LLMService


def test_create_story_prompt_includes_state_history_and_allowed_ids(engine):
    template = engine.create_template_narrative("Quest", "A mountain town", "A storm is coming")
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
    template = engine.create_template_narrative("Quest", "World", "Before")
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
    template = engine.create_template_narrative("Quest", "World", "Before")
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
