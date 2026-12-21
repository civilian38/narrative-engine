import pytest
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError

from narrative_engine.config import (
    MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH,
)
from narrative_engine.domain.models import (
    DialogueType,
    SessionCharacter,
    SessionCharacterMemory,
    SessionCharacterOpinion,
    SessionDialogue,
    SessionNarrative,
    SessionNarrativeBackground,
    SessionNarrativeBackgroundTransition,
    SessionTurn,
    TemplateCharacter,
    TemplateNarrativeBackground,
    TemplateNarrativeBackgroundTransition,
)
from narrative_engine.exceptions import InvalidOperationError, ResourceNotFoundError


def story_data(engine):
    template = engine.create_template_narrative_with_background("Quest", "World", "Start")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "A", "Well")
    bob = engine.create_session_character(story.id, "Bob", "B", "Well")
    other = engine.create_session_narrative(template.id, title="Other")
    outsider = engine.create_session_character(other.id, "Eve", "E", "Well")
    turn = engine.create_session_turn(story.id, "Go", [])
    return template, story, alice, bob, outsider, turn


def test_sqlite_foreign_keys_are_enabled(engine):
    with engine.database.engine.connect() as connection:
        assert connection.execute(text("PRAGMA foreign_keys")).scalar_one() == 1


@pytest.mark.parametrize("invalid", [
    lambda data: SessionTurn(session_narrative_id=data[1].id, background_id=data[1].background_id, turn_index=-1, user_input="x"),
    lambda data: SessionTurn(session_narrative_id=data[1].id, background_id=data[1].background_id, turn_index=0, user_input="duplicate"),
])
def test_turn_index_constraints(engine, invalid):
    data = story_data(engine)
    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(invalid(data))
            session.flush()


def test_dialogue_position_and_speaker_constraints(engine):
    data = story_data(engine)
    _, _, alice, _, _, turn = data
    invalid_rows = [
        SessionDialogue(session_turn_id=turn.id, position=-1, kind=DialogueType.Narration, speaker_id=None, content="x"),
        SessionDialogue(session_turn_id=turn.id, position=0, kind=DialogueType.Dialogue, speaker_id=None, content="x"),
        SessionDialogue(session_turn_id=turn.id, position=0, kind=DialogueType.Narration, speaker_id=alice.id, content="x"),
    ]
    for row in invalid_rows:
        with pytest.raises(IntegrityError):
            with engine.database.session() as session:
                session.add(row)
                session.flush()


def test_opinion_pair_constraints(engine):
    _, story, alice, bob, outsider, _ = story_data(engine)
    invalid_rows = [
        SessionCharacterOpinion(session_narrative_id=story.id, from_character_id=alice.id, to_character_id=alice.id, opinion="self"),
        SessionCharacterOpinion(session_narrative_id=story.id, from_character_id=alice.id, to_character_id=bob.id, opinion="duplicate"),
        SessionCharacterOpinion(session_narrative_id=story.id, from_character_id=alice.id, to_character_id=outsider.id, opinion="cross-session"),
    ]
    engine.create_session_character_opinion(story.id, alice.id, bob.id, "existing")
    for row in invalid_rows:
        with pytest.raises(IntegrityError):
            with engine.database.session() as session:
                session.add(row)
                session.flush()


def test_parent_deletes_apply_declared_cascade_and_set_null(engine):
    template, story, alice, bob, _, turn = story_data(engine)
    engine.create_session_character_opinion(story.id, alice.id, bob.id, "Trust")
    dialogue = engine.create_session_dialogue(turn.id, "Hi", 0, DialogueType.Dialogue, alice.id)

    engine.delete_template_narrative(template.id)
    assert engine.get_session_narrative(story.id).template_narrative_id is None
    with engine.database.session() as session:
        assert session.scalar(select(func.count()).select_from(TemplateCharacter)) == 0

    # Removing the complete narrative is permitted even when dialogue references a character.
    engine.delete_session_narrative(story.id)
    with engine.database.session() as session:
        assert session.get(SessionNarrative, story.id) is None
        assert session.get(SessionCharacter, alice.id) is None
        assert session.get(SessionTurn, turn.id) is None
        assert session.get(SessionDialogue, dialogue.id) is None
        assert session.scalar(select(func.count()).select_from(SessionCharacterOpinion)) == 0


def test_dialogue_restricts_character_delete_until_dialogue_is_removed(engine):
    _, story, alice, _, _, turn = story_data(engine)
    dialogue = engine.create_session_dialogue(turn.id, "Hi", 0, DialogueType.Dialogue, alice.id)
    with pytest.raises(
        InvalidOperationError,
        match="cannot be deleted because a dialogue references it",
    ):
        engine.delete_session_character(alice.id)
    assert engine.get_session_character(alice.id).id == alice.id
    engine.delete_session_dialogue(dialogue.id)
    engine.delete_session_character(alice.id)
    with pytest.raises(ResourceNotFoundError):
        engine.get_session_character(alice.id)


def test_character_without_dialogue_can_be_deleted(engine):
    _, story, alice, _, _, _ = story_data(engine)
    engine.delete_session_character(alice.id)
    with pytest.raises(ResourceNotFoundError):
        engine.get_session_character(alice.id)


def test_session_character_memories_are_ordered_by_turn_index(engine):
    # Given
    with engine.database.session() as session:
        story = SessionNarrative(
            title="Quest",
            situation="Start",
        )
        session.add(story)
        session.flush()

        background = SessionNarrativeBackground(
            session_narrative_id=story.id,
            background="World",
        )
        session.add(background)
        session.flush()
        story.background_id = background.id
        session.flush()

        character = SessionCharacter(
            session_narrative_id=story.id,
            name="Mira",
            background_description="Scout",
            status="Healthy",
        )
        session.add(character)
        session.flush()

        turns = [
            SessionTurn(
                session_narrative_id=story.id,
                background_id=background.id,
                turn_index=i,
                user_input=f"Turn {i}",
            )
            for i in range(3)
        ]
        session.add_all(turns)
        session.flush()

        # Memory를 turn_index 역순으로 저장
        memories = [
            SessionCharacterMemory(
                session_character_id=character.id,
                session_turn_id=turn.id,
                memory=f"Memory {turn.turn_index}",
            )
            for turn in reversed(turns)
        ]
        session.add_all(memories)
        session.flush()

        character_id = character.id

    # When
    with engine.database.session() as session:
        character = session.get(SessionCharacter, character_id)
        actual_turn_indices = [
            memory.session_turn.turn_index
            for memory in character.session_character_memories
        ]

    # Then
    assert actual_turn_indices == [0, 1, 2]


def test_dynamic_background_and_transition_db_constraints(engine):
    t1 = engine.create_template_narrative_with_background("T1", "World 1", "Start")
    t1_bg2 = engine.create_template_narrative_background(t1.id, "World 1B")
    t2 = engine.create_template_narrative_with_background("T2", "World 2", "Start")
    s1 = engine.create_session_narrative(t1.id)
    s2 = engine.create_session_narrative(t2.id)

    s1_bgs = engine.list_session_narrative_backgrounds(session_narrative_id=s1.id)
    s1_bg1 = s1.background_id
    s1_bg2 = next(bg.id for bg in s1_bgs if bg.id != s1_bg1)

    # Duplicate (from_background_id, to_background_id) on template transition violates unique constraint.
    engine.create_template_narrative_background_transition(
        t1.id, t1.initial_background_id, t1_bg2.id, "First"
    )
    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                TemplateNarrativeBackgroundTransition(
                    template_narrative_id=t1.id,
                    from_background_id=t1.initial_background_id,
                    to_background_id=t1_bg2.id,
                    condition="Duplicate",
                )
            )
            session.flush()

    # SessionNarrativeBackgroundTransition DB constraints: self-loop, cross-session, condition length, duplicate pair.
    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                SessionNarrativeBackgroundTransition(
                    session_narrative_id=s1.id,
                    from_background_id=s1_bg1,
                    to_background_id=s1_bg1,
                    condition="Self",
                )
            )
            session.flush()

    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                SessionNarrativeBackgroundTransition(
                    session_narrative_id=s1.id,
                    from_background_id=s1_bg1,
                    to_background_id=s2.background_id,
                    condition="Cross session",
                )
            )
            session.flush()

    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                SessionNarrativeBackgroundTransition(
                    session_narrative_id=s1.id,
                    from_background_id=s1_bg1,
                    to_background_id=s1_bg2,
                    condition="c" * (MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH + 1),
                )
            )
            session.flush()

    with engine.database.session() as session:
        session.add(
            SessionNarrativeBackgroundTransition(
                session_narrative_id=s1.id,
                from_background_id=s1_bg1,
                to_background_id=s1_bg2,
                condition="Valid session transition",
            )
        )
    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                SessionNarrativeBackgroundTransition(
                    session_narrative_id=s1.id,
                    from_background_id=s1_bg1,
                    to_background_id=s1_bg2,
                    condition="Duplicate session transition",
                )
            )
            session.flush()

    # Direct DB deletion of an actively referenced TemplateNarrativeBackground or SessionNarrativeBackground fails at commit.
    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            bg_row = session.get(TemplateNarrativeBackground, t1.initial_background_id)
            assert bg_row is not None
            session.delete(bg_row)

    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            sbg_row = session.get(SessionNarrativeBackground, s1.background_id)
            assert sbg_row is not None
            session.delete(sbg_row)
