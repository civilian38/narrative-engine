import logging

from pydantic import ValidationError
import pytest

from narrative_engine import (
    InvalidOperationError,
    TemplateCharacterBackgroundGraphSpec,
    TemplateNarrativeBackgroundGraphSpec,
)
from narrative_engine.domain.models import DialogueType
from narrative_engine.exceptions import ResourceNotFoundError


def test_template_narrative_crud(engine):
    bare = engine.create_template_narrative("Bare Mystery", "Before setup", "Authoring draft")
    assert bare.initial_background_id is None
    assert bare.initial_background is None
    assert bare.narrative_backgrounds == []
    assert engine.get_template_narrative(bare.id).initial_background_id is None

    created = engine.create_template_narrative_with_background("Mystery", "A quiet town", "A body is found", "Noir")
    fetched = engine.get_template_narrative(created.id)
    assert fetched.name == "Mystery"
    assert fetched.initial_background_id is not None
    assert fetched.initial_background is not None
    assert fetched.initial_background.background == "A quiet town"
    assert [bg.id for bg in fetched.narrative_backgrounds] == [fetched.initial_background_id]

    listed = engine.list_template_narratives("Myst")
    assert [item.id for item in listed] == [bare.id, created.id]
    assert listed[0].initial_background_id is None
    assert listed[1].initial_background_id == created.initial_background_id

    updated = engine.update_template_narrative(created.id, name="Cold Case")
    assert updated.name == "Cold Case"
    assert updated.initial_background_id == created.initial_background_id

    engine.delete_template_narrative(bare.id)
    engine.delete_template_narrative(created.id)
    assert engine.list_template_narratives() == []


def test_template_character_crud_and_parent_relationship(engine):
    template = engine.create_template_narrative_with_background("Quest", "World", "Start")
    bare = engine.create_template_character(template.id, "Bare Scout", "Draft")
    assert bare.initial_background_id is None
    assert bare.initial_background is None
    assert bare.character_backgrounds == []
    assert engine.get_template_character(bare.id).initial_background_id is None

    character = engine.create_template_character_with_background(
        template.id, "Mira", "Scout", "Healthy"
    )
    fetched = engine.get_template_character(character.id)
    assert fetched.template_narrative_id == template.id
    assert fetched.initial_background_id is not None
    assert fetched.initial_background is not None
    assert fetched.initial_background.background == "Scout"
    assert [bg.id for bg in fetched.character_backgrounds] == [fetched.initial_background_id]
    assert [c.id for c in engine.get_template_narrative(template.id).template_characters] == [
        bare.id,
        character.id,
    ]
    assert [c.id for c in engine.list_template_characters("Mi")] == [character.id]
    updated = engine.update_template_character(character.id, initial_status="Wounded")
    assert updated.initial_status == "Wounded"
    assert updated.initial_background_id == character.initial_background_id
    engine.delete_template_character(bare.id)
    engine.delete_template_character(character.id)
    assert engine.list_template_characters() == []


def test_session_narrative_snapshot_and_crud(engine):
    template = engine.create_template_narrative_with_background("Quest", "World", "Start")
    engine.create_template_character_with_background(template.id, "Mira", "Scout", "Healthy")
    story = engine.create_session_narrative(
        template.id,
        title="My quest",
        user_note="Keep dialogue concise and noir.",
    )
    assert story.title == "My quest"
    assert story.user_note == "Keep dialogue concise and noir."
    assert story.background_id == story.background.id
    assert story.background.background == "World"
    assert [c.name for c in story.session_characters] == ["Mira"]
    assert story.session_characters[0].background.background == "Scout"
    assert engine.get_session_narrative(story.id).template_narrative_id == template.id
    assert [s.id for s in engine.list_session_narratives("quest")] == [story.id]
    updated_story = engine.update_session_narrative(story.id, situation="At the gate")
    assert updated_story.situation == "At the gate"
    assert updated_story.background_id == story.background_id
    assert updated_story.background.background == "World"
    long_note = "n" * 2500
    assert engine.update_session_narrative(story.id, user_note=long_note).user_note == long_note
    assert engine.update_session_narrative(story.id, user_note=None).user_note is None
    engine.delete_template_narrative(template.id)
    assert engine.get_session_narrative(story.id).template_narrative_id is None
    engine.delete_session_narrative(story.id)
    assert engine.list_session_narratives() == []


def test_session_character_opinion_crud(engine):
    template = engine.create_template_narrative_with_background("Quest", "World", "Start")
    engine.create_template_character_with_background(template.id, "Alice", "A", "Well")
    engine.create_template_character_with_background(template.id, "Bob", "B", "Well")
    story = engine.create_session_narrative(template.id)
    alice, bob = story.session_characters
    assert [(c.name, c.background.background, c.status) for c in (alice, bob)] == [
        ("Alice", "A", "Well"),
        ("Bob", "B", "Well"),
    ]
    assert engine.get_session_character(alice.id).name == "Alice"
    assert [c.id for c in engine.list_session_characters(session_narrative_id=story.id)] == [alice.id, bob.id]
    assert engine.update_session_character(alice.id, status="Tired").status == "Tired"
    opinion = engine.create_session_character_opinion(story.id, alice.id, bob.id, "Trust")
    assert engine.get_session_character_opinion(opinion.id).opinion == "Trust"
    assert [o.id for o in engine.list_session_character_opinions(story.id, alice.id)] == [opinion.id]
    assert engine.update_session_character_opinion(opinion.id, opinion="Respect").opinion == "Respect"
    engine.delete_session_character_opinion(opinion.id)
    assert engine.list_session_character_opinions(story.id) == []
    engine.delete_session_character(alice.id)
    assert [c.id for c in engine.list_session_characters(session_narrative_id=story.id)] == [bob.id]


def test_directly_add_session_character_alongside_template_character(engine):
    template = engine.create_template_narrative_with_background("Quest", "World", "Start")
    engine.create_template_character_with_background(template.id, "Mira", "Scout", "Healthy")
    story = engine.create_session_narrative(template.id)

    mira = story.session_characters[0]
    directly_added = engine.create_session_character(story.id, "Rook", "Guide", "Well")
    assert directly_added.background.background == "Guide"

    assert [c.id for c in engine.list_session_characters(session_narrative_id=story.id)] == [
        mira.id,
        directly_added.id,
    ]
    assert engine.get_session_character(directly_added.id).name == "Rook"


def test_turn_dialogue_crud_order_and_cascades(engine):
    template = engine.create_template_narrative("Quest", "Start")
    engine.create_template_narrative_background_graph(
        template.id,
        TemplateNarrativeBackgroundGraphSpec.builder()
        .add_background("start", "World Start", is_initial=True)
        .add_background("alt", "World Alt")
        .add_transition("start", "alt", "Portal opens")
        .build(),
    )
    story = engine.create_session_narrative(template.id)
    session_bgs = engine.list_session_narrative_backgrounds(session_narrative_id=story.id)
    alt_bg = next(bg for bg in session_bgs if bg.background == "World Alt")
    character = engine.create_session_character(story.id, "Mira", "Scout", "Well")
    turn = engine.create_session_turn(
        story.id,
        "Enter the castle",
        [],
        event_summary="The castle gate opened and Mira invited entry.",
    )
    assert turn.turn_index == 0
    assert turn.background_id == story.background_id
    assert turn.event_summary == "The castle gate opened and Mira invited entry."
    assert engine.update_session_turn(
        turn.id,
        event_summary="Mira opened the castle gate.",
    ).event_summary == "Mira opened the castle gate."
    with pytest.raises(ValidationError):
        engine.update_session_turn(turn.id, background_id=alt_bg.id)
    narration = engine.create_session_dialogue(turn.id, "The gate opens.", 0, DialogueType.Narration)
    speech = engine.create_session_dialogue(turn.id, "Come in.", 1, DialogueType.Dialogue, character.id)
    assert [d.id for d in engine.get_session_turn(turn.id).session_dialogues] == [narration.id, speech.id]
    assert engine.get_session_dialogue(speech.id).speaker_id == character.id
    assert [d.id for d in engine.list_session_dialogues_for_session_narrative(story.id)] == [narration.id, speech.id]
    assert engine.update_session_dialogue(speech.id, content="Welcome.").content == "Welcome."
    turn2 = engine.create_session_turn(story.id, "Continue", [], background_id=alt_bg.id)
    assert turn2.turn_index == 1
    assert turn2.background_id == alt_bg.id
    assert turn2.event_summary == ""
    listed_turns = engine.list_session_turns(session_narrative_id=story.id)
    assert [t.id for t in listed_turns] == [turn.id, turn2.id]
    assert [t.background_id for t in listed_turns] == [story.background_id, alt_bg.id]
    with pytest.raises(ResourceNotFoundError):
        engine.create_session_turn(story.id, "Missing bg", [], background_id=99999)
    engine.delete_session_turn(turn.id)
    assert engine.list_session_dialogues_for_turn(turn.id) == []
    assert engine.get_session_character(character.id).id == character.id
    with pytest.raises(ResourceNotFoundError):
        engine.get_session_turn(turn.id)


def test_session_character_memory_crud_and_listing(engine):
    template = engine.create_template_narrative_with_background("Quest", "World", "Start")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "A", "Well")
    bob = engine.create_session_character(story.id, "Bob", "B", "Well")
    turn_one = engine.create_session_turn(story.id, "First event", [])
    turn_two = engine.create_session_turn(story.id, "Second event", [])

    alice_memory_two = engine.create_session_character_memory(
        alice.id, turn_two.id, "Alice remembers the second event"
    )
    alice_memory_one = engine.create_session_character_memory(
        alice.id, turn_one.id, "Alice remembers the first event"
    )
    bob_memory_one = engine.create_session_character_memory(
        bob.id, turn_one.id, "Bob remembers the first event"
    )

    assert engine.get_session_character_memory(alice_memory_one.id).memory == (
        "Alice remembers the first event"
    )
    assert [memory.id for memory in
            engine.list_session_character_memories_for_character(alice.id)] == [
        alice_memory_one.id,
        alice_memory_two.id,
    ]
    assert [memory.id for memory in
            engine.list_session_character_memories_for_turn(turn_one.id)] == [
        alice_memory_one.id,
        bob_memory_one.id,
    ]
    assert engine.update_session_character_memory(
        alice_memory_two.id, memory="Alice remembers more"
    ).memory == "Alice remembers more"

    engine.delete_session_character_memory(alice_memory_two.id)
    assert [memory.id for memory in
            engine.list_session_character_memories_for_character(alice.id)] == [
        alice_memory_one.id,
    ]
    with pytest.raises(ResourceNotFoundError):
        engine.get_session_character_memory(alice_memory_two.id)


def test_session_character_memory_cascades_with_turn(engine):
    template = engine.create_template_narrative_with_background("Quest", "World", "Start")
    story = engine.create_session_narrative(template.id)
    character = engine.create_session_character(story.id, "Alice", "A", "Well")
    turn = engine.create_session_turn(story.id, "An event", [])
    memory = engine.create_session_character_memory(
        character.id, turn.id, "A remembered event"
    )

    engine.delete_session_turn(turn.id)

    assert engine.list_session_character_memories_for_character(character.id) == []
    with pytest.raises(ResourceNotFoundError):
        engine.get_session_character_memory(memory.id)


def test_empty_update_is_noop_and_missing_resources_raise(engine):
    template = engine.create_template_narrative_with_background("Quest", "World", "Start")
    assert engine.update_template_narrative(template.id).name == "Quest"
    with pytest.raises(
        ResourceNotFoundError,
        match="TemplateNarrative resource with ID 99999 was not found",
    ):
        engine.get_template_narrative(99999)
    with pytest.raises(ResourceNotFoundError):
        engine.delete_session_narrative(99999)


def test_compaction_summary_crud_and_access_separation(engine):
    template = engine.create_template_narrative_with_background("Quest", "World", "Start")
    engine.create_template_character_with_background(template.id, "Mira", "Scout", "Healthy")
    story = engine.create_session_narrative(template.id)
    rook = engine.create_session_character(story.id, "Rook", "Guide", "Well")

    # Newly created records default to cutoff=0 and summary=None.
    assert story.story_cutoff_index == 0
    assert story.pre_cutoff_story_summary is None
    assert rook.memory_cutoff_index == 0
    assert rook.pre_cutoff_memory_summary is None

    # List schemas omit internal compaction fields.
    narrative_list_item = engine.list_session_narratives()[0]
    assert not hasattr(narrative_list_item, "story_cutoff_index")
    assert not hasattr(narrative_list_item, "pre_cutoff_story_summary")
    character_list_item = engine.list_session_characters(session_narrative_id=story.id)[0]
    assert not hasattr(character_list_item, "memory_cutoff_index")
    assert not hasattr(character_list_item, "pre_cutoff_memory_summary")

    # General update rejects both cutoff index and pre-cutoff summary changes.
    with pytest.raises(ValidationError):
        engine.update_session_narrative(story.id, story_cutoff_index=3)
    with pytest.raises(ValidationError):
        engine.update_session_narrative(story.id, pre_cutoff_story_summary="Blocked")
    with pytest.raises(ValidationError):
        engine.update_session_character(rook.id, memory_cutoff_index=2)
    with pytest.raises(ValidationError):
        engine.update_session_character(rook.id, pre_cutoff_memory_summary="Blocked")

    # Dedicated compaction methods atomically update cutoff index and summary.
    compacted_story = engine.update_session_narrative_story_compaction(
        story.id,
        story_cutoff_index=4,
        pre_cutoff_story_summary="Turns 0-3 summary.",
    )
    assert compacted_story.story_cutoff_index == 4
    assert compacted_story.pre_cutoff_story_summary == "Turns 0-3 summary."
    assert engine.get_session_narrative(story.id).story_cutoff_index == 4
    assert engine.get_session_narrative(story.id).pre_cutoff_story_summary == "Turns 0-3 summary."

    compacted_rook = engine.update_session_character_memory_compaction(
        rook.id,
        memory_cutoff_index=3,
        pre_cutoff_memory_summary="Rook remembers early scouting.",
    )
    assert compacted_rook.memory_cutoff_index == 3
    assert compacted_rook.pre_cutoff_memory_summary == "Rook remembers early scouting."
    assert engine.get_session_character(rook.id).memory_cutoff_index == 3
    assert engine.get_session_character(rook.id).pre_cutoff_memory_summary == "Rook remembers early scouting."

    # Summaries can be edited or cleared through the dedicated compaction methods.
    edited_story = engine.update_session_narrative_story_compaction(
        story.id,
        story_cutoff_index=4,
        pre_cutoff_story_summary="User-edited story summary.",
    )
    assert edited_story.story_cutoff_index == 4
    assert edited_story.pre_cutoff_story_summary == "User-edited story summary."

    cleared_story = engine.update_session_narrative_story_compaction(
        story.id,
        story_cutoff_index=4,
        pre_cutoff_story_summary=None,
    )
    assert cleared_story.story_cutoff_index == 4
    assert cleared_story.pre_cutoff_story_summary is None

    edited_rook = engine.update_session_character_memory_compaction(
        rook.id,
        memory_cutoff_index=3,
        pre_cutoff_memory_summary="User-edited memory summary.",
    )
    assert edited_rook.memory_cutoff_index == 3
    assert edited_rook.pre_cutoff_memory_summary == "User-edited memory summary."

    cleared_rook = engine.update_session_character_memory_compaction(
        rook.id,
        memory_cutoff_index=3,
        pre_cutoff_memory_summary=None,
    )
    assert cleared_rook.memory_cutoff_index == 3
    assert cleared_rook.pre_cutoff_memory_summary is None

    # Unrelated updates preserve compaction state.
    engine.update_session_narrative_story_compaction(story.id, 5, "Persisted summary")
    assert engine.update_session_narrative(story.id, title="Renamed").story_cutoff_index == 5
    assert engine.get_session_narrative(story.id).pre_cutoff_story_summary == "Persisted summary"

    engine.update_session_character_memory_compaction(rook.id, 2, "Persisted memory")
    assert engine.update_session_character(rook.id, status="Alert").memory_cutoff_index == 2
    assert engine.get_session_character(rook.id).pre_cutoff_memory_summary == "Persisted memory"

    # Negative cutoff indices and missing resources fail cleanly.
    with pytest.raises(ValidationError):
        engine.update_session_narrative_story_compaction(story.id, -1, None)
    with pytest.raises(ValidationError):
        engine.update_session_character_memory_compaction(rook.id, -1, None)
    with pytest.raises(ResourceNotFoundError):
        engine.update_session_narrative_story_compaction(99999, 1, "Missing")
    with pytest.raises(ResourceNotFoundError):
        engine.update_session_character_memory_compaction(99999, 1, "Missing")


def test_compaction_cutoff_index_change_logs_warning(engine, caplog):
    template = engine.create_template_narrative_with_background("Quest", "World", "Start")
    story = engine.create_session_narrative(template.id)
    rook = engine.create_session_character(story.id, "Rook", "Guide", "Well")

    with caplog.at_level(logging.WARNING):
        engine.update_session_narrative_story_compaction(story.id, 3, "Story summary")
        engine.update_session_character_memory_compaction(rook.id, 2, "Memory summary")

    assert any(
        "story_cutoff_index changed (0 -> 3)" in record.message
        and "degrade LLM response quality" in record.message
        for record in caplog.records
    )
    assert any(
        "memory_cutoff_index changed (0 -> 2)" in record.message
        and "degrade LLM response quality" in record.message
        for record in caplog.records
    )

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        # Updating only summaries without changing cutoff indices does not emit cutoff warnings.
        engine.update_session_narrative_story_compaction(story.id, 3, "Edited story summary")
        engine.update_session_character_memory_compaction(rook.id, 2, "Edited memory summary")

    assert caplog.records == []


def test_template_and_session_background_crud_full_lifecycle(engine):
    t1 = engine.create_template_narrative("Harbor", "Foggy dawn")
    t2 = engine.create_template_narrative_with_background("Desert", "Sunlit dunes", "Caravan arrives")

    # Single background creation with set_as_initial=True sets TemplateNarrative.initial_background_id.
    bg_a = engine.create_template_narrative_background(
        t1.id,
        "pier",
        "Foggy harbor pier",
        set_as_initial=True,
    )
    bg_b = engine.create_template_narrative_background(t1.id, "cellar", "Secret lighthouse cellar")
    bg_c = engine.create_template_narrative_background(t1.id, "escape", "Open sea escape")
    assert engine.get_template_narrative(t1.id).initial_background_id == bg_a.id

    # list_template_narrative_backgrounds: global, filtered by template, and search_term.
    assert [bg.id for bg in engine.list_template_narrative_backgrounds()] == [
        t2.initial_background_id,
        bg_a.id,
        bg_b.id,
        bg_c.id,
    ]
    assert [bg.id for bg in engine.list_template_narrative_backgrounds(template_narrative_id=t1.id)] == [
        bg_a.id,
        bg_b.id,
        bg_c.id,
    ]
    assert [bg.id for bg in engine.list_template_narrative_backgrounds(search_term="lighthouse")] == [
        bg_b.id
    ]
    assert [
        bg.id
        for bg in engine.list_template_narrative_backgrounds(
            template_narrative_id=t1.id,
            search_term="dunes",
        )
    ] == []

    # Update template background: empty noop, valid update, reject None / unknown / missing.
    assert engine.update_template_narrative_background(bg_b.id).background == "Secret lighthouse cellar"
    assert (
        engine.update_template_narrative_background(
            bg_b.id, background="Flooded lighthouse cellar"
        ).background
        == "Flooded lighthouse cellar"
    )
    with pytest.raises(ValidationError):
        engine.update_template_narrative_background(bg_b.id, background=None)
    with pytest.raises(ValidationError):
        engine.update_template_narrative_background(bg_b.id, unknown_field="x")
    with pytest.raises(ResourceNotFoundError):
        engine.update_template_narrative_background(99999, background="Missing")
    with pytest.raises(ResourceNotFoundError):
        engine.get_template_narrative_background(99999)
    with pytest.raises(ResourceNotFoundError):
        engine.delete_template_narrative_background(99999)
    with pytest.raises(ResourceNotFoundError):
        engine.create_template_narrative_background(99999, "orphan", "Orphan")

    # Template transition CRUD: create, duplicate/self/missing errors, list filters, update, direct delete.
    tr_ab = engine.create_template_narrative_background_transition(
        t1.id, bg_a.id, bg_b.id, "Find the brass key"
    )
    tr_bc = engine.create_template_narrative_background_transition(
        t1.id, bg_b.id, bg_c.id, "Reach the hidden boat"
    )
    with pytest.raises(InvalidOperationError):
        engine.create_template_narrative_background_transition(
            t1.id, bg_a.id, bg_b.id, "Duplicate edge"
        )
    with pytest.raises(ValidationError):
        engine.create_template_narrative_background_transition(
            t1.id, bg_a.id, bg_a.id, "Self loop"
        )
    with pytest.raises(ResourceNotFoundError):
        engine.create_template_narrative_background_transition(99999, bg_a.id, bg_b.id, "Bad template")
    with pytest.raises(ResourceNotFoundError):
        engine.create_template_narrative_background_transition(t1.id, 99999, bg_b.id, "Bad from")
    with pytest.raises(ResourceNotFoundError):
        engine.create_template_narrative_background_transition(t1.id, bg_a.id, 99999, "Bad to")

    assert [tr.id for tr in engine.list_template_narrative_background_transitions(t1.id)] == [
        tr_ab.id,
        tr_bc.id,
    ]
    assert [
        tr.id
        for tr in engine.list_template_narrative_background_transitions(
            t1.id, from_background_id=bg_a.id
        )
    ] == [tr_ab.id]
    assert [
        tr.id
        for tr in engine.list_template_narrative_background_transitions(
            t1.id, to_background_id=bg_c.id
        )
    ] == [tr_bc.id]
    with pytest.raises(InvalidOperationError):
        engine.list_template_narrative_background_transitions(
            t1.id, from_background_id=t2.initial_background_id
        )
    with pytest.raises(InvalidOperationError):
        engine.list_template_narrative_background_transitions(
            t1.id, to_background_id=t2.initial_background_id
        )
    with pytest.raises(ResourceNotFoundError):
        engine.list_template_narrative_background_transitions(99999)
    with pytest.raises(ResourceNotFoundError):
        engine.list_template_narrative_background_transitions(t1.id, from_background_id=99999)
    with pytest.raises(ResourceNotFoundError):
        engine.list_template_narrative_background_transitions(t1.id, to_background_id=99999)

    assert engine.update_template_narrative_background_transition(tr_ab.id).condition == "Find the brass key"
    assert (
        engine.update_template_narrative_background_transition(
            tr_ab.id, condition="Unlock cellar door"
        ).condition
        == "Unlock cellar door"
    )
    with pytest.raises(ValidationError):
        engine.update_template_narrative_background_transition(tr_ab.id, condition=None)
    with pytest.raises(ValidationError):
        engine.update_template_narrative_background_transition(tr_ab.id, extra="nope")
    with pytest.raises(ResourceNotFoundError):
        engine.update_template_narrative_background_transition(99999, condition="Missing")

    # Snapshot to session before deleting template transition directly.
    s1 = engine.create_session_narrative(t1.id)
    s2 = engine.create_session_narrative(t2.id)

    # Deleting a transition directly removes only the transition and keeps both backgrounds intact.
    engine.delete_template_narrative_background_transition(tr_bc.id)
    with pytest.raises(ResourceNotFoundError):
        engine.get_template_narrative_background_transition(tr_bc.id)
    with pytest.raises(ResourceNotFoundError):
        engine.delete_template_narrative_background_transition(tr_bc.id)
    assert engine.get_template_narrative_background(bg_b.id).outgoing_transitions == []
    assert engine.get_template_narrative_background(bg_c.id).id == bg_c.id

    # Session background & transition read-only queries (search, filters, get_transition, errors).
    s1_bgs = engine.list_session_narrative_backgrounds(session_narrative_id=s1.id)
    assert len(s1_bgs) == 3
    assert [
        bg.background
        for bg in engine.list_session_narrative_backgrounds(
            session_narrative_id=s1.id,
            search_term="Flooded",
        )
    ] == ["Flooded lighthouse cellar"]
    s1_trs = engine.list_session_narrative_background_transitions(s1.id)
    assert len(s1_trs) == 2

    fetched_s1_tr = engine.get_session_narrative_background_transition(s1_trs[0].id)
    assert fetched_s1_tr.id == s1_trs[0].id
    assert fetched_s1_tr.session_narrative_id == s1.id
    assert [
        tr.id
        for tr in engine.list_session_narrative_background_transitions(
            s1.id, from_background_id=s1_trs[0].from_background_id
        )
    ] == [s1_trs[0].id]
    assert [
        tr.id
        for tr in engine.list_session_narrative_background_transitions(
            s1.id, to_background_id=s1_trs[1].to_background_id
        )
    ] == [s1_trs[1].id]

    with pytest.raises(ResourceNotFoundError):
        engine.get_session_narrative_background(99999)
    with pytest.raises(ResourceNotFoundError):
        engine.get_session_narrative_background_transition(99999)
    with pytest.raises(ResourceNotFoundError):
        engine.list_session_narrative_background_transitions(99999)
    with pytest.raises(ResourceNotFoundError):
        engine.list_session_narrative_background_transitions(s1.id, from_background_id=99999)
    with pytest.raises(ResourceNotFoundError):
        engine.list_session_narrative_background_transitions(s1.id, to_background_id=99999)
    with pytest.raises(InvalidOperationError):
        engine.list_session_narrative_background_transitions(s1.id, from_background_id=s2.background_id)
    with pytest.raises(InvalidOperationError):
        engine.list_session_narrative_background_transitions(s1.id, to_background_id=s2.background_id)


def test_template_and_session_character_background_crud_full_lifecycle(engine):
    template = engine.create_template_narrative_with_background("Harbor", "Foggy harbor", "Dawn")
    c1 = engine.create_template_character(template.id, "Mira", "Waiting")
    c2 = engine.create_template_character_with_background(
        template.id, "Doyoon", "Royal guard", "Patrolling"
    )

    # Single background creation with set_as_initial=True sets TemplateCharacter.initial_background_id.
    bg_a = engine.create_template_character_background(
        c1.id,
        "cartographer",
        "Harbor cartographer",
        set_as_initial=True,
    )
    bg_b = engine.create_template_character_background(c1.id, "fugitive", "Betrayed fugitive")
    bg_c = engine.create_template_character_background(c1.id, "witness", "Key witness")
    assert engine.get_template_character(c1.id).initial_background_id == bg_a.id

    # list_template_character_backgrounds: global, filtered by character, and search_term.
    assert [bg.id for bg in engine.list_template_character_backgrounds()] == [
        c2.initial_background_id,
        bg_a.id,
        bg_b.id,
        bg_c.id,
    ]
    assert [bg.id for bg in engine.list_template_character_backgrounds(template_character_id=c1.id)] == [
        bg_a.id,
        bg_b.id,
        bg_c.id,
    ]
    assert [bg.id for bg in engine.list_template_character_backgrounds(search_term="fugitive")] == [
        bg_b.id
    ]
    assert [
        bg.id
        for bg in engine.list_template_character_backgrounds(
            template_character_id=c1.id,
            search_term="guard",
        )
    ] == []

    # Update template character background: empty noop, valid update, reject None / unknown / missing.
    assert engine.update_template_character_background(bg_b.id).background == "Betrayed fugitive"
    assert (
        engine.update_template_character_background(
            bg_b.id, background="Hunted fugitive"
        ).background
        == "Hunted fugitive"
    )
    with pytest.raises(ValidationError):
        engine.update_template_character_background(bg_b.id, background=None)
    with pytest.raises(ValidationError):
        engine.update_template_character_background(bg_b.id, unknown_field="x")
    with pytest.raises(ResourceNotFoundError):
        engine.update_template_character_background(99999, background="Missing")
    with pytest.raises(ResourceNotFoundError):
        engine.get_template_character_background(99999)
    with pytest.raises(ResourceNotFoundError):
        engine.delete_template_character_background(99999)
    with pytest.raises(ResourceNotFoundError):
        engine.create_template_character_background(99999, "orphan", "Orphan")

    # Template character transition CRUD: create, duplicate/self/missing errors, list filters, update, direct delete.
    tr_ab = engine.create_template_character_background_transition(
        c1.id, bg_a.id, bg_b.id, "Discovers betrayal"
    )
    tr_bc = engine.create_template_character_background_transition(
        c1.id, bg_b.id, bg_c.id, "Escapes with proof"
    )
    with pytest.raises(InvalidOperationError):
        engine.create_template_character_background_transition(
            c1.id, bg_a.id, bg_b.id, "Duplicate edge"
        )
    with pytest.raises(ValidationError):
        engine.create_template_character_background_transition(
            c1.id, bg_a.id, bg_a.id, "Self loop"
        )
    with pytest.raises(ResourceNotFoundError):
        engine.create_template_character_background_transition(99999, bg_a.id, bg_b.id, "Bad char")
    with pytest.raises(ResourceNotFoundError):
        engine.create_template_character_background_transition(c1.id, 99999, bg_b.id, "Bad from")
    with pytest.raises(ResourceNotFoundError):
        engine.create_template_character_background_transition(c1.id, bg_a.id, 99999, "Bad to")

    assert [tr.id for tr in engine.list_template_character_background_transitions(c1.id)] == [
        tr_ab.id,
        tr_bc.id,
    ]
    assert [
        tr.id
        for tr in engine.list_template_character_background_transitions(
            c1.id, from_background_id=bg_a.id
        )
    ] == [tr_ab.id]
    assert [
        tr.id
        for tr in engine.list_template_character_background_transitions(
            c1.id, to_background_id=bg_c.id
        )
    ] == [tr_bc.id]
    with pytest.raises(InvalidOperationError):
        engine.list_template_character_background_transitions(
            c1.id, from_background_id=c2.initial_background_id
        )
    with pytest.raises(InvalidOperationError):
        engine.list_template_character_background_transitions(
            c1.id, to_background_id=c2.initial_background_id
        )
    with pytest.raises(ResourceNotFoundError):
        engine.list_template_character_background_transitions(99999)
    with pytest.raises(ResourceNotFoundError):
        engine.list_template_character_background_transitions(c1.id, from_background_id=99999)
    with pytest.raises(ResourceNotFoundError):
        engine.list_template_character_background_transitions(c1.id, to_background_id=99999)

    assert (
        engine.update_template_character_background_transition(tr_ab.id).condition
        == "Discovers betrayal"
    )
    assert (
        engine.update_template_character_background_transition(
            tr_ab.id, condition="Witnesses smuggler deal"
        ).condition
        == "Witnesses smuggler deal"
    )
    with pytest.raises(ValidationError):
        engine.update_template_character_background_transition(tr_ab.id, condition=None)
    with pytest.raises(ValidationError):
        engine.update_template_character_background_transition(tr_ab.id, extra="nope")
    with pytest.raises(ResourceNotFoundError):
        engine.update_template_character_background_transition(99999, condition="Missing")

    # Snapshot to session before deleting template transition directly.
    story = engine.create_session_narrative(template.id)
    s_mira, s_doyoon = engine.list_session_characters(session_narrative_id=story.id)

    # Deleting a transition directly removes only the transition and keeps both backgrounds intact.
    engine.delete_template_character_background_transition(tr_bc.id)
    with pytest.raises(ResourceNotFoundError):
        engine.get_template_character_background_transition(tr_bc.id)
    with pytest.raises(ResourceNotFoundError):
        engine.delete_template_character_background_transition(tr_bc.id)
    assert engine.get_template_character_background(bg_b.id).outgoing_transitions == []
    assert engine.get_template_character_background(bg_c.id).id == bg_c.id

    # Session character background & transition read-only queries.
    mira_bgs = engine.list_session_character_backgrounds(session_character_id=s_mira.id)
    assert len(mira_bgs) == 3
    assert [
        bg.background
        for bg in engine.list_session_character_backgrounds(
            session_character_id=s_mira.id,
            search_term="Hunted",
        )
    ] == ["Hunted fugitive"]
    mira_trs = engine.list_session_character_background_transitions(s_mira.id)
    assert len(mira_trs) == 2

    fetched_tr = engine.get_session_character_background_transition(mira_trs[0].id)
    assert fetched_tr.id == mira_trs[0].id
    assert fetched_tr.session_character_id == s_mira.id
    assert [
        tr.id
        for tr in engine.list_session_character_background_transitions(
            s_mira.id, from_background_id=mira_trs[0].from_background_id
        )
    ] == [mira_trs[0].id]
    assert [
        tr.id
        for tr in engine.list_session_character_background_transitions(
            s_mira.id, to_background_id=mira_trs[1].to_background_id
        )
    ] == [mira_trs[1].id]

    with pytest.raises(ResourceNotFoundError):
        engine.get_session_character_background(99999)
    with pytest.raises(ResourceNotFoundError):
        engine.get_session_character_background_transition(99999)
    with pytest.raises(ResourceNotFoundError):
        engine.list_session_character_background_transitions(99999)
    with pytest.raises(ResourceNotFoundError):
        engine.list_session_character_background_transitions(s_mira.id, from_background_id=99999)
    with pytest.raises(ResourceNotFoundError):
        engine.list_session_character_background_transitions(s_mira.id, to_background_id=99999)
    with pytest.raises(InvalidOperationError):
        engine.list_session_character_background_transitions(
            s_mira.id, from_background_id=s_doyoon.background_id
        )
    with pytest.raises(InvalidOperationError):
        engine.list_session_character_background_transitions(
            s_mira.id, to_background_id=s_doyoon.background_id
        )

    # Direct session character creation with a full multi-state background graph.
    rook = engine.create_session_character_with_background_graph(
        story.id,
        name="Rook",
        status="Arrived at pier",
        graph=(
            TemplateCharacterBackgroundGraphSpec.builder()
            .add_background("guide", "Harbor guide", is_initial=True)
            .add_background("ally", "Sworn ally")
            .add_transition("guide", "ally", "Survives ambush together")
            .build()
        ),
    )
    assert rook.background.background == "Harbor guide"
    assert len(engine.list_session_character_backgrounds(session_character_id=rook.id)) == 2
    assert len(engine.list_session_character_background_transitions(rook.id)) == 1


def test_service_level_crud_error_paths(engine):
    t1 = engine.create_template_narrative_with_background("T1", "World 1", "Start 1")
    with pytest.raises(ValidationError):
        engine.update_template_narrative(t1.id, initial_background_id=None)
    with pytest.raises(ResourceNotFoundError):
        engine.update_template_narrative(t1.id, initial_background_id=99999)

    tc1 = engine.create_template_character_with_background(t1.id, "TemplateChar", "BG", "Ready")
    with pytest.raises(ValidationError):
        engine.update_template_character(tc1.id, initial_background_id=None)
    with pytest.raises(ResourceNotFoundError):
        engine.update_template_character(tc1.id, initial_background_id=99999)

    s1 = engine.create_session_narrative(t1.id, title="S1")
    s2 = engine.create_session_narrative(t1.id, title="S2")
    alice = engine.create_session_character(s1.id, "Alice", "Scout", "Well")
    bob = engine.create_session_character(s1.id, "Bob", "Guard", "Well")
    eve = engine.create_session_character(s2.id, "Eve", "Spy", "Well")
    turn1 = engine.create_session_turn(s1.id, "Move", [])
    turn2 = engine.create_session_turn(s2.id, "Wait", [])

    # Opinion service errors: self, duplicate, cross-session.
    with pytest.raises(InvalidOperationError):
        engine.create_session_character_opinion(s1.id, alice.id, alice.id, "Self")
    engine.create_session_character_opinion(s1.id, alice.id, bob.id, "Trust")
    with pytest.raises(InvalidOperationError):
        engine.create_session_character_opinion(s1.id, alice.id, bob.id, "Duplicate")
    with pytest.raises(InvalidOperationError):
        engine.create_session_character_opinion(s1.id, alice.id, eve.id, "Cross")

    # Character memory service errors: duplicate and cross-session.
    engine.create_session_character_memory(alice.id, turn1.id, "First memory")
    with pytest.raises(InvalidOperationError):
        engine.create_session_character_memory(alice.id, turn1.id, "Duplicate memory")
    with pytest.raises(InvalidOperationError):
        engine.create_session_character_memory(alice.id, turn2.id, "Cross session memory")

    # Dialogue service errors: cross-session speaker on create and update.
    with pytest.raises(InvalidOperationError):
        engine.create_session_dialogue(turn1.id, "Hi", 0, DialogueType.Dialogue, eve.id)
    dlg = engine.create_session_dialogue(turn1.id, "Hi", 0, DialogueType.Dialogue, alice.id)
    assert dlg.speaker_background_id == alice.background_id
    with pytest.raises(InvalidOperationError):
        engine.update_session_dialogue(dlg.id, speaker_id=eve.id)
