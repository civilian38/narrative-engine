import pytest
from alembic import command
from alembic.config import Config
from pathlib import Path
from pydantic import ValidationError
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError

import narrative_engine
from narrative_engine import (
    InvalidOperationError,
    ResourceNotFoundError,
    SessionNarrativeBackgroundList,
    SessionNarrativeBackgroundRetrieve,
    SessionNarrativeBackgroundTransitionList,
    SessionNarrativeBackgroundTransitionRetrieve,
    TemplateNarrativeBackgroundGraphBuilder,
    TemplateNarrativeBackgroundGraphResult,
    TemplateNarrativeBackgroundGraphSpec,
    TemplateNarrativeBackgroundList,
    TemplateNarrativeBackgroundNodeSpec,
    TemplateNarrativeBackgroundRetrieve,
    TemplateNarrativeBackgroundTransitionList,
    TemplateNarrativeBackgroundTransitionRetrieve,
    TemplateNarrativeBackgroundTransitionSpec,
)
from narrative_engine.config import (
    MAX_BACKGROUND_NAME_LENGTH,
    MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH,
    MAX_WORLD_BACKGROUND_LENGTH,
)
from narrative_engine.domain.database import Database
from narrative_engine.domain.models import (
    SessionNarrative,
    SessionNarrativeBackground,
    SessionNarrativeBackgroundTransition,
    SessionTurn,
    TemplateNarrative,
    TemplateNarrativeBackground,
    TemplateNarrativeBackgroundTransition,
)
from narrative_engine.services.llm_service import LLMService


def test_public_exports_include_dynamic_background_types():
    assert narrative_engine.TemplateNarrativeBackgroundGraphSpec is TemplateNarrativeBackgroundGraphSpec
    assert narrative_engine.TemplateNarrativeBackgroundGraphBuilder is TemplateNarrativeBackgroundGraphBuilder
    assert narrative_engine.TemplateNarrativeBackgroundNodeSpec is TemplateNarrativeBackgroundNodeSpec
    assert narrative_engine.TemplateNarrativeBackgroundTransitionSpec is TemplateNarrativeBackgroundTransitionSpec
    assert narrative_engine.TemplateNarrativeBackgroundGraphResult is TemplateNarrativeBackgroundGraphResult
    assert narrative_engine.TemplateNarrativeBackgroundRetrieve is TemplateNarrativeBackgroundRetrieve
    assert narrative_engine.TemplateNarrativeBackgroundList is TemplateNarrativeBackgroundList
    assert narrative_engine.TemplateNarrativeBackgroundTransitionRetrieve is TemplateNarrativeBackgroundTransitionRetrieve
    assert narrative_engine.TemplateNarrativeBackgroundTransitionList is TemplateNarrativeBackgroundTransitionList
    assert narrative_engine.SessionNarrativeBackgroundRetrieve is SessionNarrativeBackgroundRetrieve
    assert narrative_engine.SessionNarrativeBackgroundList is SessionNarrativeBackgroundList
    assert narrative_engine.SessionNarrativeBackgroundTransitionRetrieve is SessionNarrativeBackgroundTransitionRetrieve
    assert narrative_engine.SessionNarrativeBackgroundTransitionList is SessionNarrativeBackgroundTransitionList


def test_two_template_creation_modes_and_uninitialized_session_guard(engine):
    # Mode 1: create template without background, then attach a graph separately.
    empty_template = engine.create_template_narrative(
        name="Branching Harbor",
        initial_situation="Fog blankets the pier.",
        template_description="Multi-ending template",
    )
    assert empty_template.initial_background_id is None
    assert empty_template.initial_background is None
    assert empty_template.narrative_backgrounds == []

    # Creating a session before initial_background_id is set fails cleanly.
    with pytest.raises(InvalidOperationError, match="initial_background_id"):
        engine.create_session_narrative(empty_template.id)

    # Mode 2: create template and initial background atomically.
    single_template = engine.create_template_narrative_with_background(
        name="Simple Harbor",
        initial_background="A quiet northern harbor where magic is fading.",
        initial_situation="Evening bells ring.",
    )
    assert single_template.initial_background_id is not None
    assert single_template.initial_background is not None
    assert (
        single_template.initial_background.background
        == "A quiet northern harbor where magic is fading."
    )
    assert len(single_template.narrative_backgrounds) == 1

    story = engine.create_session_narrative(single_template.id)
    assert story.background.background == "A quiet northern harbor where magic is fading."
    assert story.background_id == story.background.id


def test_batch_background_graph_builder_and_snapshot_cloning(engine):
    template = engine.create_template_narrative(
        name="Lighthouse Mystery",
        initial_situation="The lighthouse lamp goes dark.",
    )

    graph_spec = (
        TemplateNarrativeBackgroundGraphSpec.builder()
        .add_background(
            "prologue",
            "Foggy harbor under curfew.",
            available_backdrops=["harbor_pier", "lighthouse"],
            is_initial=True,
        )
        .add_background(
            "conspiracy",
            "The guard captain runs the smuggling ring.",
            available_backdrops=["canal", "warehouse"],
        )
        .add_background("ending_escape", "The truth is exposed and the harbor opens.")
        .add_background("ending_silence", "The smugglers seize the port permanently.")
        .add_transition(
            "prologue",
            "conspiracy",
            "The protagonist uncovers the ledger inside the lighthouse cellar.",
        )
        .add_transition(
            "conspiracy",
            "ending_escape",
            "The protagonist delivers the ledger to the royal fleet.",
        )
        .add_transition(
            "conspiracy",
            "ending_silence",
            "The protagonist destroys the ledger or joins the captain.",
        )
        .build()
    )

    result = engine.create_template_narrative_background_graph(
        template.id,
        graph=graph_spec,
    )
    assert result.template_narrative_id == template.id
    assert result.initial_background_id == result.background_ids_by_name["prologue"]
    assert len(result.backgrounds) == 4
    assert len(result.transitions) == 3

    loaded_template = engine.get_template_narrative(template.id)
    assert loaded_template.initial_background_id == result.background_ids_by_name["prologue"]
    assert len(loaded_template.narrative_backgrounds) == 4

    prologue_bg = engine.get_template_narrative_background(
        result.background_ids_by_name["prologue"]
    )
    assert prologue_bg.name == "prologue"
    assert prologue_bg.available_backdrops == ["harbor_pier", "lighthouse"]
    assert len(prologue_bg.outgoing_transitions) == 1
    assert prologue_bg.outgoing_transitions[0].to_background_id == result.background_ids_by_name["conspiracy"]
    assert prologue_bg.incoming_transitions == []

    # Creating a session deep-clones all 4 backgrounds (with names and markers) and 3 transitions independently.
    story = engine.create_session_narrative(template.id)
    assert story.background.name == "prologue"
    assert story.background.background == "Foggy harbor under curfew."
    assert story.background.available_backdrops == ["harbor_pier", "lighthouse"]

    session_bgs = engine.list_session_narrative_backgrounds(session_narrative_id=story.id)
    session_trs = engine.list_session_narrative_background_transitions(story.id)
    assert len(session_bgs) == 4
    assert len(session_trs) == 3
    assert {bg.name for bg in session_bgs} == {
        "prologue",
        "conspiracy",
        "ending_escape",
        "ending_silence",
    }
    conspiracy_session_bg = next(bg for bg in session_bgs if bg.name == "conspiracy")
    assert conspiracy_session_bg.available_backdrops == ["canal", "warehouse"]
    session_initial = engine.get_session_narrative_background(story.background_id)
    assert len(session_initial.outgoing_transitions) == 1
    assert (
        session_initial.outgoing_transitions[0].condition
        == "The protagonist uncovers the ledger inside the lighthouse cellar."
    )

    # Updating template backgrounds and transitions does NOT mutate existing session snapshots.
    engine.update_template_narrative_background(
        result.background_ids_by_name["prologue"],
        name="prologue_edited",
        background="Edited template prologue.",
        available_backdrops=["edited_dock"],
    )
    engine.update_template_narrative_background_transition(
        result.transitions[0].id,
        condition="Edited template transition condition.",
    )
    assert engine.get_session_narrative(story.id).background.name == "prologue"
    assert engine.get_session_narrative(story.id).background.background == "Foggy harbor under curfew."
    assert engine.get_session_narrative(story.id).background.available_backdrops == [
        "harbor_pier",
        "lighthouse",
    ]
    assert (
        engine.get_session_narrative_background(story.background_id)
        .outgoing_transitions[0]
        .condition
        == "The protagonist uncovers the ledger inside the lighthouse cellar."
    )

    # Deleting the template preserves the session and its cloned background graph.
    engine.delete_template_narrative(template.id)
    with engine.database.session() as session:
        assert session.scalar(select(func.count()).select_from(TemplateNarrativeBackground)) == 0
        assert (
            session.scalar(select(func.count()).select_from(TemplateNarrativeBackgroundTransition))
            == 0
        )
        assert session.scalar(select(func.count()).select_from(SessionNarrativeBackground)) == 4
        assert (
            session.scalar(select(func.count()).select_from(SessionNarrativeBackgroundTransition))
            == 3
        )
    assert engine.get_session_narrative(story.id).template_narrative_id is None
    assert engine.get_session_narrative(story.id).background.background == "Foggy harbor under curfew."

    # Deleting the session cascades all cloned backgrounds, transitions, and turns.
    engine.create_session_turn(story.id, "Inspect the pier", [])
    engine.delete_session_narrative(story.id)
    with engine.database.session() as session:
        assert session.scalar(select(func.count()).select_from(SessionNarrativeBackground)) == 0
        assert (
            session.scalar(select(func.count()).select_from(SessionNarrativeBackgroundTransition))
            == 0
        )
        assert session.scalar(select(func.count()).select_from(SessionTurn)) == 0


def test_batch_graph_accepts_direct_specs_or_dicts_and_validates_errors(engine):
    template = engine.create_template_narrative("Direct", "Start")

    result = engine.create_template_narrative_background_graph(
        template.id,
        backgrounds=[
            TemplateNarrativeBackgroundNodeSpec(
                name="a",
                background="State A",
                available_backdrops=["room_a"],
            ),
            {"name": "b", "background": "State B", "available_backdrops": ["room_b"]},
        ],
        transitions=[
            {"from_name": "a", "to_name": "b", "condition": "A leads to B"},
        ],
        initial_name="a",
    )
    assert result.initial_background_id == result.background_ids_by_name["a"]
    assert len(result.transitions) == 1

    # Invalid specs: duplicate name, existing name collision, unknown name, self-loop, duplicate transition, missing/ambiguous args.
    with pytest.raises(InvalidOperationError, match="already has a background named"):
        engine.create_template_narrative_background_graph(
            template.id,
            backgrounds=[{"name": "a", "background": "Duplicate on template"}],
        )
    with pytest.raises(ValidationError):
        TemplateNarrativeBackgroundGraphSpec(
            backgrounds=[
                TemplateNarrativeBackgroundNodeSpec(name="a", background="One"),
                TemplateNarrativeBackgroundNodeSpec(name="a", background="Two"),
            ]
        )
    with pytest.raises(ValidationError):
        TemplateNarrativeBackgroundGraphSpec(
            backgrounds=[TemplateNarrativeBackgroundNodeSpec(name="a", background="One")],
            transitions=[
                TemplateNarrativeBackgroundTransitionSpec(
                    from_name="a", to_name="missing", condition="Cond"
                )
            ],
        )
    with pytest.raises(ValidationError):
        TemplateNarrativeBackgroundTransitionSpec(
            from_name="a", to_name="a", condition="Self"
        )
    with pytest.raises(ValidationError):
        TemplateNarrativeBackgroundGraphSpec(
            backgrounds=[
                TemplateNarrativeBackgroundNodeSpec(name="a", background="One"),
                TemplateNarrativeBackgroundNodeSpec(name="b", background="Two"),
            ],
            transitions=[
                TemplateNarrativeBackgroundTransitionSpec(
                    from_name="a", to_name="b", condition="First"
                ),
                TemplateNarrativeBackgroundTransitionSpec(
                    from_name="a", to_name="b", condition="Duplicate"
                ),
            ],
        )
    with pytest.raises(InvalidOperationError):
        engine.create_template_narrative_background_graph(template.id)
    with pytest.raises(InvalidOperationError):
        engine.create_template_narrative_background_graph(
            template.id,
            graph=TemplateNarrativeBackgroundGraphSpec.builder().add_background("x", "X").build(),
            backgrounds=[{"name": "y", "background": "Y"}],
        )
    with pytest.raises(ResourceNotFoundError):
        engine.create_template_narrative_background_graph(
            99999,
            graph=TemplateNarrativeBackgroundGraphSpec.builder().add_background("x", "X").build(),
        )

    # initial_name=None appends nodes/transitions without overwriting existing initial_background_id.
    appended = engine.create_template_narrative_background_graph(
        template.id,
        TemplateNarrativeBackgroundGraphSpec.builder()
        .add_background("c", "State C")
        .add_background("d", "State D")
        .add_transition("c", "d", "C leads to D")
        .build(),
    )
    assert appended.initial_background_id == result.background_ids_by_name["a"]
    assert engine.get_template_narrative(template.id).initial_background_id == result.background_ids_by_name["a"]
    assert len(engine.list_template_narrative_backgrounds(template_narrative_id=template.id)) == 4

    # Builder helpers & spec edge cases: set_initial(), duplicate is_initial, unknown initial_name, empty backgrounds.
    explicit_initial = (
        TemplateNarrativeBackgroundGraphSpec.builder()
        .add_background("p1", "Phase 1")
        .add_background("p2", "Phase 2")
        .set_initial("p2")
        .build()
    )
    assert explicit_initial.initial_name == "p2"

    with pytest.raises(ValueError, match="already set"):
        (
            TemplateNarrativeBackgroundGraphSpec.builder()
            .add_background("p1", "Phase 1", is_initial=True)
            .add_background("p2", "Phase 2", is_initial=True)
        )
    with pytest.raises(ValidationError):
        TemplateNarrativeBackgroundGraphSpec(
            backgrounds=[TemplateNarrativeBackgroundNodeSpec(name="a", background="One")],
            initial_name="unknown",
        )
    with pytest.raises(ValidationError):
        TemplateNarrativeBackgroundGraphSpec(backgrounds=[])


def test_template_background_crud_and_session_immutability(engine):
    t1 = engine.create_template_narrative_with_background("T1", "BG 1", "Start 1")
    t2 = engine.create_template_narrative_with_background("T2", "BG 2", "Start 2")
    bg1_id = t1.initial_background_id
    assert bg1_id is not None

    bg1_alt = engine.create_template_narrative_background(
        t1.id, "alt_phase", "BG 1 Alt", available_backdrops=["alt_room"]
    )
    assert bg1_alt.name == "alt_phase"
    assert bg1_alt.available_backdrops == ["alt_room"]

    # Duplicate name within the same template is rejected on create and update.
    with pytest.raises(InvalidOperationError, match="already has a background named"):
        engine.create_template_narrative_background(t1.id, "alt_phase", "Duplicate")
    with pytest.raises(InvalidOperationError, match="already has a background named"):
        engine.update_template_narrative_background(bg1_alt.id, name="default")
    tr = engine.create_template_narrative_background_transition(
        t1.id,
        bg1_id,
        bg1_alt.id,
        "Condition 1",
    )
    assert engine.get_template_narrative_background_transition(tr.id).condition == "Condition 1"
    assert len(engine.list_template_narrative_background_transitions(t1.id, from_background_id=bg1_id)) == 1
    assert engine.update_template_narrative_background_transition(tr.id, condition="Updated Cond").condition == "Updated Cond"

    # Cannot delete initial_background_id while template references it.
    with pytest.raises(InvalidOperationError, match="initial_background_id"):
        engine.delete_template_narrative_background(bg1_id)

    # Cannot assign initial_background_id from another template.
    with pytest.raises(InvalidOperationError):
        engine.update_template_narrative(t1.id, initial_background_id=t2.initial_background_id)

    # Switching initial_background_id allows deleting the previous background (and cascades its transitions).
    updated_t1 = engine.update_template_narrative(t1.id, initial_background_id=bg1_alt.id)
    assert updated_t1.initial_background_id == bg1_alt.id
    engine.delete_template_narrative_background(bg1_id)
    with pytest.raises(ResourceNotFoundError):
        engine.get_template_narrative_background_transition(tr.id)

    # Cross-template transition is rejected.
    with pytest.raises(InvalidOperationError):
        engine.create_template_narrative_background_transition(
            t1.id,
            bg1_alt.id,
            t2.initial_background_id,
            "Cross template",
        )

    # SessionNarrativeUpdate strictly forbids modifying world_description, background, or background_id.
    story = engine.create_session_narrative(t1.id)
    for forbidden_kwargs in (
        {"world_description": "Hacked"},
        {"background": "Hacked"},
        {"background_id": story.background_id},
    ):
        with pytest.raises(ValidationError):
            engine.update_session_narrative(story.id, **forbidden_kwargs)

    # SessionNarrativeBackgroundService exposes read-only methods only.
    assert not hasattr(engine.session_narrative_background_service, "create")
    assert not hasattr(engine.session_narrative_background_service, "update")
    assert not hasattr(engine.session_narrative_background_service, "delete")
    assert not hasattr(engine, "update_session_narrative_background")
    assert not hasattr(engine, "delete_session_narrative_background")


def test_sqlite_constraints_on_dynamic_backgrounds_and_turns(engine):
    t1 = engine.create_template_narrative_with_background("T1", "World 1", "Start")
    t2 = engine.create_template_narrative_with_background("T2", "World 2", "Start")
    s1 = engine.create_session_narrative(t1.id)
    s2 = engine.create_session_narrative(t2.id)

    # Length & uniqueness constraints on template/session backgrounds & transition conditions.
    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                TemplateNarrativeBackground(
                    template_narrative_id=t1.id,
                    name="too_long_bg",
                    background="b" * (MAX_WORLD_BACKGROUND_LENGTH + 1),
                )
            )
    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                TemplateNarrativeBackground(
                    template_narrative_id=t1.id,
                    name="n" * (MAX_BACKGROUND_NAME_LENGTH + 1),
                    background="Valid",
                )
            )
    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                TemplateNarrativeBackground(
                    template_narrative_id=t1.id,
                    name="default",
                    background="Duplicate name",
                )
            )
    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                SessionNarrativeBackground(
                    session_narrative_id=s1.id,
                    name="too_long_session_bg",
                    background="b" * (MAX_WORLD_BACKGROUND_LENGTH + 1),
                )
            )
    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                SessionNarrativeBackground(
                    session_narrative_id=s1.id,
                    name="default",
                    background="Duplicate session name",
                )
            )

    t1_bg2 = engine.create_template_narrative_background(t1.id, "alt", "World 1B")
    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                TemplateNarrativeBackgroundTransition(
                    template_narrative_id=t1.id,
                    from_background_id=t1.initial_background_id,
                    to_background_id=t1_bg2.id,
                    condition="c" * (MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH + 1),
                )
            )

    # Self-loop and cross-template transition constraints at DB level.
    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                TemplateNarrativeBackgroundTransition(
                    template_narrative_id=t1.id,
                    from_background_id=t1.initial_background_id,
                    to_background_id=t1.initial_background_id,
                    condition="Self",
                )
            )
    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                TemplateNarrativeBackgroundTransition(
                    template_narrative_id=t1.id,
                    from_background_id=t1.initial_background_id,
                    to_background_id=t2.initial_background_id,
                    condition="Cross",
                )
            )

    # TemplateNarrative.initial_background_id deferred composite FK rejects cross-template background.
    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            row = session.get(TemplateNarrative, t1.id)
            assert row is not None
            row.initial_background_id = t2.initial_background_id

    # SessionNarrative.background_id deferred composite FK rejects cross-session background.
    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            row = session.get(SessionNarrative, s1.id)
            assert row is not None
            row.background_id = s2.background_id

    # SessionTurn.background_id deferred composite FK rejects cross-session background.
    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                SessionTurn(
                    session_narrative_id=s1.id,
                    background_id=s2.background_id,
                    turn_index=0,
                    user_input="Cross session bg",
                )
            )

    # SessionTurn defaults to session's current background_id and rejects cross-session background_id in service.
    turn = engine.create_session_turn(s1.id, "Look around", [])
    assert turn.background_id == s1.background_id
    assert turn.background_name == "default"
    with pytest.raises(InvalidOperationError):
        engine.create_session_turn(s1.id, "Bad bg", [], background_id=s2.background_id)


def test_llm_service_reads_current_session_background_text_and_records_turn_background(engine):
    template = engine.create_template_narrative("Harbor", "Foggy dawn.")
    graph = engine.create_template_narrative_background_graph(
        template.id,
        TemplateNarrativeBackgroundGraphSpec.builder()
        .add_background(
            "stage1",
            "STAGE_ONE_WORLD_TEXT",
            available_backdrops=["pier_fog"],
            is_initial=True,
        )
        .add_background(
            "stage2",
            "STAGE_TWO_WORLD_TEXT",
            available_backdrops=["canal_ambush"],
        )
        .add_transition("stage1", "stage2", "Secret revealed")
        .build(),
    )
    assert graph.initial_background_id is not None
    engine.create_template_character_with_background(template.id, "Mira", "Cartographer", "Alert")
    story = engine.create_session_narrative(template.id)
    mira = story.session_characters[0]

    llm_service = LLMService(engine.database)

    # Prompt builders load active background text & available_backdrops cleanly under raiseload("*").
    story_prompt, story_ctx = llm_service.create_story_prompt_and_validation_context(
        story.id, "Inspect the harbor"
    )
    assert "STAGE_ONE_WORLD_TEXT" in story_prompt
    assert "STAGE_TWO_WORLD_TEXT" not in story_prompt
    assert "pier_fog" in story_prompt
    assert "canal_ambush" not in story_prompt
    assert story_ctx["allowed_backdrops"] == ["pier_fog"]

    turn = engine.create_session_turn(story.id, "Inspect the harbor", [], event_summary="Mira checked the dock.")
    assert turn.background_id == story.background_id
    assert turn.background_name == "stage1"

    summary_input = llm_service.load_story_summary_input(story.id, target_turn_index=0)
    assert summary_input.world_description == "STAGE_ONE_WORLD_TEXT"

    char_update_input = llm_service.load_character_update_prompt_input(mira.id)
    assert char_update_input.narrative.world_description == "STAGE_ONE_WORLD_TEXT"

    # When session's active background_id points to stage2, prompts reflect STAGE_TWO_WORLD_TEXT and stage2 backdrops.
    session_bgs = engine.list_session_narrative_backgrounds(session_narrative_id=story.id)
    stage2_bg = next(bg for bg in session_bgs if bg.name == "stage2")
    with engine.database.session() as session:
        story_row = session.get(SessionNarrative, story.id)
        assert story_row is not None
        story_row.background_id = stage2_bg.id

    next_prompt, next_ctx = llm_service.create_story_prompt_and_validation_context(
        story.id, "Confront the captain"
    )
    assert "STAGE_TWO_WORLD_TEXT" in next_prompt
    assert "STAGE_ONE_WORLD_TEXT" not in next_prompt
    assert "canal_ambush" in next_prompt
    assert "pier_fog" not in next_prompt
    assert next_ctx["allowed_backdrops"] == ["canal_ambush"]

    turn2 = engine.create_session_turn(story.id, "Confront the captain", [])
    assert turn2.background_id == stage2_bg.id
    assert turn2.background_name == "stage2"


def test_alembic_upgrade_and_downgrade_from_e1f2a3b4c5d6_preserves_world_descriptions(tmp_path):
    db_path = tmp_path / "dynamic_bg_migration.db"
    database = Database(str(db_path))
    src_pkg_dir = Path(__file__).resolve().parents[1] / "src" / "narrative_engine"
    alembic_cfg = Config(str(src_pkg_dir / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(src_pkg_dir / "migrations"))

    try:
        with database.engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            alembic_cfg.attributes["connection"] = conn
            command.upgrade(alembic_cfg, "e1f2a3b4c5d6")

        with database.session() as session:
            tid = session.execute(
                text(
                    "INSERT INTO template_narrative (name, world_description, initial_situation, available_backdrops) "
                    "VALUES (:name, :world_description, :initial_situation, :available_backdrops)"
                ),
                {
                    "name": "Legacy Template",
                    "world_description": "Legacy template lore",
                    "initial_situation": "Rainy dusk",
                    "available_backdrops": '["pier", "tower"]',
                },
            ).lastrowid
            sid = session.execute(
                text(
                    "INSERT INTO session_narrative (title, world_description, situation, template_narrative_id, available_backdrops) "
                    "VALUES (:title, :world_description, :situation, :template_narrative_id, :available_backdrops)"
                ),
                {
                    "title": "Legacy Session",
                    "world_description": "Legacy session lore",
                    "situation": "Rainy dusk",
                    "template_narrative_id": tid,
                    "available_backdrops": '["pier"]',
                },
            ).lastrowid
            session.execute(
                text(
                    "INSERT INTO session_turn (turn_index, user_input, session_narrative_id) "
                    "VALUES (0, 'Hello', :sid)"
                ),
                {"sid": sid},
            )

        database.migrate()

        with database.session() as session:
            tmpl = session.query(TemplateNarrative).one()
            sess = session.query(SessionNarrative).one()
            turn = session.query(SessionTurn).one()
            assert tmpl.initial_background is not None
            assert tmpl.initial_background.name == "default"
            assert tmpl.initial_background.background == "Legacy template lore"
            assert tmpl.initial_background.available_backdrops == ["pier", "tower"]
            assert sess.background is not None
            assert sess.background.name == "default"
            assert sess.background.background == "Legacy session lore"
            assert sess.background.available_backdrops == ["pier"]
            assert turn.background_id == sess.background_id
            assert turn.background_name == "default"

        with database.engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            conn.exec_driver_sql("PRAGMA foreign_keys=OFF")
            try:
                alembic_cfg.attributes["connection"] = conn
                command.downgrade(alembic_cfg, "e1f2a3b4c5d6")
            finally:
                conn.exec_driver_sql("PRAGMA foreign_keys=ON")

        with database.session() as session:
            t_row = session.execute(
                text("SELECT world_description, available_backdrops FROM template_narrative")
            ).one()
            s_row = session.execute(
                text("SELECT world_description, available_backdrops FROM session_narrative")
            ).one()
            assert t_row.world_description == "Legacy template lore"
            assert t_row.available_backdrops == '["pier", "tower"]'
            assert s_row.world_description == "Legacy session lore"
            assert s_row.available_backdrops == '["pier"]'
    finally:
        database.close()
