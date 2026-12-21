from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from pydantic import ValidationError
from sqlalchemy import func, select, text

import narrative_engine
from narrative_engine import (
    DialogueType,
    InvalidOperationError,
    ResourceNotFoundError,
    SessionCharacterBackgroundList,
    SessionCharacterBackgroundRetrieve,
    SessionCharacterBackgroundTransitionList,
    SessionCharacterBackgroundTransitionRetrieve,
    TemplateCharacterBackgroundGraphBuilder,
    TemplateCharacterBackgroundGraphResult,
    TemplateCharacterBackgroundGraphSpec,
    TemplateCharacterBackgroundList,
    TemplateCharacterBackgroundNodeSpec,
    TemplateCharacterBackgroundRetrieve,
    TemplateCharacterBackgroundTransitionList,
    TemplateCharacterBackgroundTransitionRetrieve,
    TemplateCharacterBackgroundTransitionSpec,
)
from narrative_engine.domain.database import Database
from narrative_engine.domain.models import (
    SessionCharacter,
    SessionCharacterBackground,
    SessionCharacterBackgroundTransition,
    SessionDialogue,
    TemplateCharacter,
    TemplateCharacterBackground,
    TemplateCharacterBackgroundTransition,
)
from narrative_engine.domain.schemas.llm_io import StoryCreationResponse
from narrative_engine.services.llm_service import LLMService


def test_public_exports_include_dynamic_character_background_types():
    assert narrative_engine.TemplateCharacterBackgroundGraphSpec is TemplateCharacterBackgroundGraphSpec
    assert narrative_engine.TemplateCharacterBackgroundGraphBuilder is TemplateCharacterBackgroundGraphBuilder
    assert narrative_engine.TemplateCharacterBackgroundNodeSpec is TemplateCharacterBackgroundNodeSpec
    assert narrative_engine.TemplateCharacterBackgroundTransitionSpec is TemplateCharacterBackgroundTransitionSpec
    assert narrative_engine.TemplateCharacterBackgroundGraphResult is TemplateCharacterBackgroundGraphResult
    assert narrative_engine.TemplateCharacterBackgroundRetrieve is TemplateCharacterBackgroundRetrieve
    assert narrative_engine.TemplateCharacterBackgroundList is TemplateCharacterBackgroundList
    assert narrative_engine.TemplateCharacterBackgroundTransitionRetrieve is TemplateCharacterBackgroundTransitionRetrieve
    assert narrative_engine.TemplateCharacterBackgroundTransitionList is TemplateCharacterBackgroundTransitionList
    assert narrative_engine.SessionCharacterBackgroundRetrieve is SessionCharacterBackgroundRetrieve
    assert narrative_engine.SessionCharacterBackgroundList is SessionCharacterBackgroundList
    assert narrative_engine.SessionCharacterBackgroundTransitionRetrieve is SessionCharacterBackgroundTransitionRetrieve
    assert narrative_engine.SessionCharacterBackgroundTransitionList is SessionCharacterBackgroundTransitionList


def test_two_template_character_modes_and_uninitialized_session_guard(engine):
    template = engine.create_template_narrative_with_background("Harbor", "Foggy port", "Dusk")

    # Mode 1: create TemplateCharacter without initial background.
    bare_char = engine.create_template_character(template.id, "Mira", "Alert")
    assert bare_char.initial_background_id is None
    assert bare_char.initial_background is None
    assert bare_char.character_backgrounds == []

    # Session creation fails cleanly if any TemplateCharacter lacks initial_background_id.
    with pytest.raises(InvalidOperationError, match="initial_background_id"):
        engine.create_session_narrative(template.id)

    # Assigning an initial background allows session creation.
    bg = engine.create_template_character_background(
        bare_char.id,
        "Local cartographer",
        set_as_initial=True,
    )
    assert engine.get_template_character(bare_char.id).initial_background_id == bg.id

    # Mode 2: atomic creation with single background.
    doyoon_tmpl = engine.create_template_character_with_background(
        template.id,
        "Doyoon",
        "Royal harbor guard",
        "Watchful",
    )
    assert doyoon_tmpl.initial_background is not None
    assert doyoon_tmpl.initial_background.background == "Royal harbor guard"

    story = engine.create_session_narrative(template.id)
    mira, doyoon = story.session_characters
    assert mira.background.background == "Local cartographer"
    assert doyoon.background.background == "Royal harbor guard"


def test_character_background_graph_cloning_isolation_and_cascades(engine):
    template = engine.create_template_narrative_with_background("Harbor", "Foggy port", "Dusk")
    t_doyoon = engine.create_template_character(template.id, "Doyoon", "Watchful")

    graph = (
        TemplateCharacterBackgroundGraphSpec.builder()
        .add_background("undercover", "Royal guard investigating smugglers.", is_initial=True)
        .add_background("exposed", "Corrupt guard exposed as smuggler accomplice.")
        .add_background("redeemed", "Former accomplice testifying against the syndicate.")
        .add_transition(
            "undercover",
            "exposed",
            "Mira overhears the smugglers calling Doyoon's name in the canal.",
        )
        .add_transition(
            "exposed",
            "redeemed",
            "Doyoon turns against the smugglers to protect Mira.",
        )
        .build()
    )

    result = engine.create_template_character_background_graph(t_doyoon.id, graph=graph)
    assert result.template_character_id == t_doyoon.id
    assert result.initial_background_id == result.background_ids_by_key["undercover"]
    assert len(result.backgrounds) == 3
    assert len(result.transitions) == 2

    # Appending another node with initial_key=None keeps initial_background_id unchanged.
    appended = engine.create_template_character_background_graph(
        t_doyoon.id,
        backgrounds=[{"key": "fugitive", "background": "Wanted fugitive hiding at sea."}],
    )
    assert appended.initial_background_id == result.background_ids_by_key["undercover"]

    # Session creation deep-clones character background graph independently.
    story = engine.create_session_narrative(template.id)
    doyoon = story.session_characters[0]
    assert doyoon.background.background == "Royal guard investigating smugglers."

    session_bgs = engine.list_session_character_backgrounds(session_character_id=doyoon.id)
    session_trs = engine.list_session_character_background_transitions(doyoon.id)
    assert len(session_bgs) == 4
    assert len(session_trs) == 2

    # Updating template character background & transition does NOT mutate existing session snapshot.
    engine.update_template_character_background(
        result.background_ids_by_key["undercover"],
        background="Modified template guard background.",
    )
    engine.update_template_character_background_transition(
        result.transitions[0].id,
        condition="Modified condition.",
    )
    assert engine.get_session_character(doyoon.id).background.background == "Royal guard investigating smugglers."
    assert (
        engine.get_session_character_background(doyoon.background_id)
        .outgoing_transitions[0]
        .condition
        == "Mira overhears the smugglers calling Doyoon's name in the canal."
    )

    # Deleting the template character cascades template backgrounds while preserving session character graph.
    engine.delete_template_character(t_doyoon.id)
    with engine.database.session() as session:
        assert session.scalar(select(func.count()).select_from(TemplateCharacterBackground)) == 0
        assert session.scalar(select(func.count()).select_from(TemplateCharacterBackgroundTransition)) == 0
        assert session.scalar(select(func.count()).select_from(SessionCharacterBackground)) == 4
        assert session.scalar(select(func.count()).select_from(SessionCharacterBackgroundTransition)) == 2

    # Deleting an unreferenced session character cascades its cloned backgrounds and transitions.
    engine.delete_session_character(doyoon.id)
    with engine.database.session() as session:
        assert session.scalar(select(func.count()).select_from(SessionCharacterBackground)) == 0
        assert session.scalar(select(func.count()).select_from(SessionCharacterBackgroundTransition)) == 0


def test_direct_session_character_graph_immutability_and_error_cases(engine):
    template = engine.create_template_narrative_with_background("Harbor", "Foggy port", "Dusk")
    story = engine.create_session_narrative(template.id)

    # Direct creation with graph requires initial_key / is_initial=True.
    with pytest.raises(InvalidOperationError, match="initial_key"):
        engine.create_session_character_with_background_graph(
            story.id,
            name="NoInitial",
            status="Idle",
            backgrounds=[{"key": "a", "background": "BG A"}],
        )
    with pytest.raises(InvalidOperationError):
        engine.create_session_character_with_background_graph(story.id, name="Empty", status="Idle")
    with pytest.raises(InvalidOperationError):
        engine.create_session_character_with_background_graph(
            story.id,
            name="Both",
            status="Idle",
            graph=TemplateCharacterBackgroundGraphSpec.builder().add_background("a", "A", is_initial=True).build(),
            backgrounds=[{"key": "b", "background": "B"}],
        )
    with pytest.raises(ResourceNotFoundError):
        engine.create_session_character_with_background_graph(
            99999,
            name="Ghost",
            status="Idle",
            backgrounds=[{"key": "a", "background": "BG A"}],
            initial_key="a",
        )

    # Builder & spec validation edge cases.
    explicit = (
        TemplateCharacterBackgroundGraphSpec.builder()
        .add_background("s1", "State 1")
        .add_background("s2", "State 2")
        .set_initial("s2")
        .build()
    )
    assert explicit.initial_key == "s2"
    with pytest.raises(ValueError, match="already set"):
        (
            TemplateCharacterBackgroundGraphSpec.builder()
            .add_background("s1", "State 1", is_initial=True)
            .add_background("s2", "State 2", is_initial=True)
        )
    with pytest.raises(ValidationError):
        TemplateCharacterBackgroundGraphSpec(backgrounds=[])
    with pytest.raises(ValidationError):
        TemplateCharacterBackgroundGraphSpec(
            backgrounds=[TemplateCharacterBackgroundNodeSpec(key="a", background="A")],
            initial_key="missing",
        )
    with pytest.raises(ValidationError):
        TemplateCharacterBackgroundTransitionSpec(from_key="a", to_key="a", condition="Self")

    npc = engine.create_session_character_with_background_graph(
        story.id,
        name="Rook",
        status="Watching",
        backgrounds=[
            TemplateCharacterBackgroundNodeSpec(key="guide", background="Quiet alley informant."),
            {"key": "ally", "background": "Sworn ally protecting Mira."},
        ],
        transitions=[
            {"from_key": "guide", "to_key": "ally", "condition": "Mira shares her father's map."},
        ],
        initial_key="guide",
    )
    assert npc.background.background == "Quiet alley informant."
    assert len(engine.list_session_character_backgrounds(session_character_id=npc.id)) == 2

    # SessionCharacterUpdate strictly forbids mutating background fields.
    for forbidden in (
        {"background_description": "Hacked"},
        {"background": "Hacked"},
        {"background_id": npc.background_id},
    ):
        with pytest.raises(ValidationError):
            engine.update_session_character(npc.id, **forbidden)

    # SessionCharacterBackgroundService is read-only.
    assert not hasattr(engine.session_character_background_service, "create")
    assert not hasattr(engine.session_character_background_service, "update")
    assert not hasattr(engine.session_character_background_service, "delete")
    assert not hasattr(engine, "update_session_character_background")
    assert not hasattr(engine, "delete_session_character_background")

    # Deleting template character background currently set as initial_background_id is blocked.
    tc = engine.create_template_character_with_background(template.id, "Temp", "BG 1", "Idle")
    tc_bg2 = engine.create_template_character_background(tc.id, "BG 2")
    with pytest.raises(InvalidOperationError, match="initial_background_id"):
        engine.delete_template_character_background(tc.initial_background_id)
    engine.update_template_character(tc.id, initial_background_id=tc_bg2.id)
    engine.delete_template_character_background(tc.initial_background_id)


def test_dialogue_records_speaker_background_id_and_llm_service_reads_active_background(engine):
    template = engine.create_template_narrative_with_background("Harbor", "Foggy port", "Dusk")
    t_mira = engine.create_template_character(template.id, "Mira", "Alert")
    engine.create_template_character_background_graph(
        t_mira.id,
        TemplateCharacterBackgroundGraphSpec.builder()
        .add_background("stage1", "MIRA_BG_STAGE_ONE", is_initial=True)
        .add_background("stage2", "MIRA_BG_STAGE_TWO")
        .add_transition("stage1", "stage2", "Mira learns the truth")
        .build(),
    )
    engine.create_template_character_with_background(template.id, "Doyoon", "DOYOON_BG", "Watchful")
    story = engine.create_session_narrative(template.id)
    mira, doyoon = story.session_characters
    engine.create_session_character_opinion(story.id, mira.id, doyoon.id, "Trusts him")
    engine.create_session_character_opinion(story.id, doyoon.id, mira.id, "Watches her")

    mira_bgs = engine.list_session_character_backgrounds(session_character_id=mira.id)
    mira_bg1 = mira.background_id
    mira_bg2 = next(bg.id for bg in mira_bgs if bg.id != mira_bg1)

    # 1. Pre-built SessionDialogue passed into create_session_turn auto-fills speaker_background_id.
    turn0 = engine.create_session_turn(
        story.id,
        "Meet at the pier",
        [
            SessionDialogue(content="Fog rolls in.", position=0, kind=DialogueType.Narration),
            SessionDialogue(
                content="Let's check the lighthouse.",
                position=1,
                kind=DialogueType.Dialogue,
                speaker_id=mira.id,
            ),
        ],
        event_summary="Mira suggested checking the lighthouse.",
    )
    assert turn0.session_dialogues[0].speaker_background_id is None
    assert turn0.session_dialogues[1].speaker_background_id == mira_bg1

    # 2. Manual create_session_dialogue defaults & explicit validation, plus update sync.
    dlg_explicit = engine.create_session_dialogue(
        turn0.id,
        "I know the secret.",
        2,
        DialogueType.Dialogue,
        speaker_id=mira.id,
        speaker_background_id=mira_bg2,
    )
    assert dlg_explicit.speaker_background_id == mira_bg2

    with pytest.raises(ValidationError):
        engine.create_session_dialogue(
            turn0.id,
            "Invalid narration bg",
            3,
            DialogueType.Narration,
            speaker_background_id=mira_bg1,
        )
    with pytest.raises(InvalidOperationError):
        engine.create_session_dialogue(
            turn0.id,
            "Wrong owner bg",
            3,
            DialogueType.Dialogue,
            speaker_id=mira.id,
            speaker_background_id=doyoon.background_id,
        )
    with pytest.raises(ResourceNotFoundError):
        engine.create_session_dialogue(
            turn0.id,
            "Missing bg",
            3,
            DialogueType.Dialogue,
            speaker_id=mira.id,
            speaker_background_id=99999,
        )
    with pytest.raises(ValidationError):
        engine.update_session_dialogue(dlg_explicit.id, speaker_background_id=mira_bg1)

    # Switching speaker updates speaker_background_id to new speaker's active background; converting to Narration clears it.
    switched = engine.update_session_dialogue(dlg_explicit.id, speaker_id=doyoon.id)
    assert switched.speaker_background_id == doyoon.background_id
    narrated = engine.update_session_dialogue(
        dlg_explicit.id, kind=DialogueType.Narration, speaker_id=None
    )
    assert narrated.speaker_background_id is None
    restored = engine.update_session_dialogue(
        dlg_explicit.id, kind=DialogueType.Dialogue, speaker_id=mira.id
    )
    assert restored.speaker_background_id == mira_bg1

    # 3. LLMService prompt loaders read active character background text without lazy loads.
    llm_service = LLMService(engine.database)
    story_prompt = llm_service.create_story_prompt(story.id, "Look inside")
    assert "MIRA_BG_STAGE_ONE" in story_prompt
    assert "MIRA_BG_STAGE_TWO" not in story_prompt

    engine.create_session_character_memory(mira.id, turn0.id, "Checked the pier.")
    mem_summary_input = llm_service.load_character_memory_summary_input(mira.id, target_turn_index=0)
    assert mem_summary_input.background_description == "MIRA_BG_STAGE_ONE"

    char_update_input = llm_service.load_character_update_prompt_input(mira.id)
    assert char_update_input.character.background_description == "MIRA_BG_STAGE_ONE"

    # 4. Switching Mira's active background_id updates subsequent prompts AND LLM-persisted dialogues.
    with engine.database.session() as session:
        mira_row = session.get(SessionCharacter, mira.id)
        assert mira_row is not None
        mira_row.background_id = mira_bg2

    next_prompt = llm_service.create_story_prompt(story.id, "Confront Doyoon")
    assert "MIRA_BG_STAGE_TWO" in next_prompt
    assert "MIRA_BG_STAGE_ONE" not in next_prompt

    story_result = StoryCreationResponse.model_validate(
        {
            "contents": [
                {"kind": "Narration", "content": "Lantern light flickers."},
                {
                    "kind": "Dialogue",
                    "speaker_name": "Mira",
                    "speaker_id": mira.id,
                    "content": "You lied to me.",
                },
            ],
            "event_summary": "Mira confronted Doyoon.",
            "new_world_situation": "Standoff in the canal.",
            "involved_character_ids": [mira.id],
        },
        context={
            "allowed_ids": {mira.id, doyoon.id},
            "allowed_character_names": {mira.id: "Mira", doyoon.id: "Doyoon"},
        },
    )
    persisted_turn = llm_service.push_story_creation_result(
        story.id, "Confront Doyoon", story_result
    )
    assert persisted_turn.session_dialogues[0].speaker_background_id is None
    assert persisted_turn.session_dialogues[1].speaker_background_id == mira_bg2

    # Deleting Mira while dialogues reference her is still blocked, preserving her backgrounds.
    with pytest.raises(InvalidOperationError, match="cannot be deleted"):
        engine.delete_session_character(mira.id)
    assert len(engine.list_session_character_backgrounds(session_character_id=mira.id)) == 2


def test_alembic_upgrade_and_downgrade_from_f2a3b4c5d6e7_preserves_character_backgrounds(tmp_path):
    db_path = tmp_path / "dynamic_char_bg_migration.db"
    database = Database(str(db_path))
    src_pkg_dir = Path(__file__).resolve().parents[1] / "src" / "narrative_engine"
    alembic_cfg = Config(str(src_pkg_dir / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(src_pkg_dir / "migrations"))

    try:
        with database.engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            alembic_cfg.attributes["connection"] = conn
            command.upgrade(alembic_cfg, "f2a3b4c5d6e7")

        with database.session() as session:
            tid = session.execute(
                text(
                    "INSERT INTO template_narrative (name, initial_situation) "
                    "VALUES ('T', 'Start')"
                )
            ).lastrowid
            t_bg_id = session.execute(
                text(
                    "INSERT INTO template_narrative_background (background, template_narrative_id) "
                    "VALUES ('World', :tid)"
                ),
                {"tid": tid},
            ).lastrowid
            session.execute(
                text("UPDATE template_narrative SET initial_background_id = :bg WHERE id = :tid"),
                {"bg": t_bg_id, "tid": tid},
            )
            session.execute(
                text(
                    "INSERT INTO template_character (name, background_description, initial_status, template_narrative_id) "
                    "VALUES ('Mira', 'Legacy template char lore', 'Alert', :tid)"
                ),
                {"tid": tid},
            )

            sid = session.execute(
                text(
                    "INSERT INTO session_narrative (title, situation, template_narrative_id) "
                    "VALUES ('S', 'Start', :tid)"
                ),
                {"tid": tid},
            ).lastrowid
            s_bg_id = session.execute(
                text(
                    "INSERT INTO session_narrative_background (background, session_narrative_id) "
                    "VALUES ('World', :sid)"
                ),
                {"sid": sid},
            ).lastrowid
            session.execute(
                text("UPDATE session_narrative SET background_id = :bg WHERE id = :sid"),
                {"bg": s_bg_id, "sid": sid},
            )
            cid = session.execute(
                text(
                    "INSERT INTO session_character (name, background_description, status, session_narrative_id) "
                    "VALUES ('Mira', 'Legacy session char lore', 'Alert', :sid)"
                ),
                {"sid": sid},
            ).lastrowid
            turn_id = session.execute(
                text(
                    "INSERT INTO session_turn (turn_index, user_input, session_narrative_id, background_id) "
                    "VALUES (0, 'Hello', :sid, :bg)"
                ),
                {"sid": sid, "bg": s_bg_id},
            ).lastrowid
            session.execute(
                text(
                    "INSERT INTO session_dialogue (content, position, kind, speaker_id, session_turn_id) "
                    "VALUES ('Narration line', 0, 'Narration', NULL, :turn_id)"
                ),
                {"turn_id": turn_id},
            )
            session.execute(
                text(
                    "INSERT INTO session_dialogue (content, position, kind, speaker_id, session_turn_id) "
                    "VALUES ('Spoken line', 1, 'Dialogue', :cid, :turn_id)"
                ),
                {"cid": cid, "turn_id": turn_id},
            )

        database.migrate()

        with database.session() as session:
            tc = session.query(TemplateCharacter).one()
            sc = session.query(SessionCharacter).one()
            dialogues = session.query(SessionDialogue).order_by(SessionDialogue.position).all()
            assert tc.initial_background is not None
            assert tc.initial_background.background == "Legacy template char lore"
            assert sc.background is not None
            assert sc.background.background == "Legacy session char lore"
            assert dialogues[0].speaker_background_id is None
            assert dialogues[1].speaker_background_id == sc.background_id

        with database.engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            conn.exec_driver_sql("PRAGMA foreign_keys=OFF")
            try:
                alembic_cfg.attributes["connection"] = conn
                command.downgrade(alembic_cfg, "f2a3b4c5d6e7")
            finally:
                conn.exec_driver_sql("PRAGMA foreign_keys=ON")

        with database.session() as session:
            tc_desc = session.execute(text("SELECT background_description FROM template_character")).scalar_one()
            sc_desc = session.execute(text("SELECT background_description FROM session_character")).scalar_one()
            assert tc_desc == "Legacy template char lore"
            assert sc_desc == "Legacy session char lore"
    finally:
        database.close()
