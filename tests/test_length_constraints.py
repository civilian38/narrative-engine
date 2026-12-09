from pathlib import Path
import re

from alembic import command
from alembic.config import Config
from pydantic import ValidationError
import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from narrative_engine.config import (
    MAX_CHARACTER_STATUS_LENGTH,
    MAX_MEMORY_LENGTH,
    MAX_OPINION_LENGTH,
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
    CharacterUpdateResponse,
    OpinionAlter,
    StoryCreationResponse,
)


def test_crud_length_constraints_for_situation_status_opinion_and_memory(engine):
    # TemplateNarrative.initial_situation (max 1000)
    template = engine.create_template_narrative(
        "World",
        "Description",
        "s" * MAX_WORLD_SITUATION_LENGTH,
    )
    assert len(template.initial_situation) == MAX_WORLD_SITUATION_LENGTH

    with pytest.raises(ValidationError):
        engine.create_template_narrative(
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
    template_char = engine.create_template_character(
        template.id,
        "Mira",
        "Cartographer",
        "c" * MAX_CHARACTER_STATUS_LENGTH,
    )
    assert len(template_char.initial_status) == MAX_CHARACTER_STATUS_LENGTH

    with pytest.raises(ValidationError):
        engine.create_template_character(
            template.id,
            "Too Long",
            "Desc",
            "c" * (MAX_CHARACTER_STATUS_LENGTH + 1),
        )
    with pytest.raises(ValidationError):
        engine.update_template_character(
            template_char.id,
            initial_status="c" * (MAX_CHARACTER_STATUS_LENGTH + 1),
        )

    # SessionNarrative.situation (max 1000)
    story = engine.create_session_narrative(template.id)
    assert len(story.situation) == MAX_WORLD_SITUATION_LENGTH
    with pytest.raises(ValidationError):
        engine.update_session_narrative(
            story.id,
            situation="s" * (MAX_WORLD_SITUATION_LENGTH + 1),
        )

    # SessionCharacter.status (max 500)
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

    # SessionCharacterMemory.memory (1 to 300)
    turn = engine.create_session_turn(story.id, "Look around", [])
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
    # Output schema descriptions must be English-only.
    for schema_cls in (StoryCreationResponse, CharacterUpdateResponse):
        schema_text = str(schema_cls.model_json_schema())
        assert re.search(r"[\uAC00-\uD7A3]", schema_text) is None

    # StoryCreationResponse.new_world_situation boundary
    valid_story = StoryCreationResponse.model_validate(
        {
            "contents": [{"kind": "Narration", "content": "A bell tolls."}],
            "new_world_situation": "w" * MAX_WORLD_SITUATION_LENGTH,
            "involved_character_ids": [1],
        },
        context={"allowed_ids": {1}},
    )
    assert len(valid_story.new_world_situation) == MAX_WORLD_SITUATION_LENGTH

    with pytest.raises(ValidationError, match="new_world_situation"):
        StoryCreationResponse.model_validate(
            {
                "contents": [{"kind": "Narration", "content": "A bell tolls."}],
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


def test_sqlite_check_constraints_enforce_text_lengths(engine):
    template = engine.create_template_narrative("World", "Desc", "Start")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Scout", "Calm")
    bob = engine.create_session_character(story.id, "Bob", "Guard", "Calm")
    turn = engine.create_session_turn(story.id, "Move", [])

    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                TemplateNarrative(
                    name="BadTemplate",
                    world_description="Desc",
                    initial_situation="x" * (MAX_WORLD_SITUATION_LENGTH + 1),
                )
            )

    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                TemplateCharacter(
                    name="BadChar",
                    background_description="Desc",
                    initial_status="x" * (MAX_CHARACTER_STATUS_LENGTH + 1),
                    template_narrative_id=template.id,
                )
            )

    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                SessionNarrative(
                    title="BadSession",
                    world_description="Desc",
                    situation="x" * (MAX_WORLD_SITUATION_LENGTH + 1),
                )
            )

    with pytest.raises(IntegrityError):
        with engine.database.session() as session:
            session.add(
                SessionCharacter(
                    name="BadSessionChar",
                    background_description="Desc",
                    status="x" * (MAX_CHARACTER_STATUS_LENGTH + 1),
                    session_narrative_id=story.id,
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

        # 2. Populate every table with related rows.
        with database.session() as session:
            template = TemplateNarrative(
                name="Harbor",
                world_description="Old port",
                initial_situation="Foggy night",
            )
            session.add(template)
            session.flush()

            session.add(
                TemplateCharacter(
                    name="Mira",
                    background_description="Cartographer",
                    initial_status="Alert",
                    template_narrative_id=template.id,
                )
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
                    "template_narrative_id": template.id,
                },
            ).lastrowid

            alice = SessionCharacter(
                name="Alice",
                background_description="Scout",
                status="Calm",
                session_narrative_id=story_id,
            )
            bob = SessionCharacter(
                name="Bob",
                background_description="Guard",
                status="Watchful",
                session_narrative_id=story_id,
            )
            session.add_all([alice, bob])
            session.flush()

            session.add(
                SessionCharacterOpinion(
                    opinion="Trustworthy",
                    session_narrative_id=story_id,
                    from_character_id=alice.id,
                    to_character_id=bob.id,
                )
            )
            turn = SessionTurn(
                turn_index=0,
                user_input="Begin",
                session_narrative_id=story_id,
            )
            session.add(turn)
            session.flush()

            session.add(
                SessionDialogue(
                    content="Hello",
                    position=0,
                    kind=DialogueType.Dialogue,
                    speaker_id=alice.id,
                    session_turn_id=turn.id,
                )
            )
            session.add(
                SessionCharacterMemory(
                    memory="Met Bob at the pier.",
                    session_character_id=alice.id,
                    session_turn_id=turn.id,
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

            # Confirm user_note column was added with NULL default and accepts Text.
            migrated_story = session.query(SessionNarrative).one()
            assert migrated_story.user_note is None
            migrated_story.user_note = "Keep the tone tense and atmospheric."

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
