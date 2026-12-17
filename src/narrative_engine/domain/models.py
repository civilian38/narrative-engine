from typing import List
from enum import Enum

from sqlalchemy import JSON, String, Text, ForeignKey, Integer, UniqueConstraint, CheckConstraint, ForeignKeyConstraint
from sqlalchemy import select
from sqlalchemy import Enum as SQLEnum
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    relationship
)

from narrative_engine.config import (
    MAX_BACKDROP_LENGTH,
    MAX_CHARACTER_STATUS_LENGTH,
    MAX_EMOTION_LENGTH,
    MAX_MEMORY_LENGTH,
    MAX_OPINION_LENGTH,
    MAX_TURN_EVENT_SUMMARY_LENGTH,
    MAX_WORLD_SITUATION_LENGTH,
    MAX_STORY_SUMMARY_BLOCK_LENGTH,
    MAX_MEMORY_SUMMARY_BLOCK_LENGTH
)


class Base(DeclarativeBase):
    pass


class TemplateNarrative(Base):
    __tablename__ = "template_narrative"

    __table_args__ = (
        CheckConstraint(
            f"length(initial_situation) <= {MAX_WORLD_SITUATION_LENGTH}",
            name="ck_template_narrative_initial_situation_length",
        ),
    )

    id: Mapped[int] = mapped_column(
        primary_key=True
    )

    name: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    template_description: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    world_description: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    initial_situation: Mapped[str] = mapped_column(
        String(MAX_WORLD_SITUATION_LENGTH),
        nullable=False
    )

    available_backdrops: Mapped[list[str]] = mapped_column(
        JSON,
        nullable=False,
        default=list,
        server_default="[]",
    )

    template_characters: Mapped[List["TemplateCharacter"]] = relationship(
        back_populates="template_narrative",
        cascade="all, delete-orphan",
        passive_deletes=True
    )

    session_narratives: Mapped[List["SessionNarrative"]] = relationship(
        back_populates="template_narrative",
        passive_deletes=True,
    )


class TemplateCharacter(Base):
    __tablename__ = "template_character"

    __table_args__ = (
        CheckConstraint(
            f"length(initial_status) <= {MAX_CHARACTER_STATUS_LENGTH}",
            name="ck_template_character_initial_status_length",
        ),
    )

    id: Mapped[int] = mapped_column(
        primary_key=True
    )

    name: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    background_description: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    initial_status: Mapped[str] = mapped_column(
        String(MAX_CHARACTER_STATUS_LENGTH),
        nullable=False
    )

    available_emotions: Mapped[list[str]] = mapped_column(
        JSON,
        nullable=False,
        default=list,
        server_default="[]",
    )

    template_narrative_id: Mapped[int] = mapped_column(
        ForeignKey('template_narrative.id', ondelete='CASCADE'),
        nullable=False
    )

    template_narrative: Mapped["TemplateNarrative"] = relationship(
        back_populates='template_characters'
    )


class SessionNarrative(Base):
    __tablename__ = "session_narrative"

    __table_args__ = (
        CheckConstraint(
            f"length(situation) <= {MAX_WORLD_SITUATION_LENGTH}",
            name="ck_session_narrative_situation_length",
        ),
        CheckConstraint(
            "story_cutoff_index >= 0",
            name="ck_session_narrative_story_cutoff_index",
        ),
        CheckConstraint(
            f"pre_cutoff_story_summary IS NULL OR length(pre_cutoff_story_summary) <= {MAX_STORY_SUMMARY_BLOCK_LENGTH}",
            name="ck_session_narrative_pre_cutoff_story_summary_length",
        ),
        CheckConstraint(
            f"current_backdrop IS NULL OR length(current_backdrop) <= {MAX_BACKDROP_LENGTH}",
            name="ck_session_narrative_current_backdrop_length",
        ),
    )

    id: Mapped[int] = mapped_column(
        primary_key=True
    )

    title: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    world_description: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    situation: Mapped[str] = mapped_column(
        String(MAX_WORLD_SITUATION_LENGTH),
        nullable=False
    )

    user_note: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    available_backdrops: Mapped[list[str]] = mapped_column(
        JSON,
        nullable=False,
        default=list,
        server_default="[]",
    )

    current_backdrop: Mapped[str | None] = mapped_column(
        String(MAX_BACKDROP_LENGTH),
        nullable=True,
        default=None,
    )

    story_cutoff_index: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default="0",
    )

    pre_cutoff_story_summary: Mapped[str | None] = mapped_column(
        String(MAX_STORY_SUMMARY_BLOCK_LENGTH),
        nullable=True
    )

    template_narrative_id: Mapped[int | None] = mapped_column(
        ForeignKey(
            "template_narrative.id",
            ondelete="SET NULL",
        ),
        nullable=True,
    )

    template_narrative: Mapped["TemplateNarrative | None"] = relationship(
        back_populates="session_narratives",
    )

    session_characters: Mapped[List["SessionCharacter"]] = relationship(
        back_populates="session_narrative",
        cascade="all, delete-orphan",
        passive_deletes=True
    )

    session_character_opinions: Mapped[List["SessionCharacterOpinion"]] = relationship(
        back_populates="session_narrative",
        cascade="all, delete-orphan",
        passive_deletes=True
    )

    session_turns: Mapped[List["SessionTurn"]] = relationship(
        back_populates="session_narrative",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="SessionTurn.turn_index"
    )


class SessionCharacter(Base):
    __tablename__ = "session_character"

    __table_args__ = (
        UniqueConstraint(
            "session_narrative_id",
            "id",
            name="uq_session_character_narrative_id"
        ),
        CheckConstraint(
            f"length(status) <= {MAX_CHARACTER_STATUS_LENGTH}",
            name="ck_session_character_status_length",
        ),
        CheckConstraint(
            "memory_cutoff_index >= 0",
            name="ck_session_character_memory_cutoff_index",
        ),
        CheckConstraint(
            f"pre_cutoff_memory_summary IS NULL OR length(pre_cutoff_memory_summary) <= {MAX_MEMORY_SUMMARY_BLOCK_LENGTH}",
            name="ck_session_character_pre_cutoff_memory_summary_length",
        ),
        CheckConstraint(
            f"current_emotion IS NULL OR length(current_emotion) <= {MAX_EMOTION_LENGTH}",
            name="ck_session_character_current_emotion_length",
        ),
    )

    id: Mapped[int] = mapped_column(
        primary_key=True
    )

    name: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    background_description: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    status: Mapped[str] = mapped_column(
        String(MAX_CHARACTER_STATUS_LENGTH),
        nullable=False
    )

    available_emotions: Mapped[list[str]] = mapped_column(
        JSON,
        nullable=False,
        default=list,
        server_default="[]",
    )

    current_emotion: Mapped[str | None] = mapped_column(
        String(MAX_EMOTION_LENGTH),
        nullable=True,
        default=None,
    )

    memory_cutoff_index: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default="0",
    )

    pre_cutoff_memory_summary: Mapped[str | None] = mapped_column(
        String(MAX_MEMORY_SUMMARY_BLOCK_LENGTH),
        nullable=True
    )

    session_narrative_id: Mapped[int] = mapped_column(
        ForeignKey('session_narrative.id', ondelete='CASCADE'),
        nullable=False
    )

    session_narrative: Mapped["SessionNarrative"] = relationship(
        back_populates='session_characters',
    )

    session_character_memories: Mapped[List["SessionCharacterMemory"]] = relationship(
        back_populates="session_character",
        order_by=lambda: (
            select(SessionTurn.turn_index)
            .where(SessionTurn.id == SessionCharacterMemory.session_turn_id)
            .scalar_subquery()
        )
    )

    opinions_to_others: Mapped[List["SessionCharacterOpinion"]] = relationship(
        back_populates="from_character",
        foreign_keys="SessionCharacterOpinion.from_character_id",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    opinions_from_others: Mapped[List["SessionCharacterOpinion"]] = relationship(
        back_populates="to_character",
        foreign_keys="SessionCharacterOpinion.to_character_id",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    # Deletion policy:
    # - A SessionCharacter must not be deleted while referenced by SessionDialogue.
    # - The database enforces this restriction through a deferred foreign key.
    # - Do not automatically delete dialogues or set their speaker_id to NULL.
    # - To remove a character referenced by existing dialogues, either remove
    #   the referencing story content explicitly or use a soft-delete strategy.
    # - Deleting the entire SessionNarrative is allowed and should cascade
    #   to its characters, turns, and dialogues.
    dialogues: Mapped[List["SessionDialogue"]] = relationship(
        back_populates="speaker",
        passive_deletes="all",
    )


class SessionCharacterMemory(Base):
    __tablename__ = "session_character_memory"

    __table_args__ = (
        UniqueConstraint(
            "session_character_id",
            "session_turn_id",
            name="uq_character_turn_pair"
        ),
        CheckConstraint(
            f"length(memory) <= {MAX_MEMORY_LENGTH}",
            name="ck_session_character_memory_length",
        ),
    )

    id: Mapped[int] = mapped_column(
        primary_key=True
    )

    memory: Mapped[str] = mapped_column(
        String(MAX_MEMORY_LENGTH),
        nullable=False
    )

    session_character_id: Mapped[int] = mapped_column(
        ForeignKey('session_character.id', ondelete='CASCADE'),
        nullable=False
    )

    session_character: Mapped["SessionCharacter"] = relationship(
        back_populates="session_character_memories"
    )

    session_turn_id: Mapped[int] = mapped_column(
        ForeignKey('session_turn.id', ondelete='CASCADE'),
        nullable=False
    )

    session_turn: Mapped["SessionTurn"] = relationship(
        back_populates="session_character_memories"
    )


class SessionCharacterOpinion(Base):
    __tablename__ = "session_character_opinion"

    __table_args__ = (
        UniqueConstraint(
            "from_character_id",
            "to_character_id",
            name="uq_session_character_opinion_pair"
        ),
        CheckConstraint(
            "from_character_id != to_character_id",
            name="ck_session_character_opinion_no_self"
        ),
        CheckConstraint(
            f"length(opinion) <= {MAX_OPINION_LENGTH}",
            name="ck_session_character_opinion_length",
        ),
        ForeignKeyConstraint(
            ["session_narrative_id", "from_character_id"],
            ["session_character.session_narrative_id",
             "session_character.id"],
            name="fk_opinion_from_character_session"
        ),
        ForeignKeyConstraint(
            ["session_narrative_id", "to_character_id"],
            ["session_character.session_narrative_id",
             "session_character.id"],
            name="fk_opinion_to_character_session"
        ),
    )

    id: Mapped[int] = mapped_column(
        primary_key=True
    )

    opinion: Mapped[str] = mapped_column(
        String(MAX_OPINION_LENGTH),
        nullable=False
    )

    session_narrative_id: Mapped[int] = mapped_column(
        ForeignKey('session_narrative.id', ondelete='CASCADE'),
        nullable=False
    )

    session_narrative: Mapped["SessionNarrative"] = relationship(
        back_populates="session_character_opinions",
    )

    from_character_id: Mapped[int] = mapped_column(
        ForeignKey('session_character.id', ondelete='CASCADE'),
        nullable=False
    )

    from_character: Mapped["SessionCharacter"] = relationship(
        back_populates="opinions_to_others",
        foreign_keys=[from_character_id],
    )

    to_character_id: Mapped[int] = mapped_column(
        ForeignKey('session_character.id', ondelete='CASCADE'),
        nullable=False
    )

    to_character: Mapped["SessionCharacter"] = relationship(
        back_populates="opinions_from_others",
        foreign_keys=[to_character_id],
    )


class SessionTurn(Base):
    __tablename__ = "session_turn"

    __table_args__ = (
        UniqueConstraint(
            "session_narrative_id",
            "turn_index",
            name="uq_session_turn_index",
        ),
        CheckConstraint(
            "turn_index >= 0",
            name="ck_session_turn_index",
        ),
        CheckConstraint(
            f"length(event_summary) <= {MAX_TURN_EVENT_SUMMARY_LENGTH}",
            name="ck_session_turn_event_summary_length",
        ),
        CheckConstraint(
            f"backdrop IS NULL OR length(backdrop) <= {MAX_BACKDROP_LENGTH}",
            name="ck_session_turn_backdrop_length",
        ),
    )

    id: Mapped[int] = mapped_column(
        primary_key=True
    )

    turn_index: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    user_input: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    event_summary: Mapped[str] = mapped_column(
        String(MAX_TURN_EVENT_SUMMARY_LENGTH),
        nullable=False,
        default="",
        server_default="",
    )

    backdrop: Mapped[str | None] = mapped_column(
        String(MAX_BACKDROP_LENGTH),
        nullable=True,
        default=None,
    )

    session_narrative_id: Mapped[int] = mapped_column(
        ForeignKey('session_narrative.id', ondelete='CASCADE'),
        nullable=False
    )

    session_narrative: Mapped["SessionNarrative"] = relationship(
        back_populates="session_turns",
    )

    session_character_memories: Mapped[List["SessionCharacterMemory"]] = relationship(
        back_populates="session_turn",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    session_dialogues: Mapped[List["SessionDialogue"]] = relationship(
        back_populates="session_turn",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="SessionDialogue.position"
    )


class DialogueType(str, Enum):
    Dialogue = "Dialogue"
    Narration = "Narration"


class SessionDialogue(Base):
    __tablename__ = "session_dialogue"

    __table_args__ = (
        UniqueConstraint(
            "session_turn_id",
            "position",
            name="uq_session_dialogue_position",
        ),
        CheckConstraint(
            "position >= 0",
            name="ck_session_dialogue_position",
        ),
        CheckConstraint(
            """
            (kind = 'Dialogue' AND speaker_id IS NOT NULL)
            OR
            (kind = 'Narration' AND speaker_id IS NULL)
            """,
            name="ck_session_dialogue_speaker",
        ),
        CheckConstraint(
            "kind != 'Narration' OR emotion IS NULL",
            name="ck_session_dialogue_emotion",
        ),
        CheckConstraint(
            f"emotion IS NULL OR length(emotion) <= {MAX_EMOTION_LENGTH}",
            name="ck_session_dialogue_emotion_length",
        ),
    )

    id: Mapped[int] = mapped_column(
        primary_key=True
    )

    content: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    position: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    kind: Mapped[DialogueType] = mapped_column(
        SQLEnum(DialogueType, validate_strings=True),
        nullable=False
    )

    emotion: Mapped[str | None] = mapped_column(
        String(MAX_EMOTION_LENGTH),
        nullable=True,
        default=None,
    )

    # Use a deferred NO ACTION foreign key instead of RESTRICT.
    #
    # This allows SQLite to evaluate referential integrity at transaction commit,
    # after cascading deletions have completed.
    #
    # Expected behavior:
    # - Deleting a character referenced by a dialogue must fail.
    # - Deleting a character with no referencing dialogues must succeed.
    # - Deleting an entire narrative session must remove its dialogues
    #   and characters through ON DELETE CASCADE.
    #
    # Foreign key enforcement must be enabled with PRAGMA foreign_keys=ON.
    speaker_id: Mapped[int | None] = mapped_column(
        ForeignKey(
            "session_character.id",
            ondelete="NO ACTION",
            deferrable=True,
            initially="DEFERRED",
        ),
        nullable=True,
    )

    speaker: Mapped["SessionCharacter | None"] = relationship(
        back_populates="dialogues",
    )

    session_turn_id: Mapped[int] = mapped_column(
        ForeignKey('session_turn.id', ondelete='CASCADE'),
        nullable=False
    )

    session_turn: Mapped["SessionTurn"] = relationship(
        back_populates="session_dialogues",
    )
