import logging

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from narrative_engine.domain.database import Database
from narrative_engine.domain.models import SessionCharacter, SessionNarrative, SessionDialogue
from narrative_engine.domain.schemas.session_character import (
    SessionCharacterCreate,
    SessionCharacterList,
    SessionCharacterMemoryCompactionUpdate,
    SessionCharacterRetrieve,
    SessionCharacterUpdate,
)
from narrative_engine.exceptions import ResourceNotFoundError, InvalidOperationError


logger = logging.getLogger(__name__)


class SessionCharacterService:
    """CRUD and memory-compaction service for :class:`SessionCharacter` records."""

    def __init__(self, database: Database):
        """Initialize the service with a database manager.

        Args:
            database: Active :class:`Database` instance.
        """
        self.database = database

    def create(
        self,
        session_narrative_id: int,
        name: str,
        background_description: str,
        status: str,
        available_emotions: list[str] | None = None,
        current_emotion: str | None = None,
    ) -> SessionCharacterRetrieve:
        """Add a character to an existing session narrative.

        Args:
            session_narrative_id: Parent ``SessionNarrative`` ID.
            name: Character name (1-100 chars).
            background_description: Character backstory and traits.
            status: Current character state (<=500 chars).
            available_emotions: Optional list of allowed character emotion/expression markers (each <=30 chars).
            current_emotion: Optional initial emotion/expression marker (<=30 chars).
        """
        data = SessionCharacterCreate(
            session_narrative_id=session_narrative_id,
            name=name,
            background_description=background_description,
            status=status,
            available_emotions=(
                [] if available_emotions is None else list(available_emotions)
            ),
            current_emotion=current_emotion,
        )

        session_character = SessionCharacter(**data.model_dump())

        with self.database.session() as session:
            if session.get(SessionNarrative, session_narrative_id) is None:
                raise ResourceNotFoundError(
                    resource="SessionNarrative",
                    resource_id=session_narrative_id,
                )
            session.add(session_character)
            session.flush()

            result = SessionCharacterRetrieve.model_validate(
                session_character
            )

        return result

    def get(self, resource_id: int) -> SessionCharacterRetrieve:
        """Fetch a session character by ID with outgoing and incoming opinions.

        Args:
            resource_id: Primary key of the ``SessionCharacter``.
        """
        with self.database.session() as session:
            session_character = session.get(
                SessionCharacter,
                resource_id,
                options=[
                    selectinload(SessionCharacter.opinions_to_others),
                    selectinload(SessionCharacter.opinions_from_others)
                ],
            )

            if session_character is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacter",
                    resource_id=resource_id
                )

            return SessionCharacterRetrieve.model_validate(
                session_character
            )

    def list(
        self,
        search_term: str | None = None,
        session_narrative_id: int | None = None
    ) -> list[SessionCharacterList]:
        """List session characters ordered by ID.

        Args:
            search_term: Optional substring filter matched against ``name``.
            session_narrative_id: Optional ``SessionNarrative`` ID filter.
        """
        statement = select(SessionCharacter)
        if session_narrative_id is not None:
            statement = statement.where(
                SessionCharacter.session_narrative_id == session_narrative_id
            )

        if search_term and search_term.strip():
            statement = statement.where(
                SessionCharacter.name.contains(
                    search_term.strip()
                )
            )

        statement = statement.order_by(SessionCharacter.id)

        with self.database.session() as session:
            session_characters = session.scalars(statement).all()

            return [
                SessionCharacterList.model_validate(session_character)
                for session_character in session_characters
            ]

    def update(
        self,
        resource_id: int,
        **kwargs
    ) -> SessionCharacterRetrieve:
        """Partially update a session character.

        Args:
            resource_id: Primary key of the ``SessionCharacter`` to update.
            **kwargs: Fields accepted by :class:`SessionCharacterUpdate`.
        """
        data = SessionCharacterUpdate(**kwargs)
        update_data = data.model_dump(exclude_unset=True)

        with self.database.session() as session:
            session_character = session.get(
                SessionCharacter,
                resource_id,
                options=[
                    selectinload(SessionCharacter.opinions_to_others),
                    selectinload(SessionCharacter.opinions_from_others)
                ],
            )

            if session_character is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacter",
                    resource_id=resource_id
                )

            for field, value in update_data.items():
                setattr(session_character, field, value)

            session.flush()

            return SessionCharacterRetrieve.model_validate(
                session_character
            )

    def update_memory_compaction(
        self,
        resource_id: int,
        memory_cutoff_index: int,
        pre_cutoff_memory_summary: str | None,
    ) -> SessionCharacterRetrieve:
        """Atomically update ``memory_cutoff_index`` and ``pre_cutoff_memory_summary``.

        Not editable via :meth:`update`. Changing ``memory_cutoff_index`` emits a
        warning log because misalignment with verbatim memories can degrade LLM output.

        Args:
            resource_id: Primary key of the ``SessionCharacter`` to update.
            memory_cutoff_index: Non-negative compaction boundary turn index.
            pre_cutoff_memory_summary: Consolidated memory summary before the cutoff, or ``None``.
        """
        data = SessionCharacterMemoryCompactionUpdate(
            memory_cutoff_index=memory_cutoff_index,
            pre_cutoff_memory_summary=pre_cutoff_memory_summary,
        )

        with self.database.session() as session:
            session_character = session.get(
                SessionCharacter,
                resource_id,
                options=[
                    selectinload(SessionCharacter.opinions_to_others),
                    selectinload(SessionCharacter.opinions_from_others),
                ],
            )

            if session_character is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacter",
                    resource_id=resource_id,
                )

            previous_cutoff = session_character.memory_cutoff_index
            session_character.memory_cutoff_index = data.memory_cutoff_index
            session_character.pre_cutoff_memory_summary = data.pre_cutoff_memory_summary

            session.flush()

            if previous_cutoff != data.memory_cutoff_index:
                logger.warning(
                    "SessionCharacter %s memory_cutoff_index changed (%s -> %s). "
                    "Arbitrarily modifying memory_cutoff_index may desynchronize "
                    "pre_cutoff_memory_summary from character memories and degrade LLM response quality.",
                    resource_id,
                    previous_cutoff,
                    data.memory_cutoff_index,
                )

            return SessionCharacterRetrieve.model_validate(
                session_character
            )

    def delete(self, resource_id: int) -> None:
        """Delete a session character if no dialogue references it as speaker.

        Args:
            resource_id: Primary key of the ``SessionCharacter`` to delete.
        """
        with self.database.session() as session:
            session_character = session.get(SessionCharacter, resource_id)

            if session_character is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacter",
                    resource_id=resource_id
                )

            # Reject before scheduling any deletion; preserve all story history.
            # The deferred FK remains the database-level integrity safeguard.
            referenced = session.scalar(
                select(SessionDialogue.id)
                .where(SessionDialogue.speaker_id == resource_id)
                .limit(1)
            )
            if referenced is not None:
                raise InvalidOperationError(
                    f"Session character {resource_id} cannot be deleted because a dialogue references it."
                )
            session.delete(session_character)
