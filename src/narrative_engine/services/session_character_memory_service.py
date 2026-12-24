"""CRUD service for per-turn session character memories."""

from sqlalchemy import select

from narrative_engine.domain.database import Database
from narrative_engine.domain.models import (
    SessionCharacter,
    SessionCharacterMemory,
    SessionTurn,
)
from narrative_engine.domain.schemas.session_character_memory import (
    SessionCharacterMemoryCreate,
    SessionCharacterMemoryList,
    SessionCharacterMemoryRetrieve,
    SessionCharacterMemoryUpdate,
)
from narrative_engine.exceptions import (
    InvalidOperationError,
    ResourceNotFoundError,
)


class SessionCharacterMemoryService:
    """CRUD service for :class:`SessionCharacterMemory` records."""

    def __init__(self, database: Database):
        """Initialize the service with a database manager.

        Args:
            database: Active :class:`Database` instance.
        """
        self.database = database

    def create(
        self,
        session_character_id: int,
        session_turn_id: int,
        memory: str,
    ) -> SessionCharacterMemoryRetrieve:
        """Create a unique memory entry for a ``(session_character, session_turn)`` pair.

        Args:
            session_character_id: Owning ``SessionCharacter`` ID.
            session_turn_id: Referenced ``SessionTurn`` ID in the same session.
            memory: Character memory text (1-500 chars).

        Returns:
            The created :class:`SessionCharacterMemoryRetrieve` record.

        Raises:
            ResourceNotFoundError: If the character or turn does not exist.
            InvalidOperationError: On cross-session reference or duplicate ``(character, turn)`` pair.
            pydantic.ValidationError: If input fields fail validation.
        """
        data = SessionCharacterMemoryCreate(
            session_character_id=session_character_id,
            session_turn_id=session_turn_id,
            memory=memory,
        )

        with self.database.session() as session:
            session_character = session.get(SessionCharacter, data.session_character_id)
            if session_character is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacter",
                    resource_id=data.session_character_id,
                )

            session_turn = session.get(SessionTurn, data.session_turn_id)
            if session_turn is None:
                raise ResourceNotFoundError(
                    resource="SessionTurn",
                    resource_id=data.session_turn_id,
                )

            if session_character.session_narrative_id != session_turn.session_narrative_id:
                raise InvalidOperationError(
                    "SessionCharacter and SessionTurn must belong to the same "
                    "SessionNarrative"
                )

            existing = session.scalar(
                select(SessionCharacterMemory).where(
                    SessionCharacterMemory.session_character_id
                    == data.session_character_id,
                    SessionCharacterMemory.session_turn_id == data.session_turn_id,
                )
            )
            if existing is not None:
                raise InvalidOperationError(
                    "A memory already exists for this character and turn"
                )

            memory_record = SessionCharacterMemory(**data.model_dump())
            session.add(memory_record)
            session.flush()
            return SessionCharacterMemoryRetrieve.model_validate(memory_record)

    def get(self, resource_id: int) -> SessionCharacterMemoryRetrieve:
        """Fetch a character memory by ID.

        Args:
            resource_id: Primary key of the ``SessionCharacterMemory``.

        Returns:
            The matching :class:`SessionCharacterMemoryRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        with self.database.session() as session:
            memory_record = session.get(SessionCharacterMemory, resource_id)
            if memory_record is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacterMemory",
                    resource_id=resource_id,
                )
            return SessionCharacterMemoryRetrieve.model_validate(memory_record)

    def list_for_session_character(
        self,
        session_character_id: int,
    ) -> list[SessionCharacterMemoryList]:
        """List memories for a session character ordered by turn index.

        Args:
            session_character_id: Primary key of the ``SessionCharacter``.

        Returns:
            Ordered list of :class:`SessionCharacterMemoryList` records.

        Raises:
            ResourceNotFoundError: If ``session_character_id`` does not exist.
        """
        with self.database.session() as session:
            session_character = session.get(SessionCharacter, session_character_id)
            if session_character is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacter",
                    resource_id=session_character_id,
                )

            memory_records = session.scalars(
                select(SessionCharacterMemory)
                .join(SessionTurn, SessionCharacterMemory.session_turn_id == SessionTurn.id)
                .where(SessionCharacterMemory.session_character_id == session_character_id)
                .order_by(SessionTurn.turn_index, SessionTurn.id)
            ).all()
            return [
                SessionCharacterMemoryList.model_validate(memory_record)
                for memory_record in memory_records
            ]

    def list_for_session_turn(
        self,
        session_turn_id: int,
    ) -> list[SessionCharacterMemoryList]:
        """List character memories recorded for a specific session turn.

        Args:
            session_turn_id: Primary key of the ``SessionTurn``.

        Returns:
            Ordered list of :class:`SessionCharacterMemoryList` records.

        Raises:
            ResourceNotFoundError: If ``session_turn_id`` does not exist.
        """
        with self.database.session() as session:
            session_turn = session.get(SessionTurn, session_turn_id)
            if session_turn is None:
                raise ResourceNotFoundError(
                    resource="SessionTurn",
                    resource_id=session_turn_id,
                )

            memory_records = session.scalars(
                select(SessionCharacterMemory)
                .where(SessionCharacterMemory.session_turn_id == session_turn_id)
                .order_by(
                    SessionCharacterMemory.session_character_id,
                    SessionCharacterMemory.id,
                )
            ).all()
            return [
                SessionCharacterMemoryList.model_validate(memory_record)
                for memory_record in memory_records
            ]

    def update(
        self,
        resource_id: int,
        **kwargs,
    ) -> SessionCharacterMemoryRetrieve:
        """Partially update a character memory.

        Args:
            resource_id: Primary key of the ``SessionCharacterMemory`` to update.
            **kwargs: Fields accepted by :class:`SessionCharacterMemoryUpdate`.

        Returns:
            The updated :class:`SessionCharacterMemoryRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            pydantic.ValidationError: On unknown keys or invalid values.
        """
        data = SessionCharacterMemoryUpdate(**kwargs)
        update_data = data.model_dump(exclude_unset=True)

        with self.database.session() as session:
            memory_record = session.get(SessionCharacterMemory, resource_id)
            if memory_record is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacterMemory",
                    resource_id=resource_id,
                )
            for field, value in update_data.items():
                setattr(memory_record, field, value)
            session.flush()
            return SessionCharacterMemoryRetrieve.model_validate(memory_record)

    def delete(self, resource_id: int) -> None:
        """Delete a character memory by ID.

        Args:
            resource_id: Primary key of the ``SessionCharacterMemory`` to delete.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        with self.database.session() as session:
            memory_record = session.get(SessionCharacterMemory, resource_id)
            if memory_record is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacterMemory",
                    resource_id=resource_id,
                )
            session.delete(memory_record)
