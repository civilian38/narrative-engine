"""Read-only query service for cloned session character backgrounds and transitions."""

from __future__ import annotations

from sqlalchemy import or_, select
from sqlalchemy.orm import selectinload

from narrative_engine.domain.database import Database
from narrative_engine.domain.models import (
    SessionCharacter,
    SessionCharacterBackground,
    SessionCharacterBackgroundTransition,
)
from narrative_engine.domain.schemas.session_character_background import (
    SessionCharacterBackgroundList,
    SessionCharacterBackgroundRetrieve,
    SessionCharacterBackgroundTransitionList,
    SessionCharacterBackgroundTransitionRetrieve,
)
from narrative_engine.exceptions import InvalidOperationError, ResourceNotFoundError


class SessionCharacterBackgroundService:
    """Read-only query service for cloned :class:`SessionCharacterBackground` snapshots."""

    def __init__(self, database: Database):
        """Initialize the service with a database manager.

        Args:
            database: Active :class:`Database` instance.
        """
        self.database = database

    def get(self, resource_id: int) -> SessionCharacterBackgroundRetrieve:
        """Fetch a session character background by ID with its transitions.

        Args:
            resource_id: Primary key of the ``SessionCharacterBackground``.

        Returns:
            The matching :class:`SessionCharacterBackgroundRetrieve` snapshot.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        with self.database.session() as session:
            bg_row = session.get(
                SessionCharacterBackground,
                resource_id,
                options=[
                    selectinload(SessionCharacterBackground.outgoing_transitions),
                    selectinload(SessionCharacterBackground.incoming_transitions),
                ],
            )
            if bg_row is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacterBackground",
                    resource_id=resource_id,
                )
            return SessionCharacterBackgroundRetrieve.model_validate(bg_row)

    def list(
        self,
        session_character_id: int | None = None,
        search_term: str | None = None,
    ) -> list[SessionCharacterBackgroundList]:
        """List session character backgrounds ordered by ID.

        Args:
            session_character_id: Optional parent ``SessionCharacter`` ID filter.
            search_term: Optional substring filter matched against ``name`` or ``background``.

        Returns:
            Ordered list of matching :class:`SessionCharacterBackgroundList` snapshots.
        """
        statement = select(SessionCharacterBackground)

        if session_character_id is not None:
            statement = statement.where(
                SessionCharacterBackground.session_character_id == session_character_id
            )

        if search_term and search_term.strip():
            term = search_term.strip()
            statement = statement.where(
                or_(
                    SessionCharacterBackground.name.contains(term),
                    SessionCharacterBackground.background.contains(term),
                )
            )

        statement = statement.order_by(SessionCharacterBackground.id)

        with self.database.session() as session:
            rows = session.scalars(statement).all()
            return [
                SessionCharacterBackgroundList.model_validate(row)
                for row in rows
            ]

    def get_transition(
        self,
        resource_id: int,
    ) -> SessionCharacterBackgroundTransitionRetrieve:
        """Fetch a session character background transition by ID.

        Args:
            resource_id: Primary key of the ``SessionCharacterBackgroundTransition``.

        Returns:
            The matching :class:`SessionCharacterBackgroundTransitionRetrieve` snapshot.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        with self.database.session() as session:
            tr_row = session.get(SessionCharacterBackgroundTransition, resource_id)
            if tr_row is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacterBackgroundTransition",
                    resource_id=resource_id,
                )
            return SessionCharacterBackgroundTransitionRetrieve.model_validate(tr_row)

    def list_transitions(
        self,
        session_character_id: int,
        from_background_id: int | None = None,
        to_background_id: int | None = None,
    ) -> list[SessionCharacterBackgroundTransitionList]:
        """List cloned background transitions for a session character ordered by ID.

        Args:
            session_character_id: Parent ``SessionCharacter`` ID.
            from_background_id: Optional source background ID filter.
            to_background_id: Optional destination background ID filter.

        Returns:
            Ordered list of matching :class:`SessionCharacterBackgroundTransitionList` snapshots.

        Raises:
            ResourceNotFoundError: If the character or a filtered background ID does not exist.
            InvalidOperationError: If a filtered background belongs to another character.
        """
        with self.database.session() as session:
            session_character = session.get(SessionCharacter, session_character_id)
            if session_character is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacter",
                    resource_id=session_character_id,
                )

            statement = select(SessionCharacterBackgroundTransition).where(
                SessionCharacterBackgroundTransition.session_character_id
                == session_character_id
            )

            if from_background_id is not None:
                from_bg = session.get(SessionCharacterBackground, from_background_id)
                if from_bg is None:
                    raise ResourceNotFoundError(
                        resource="SessionCharacterBackground",
                        resource_id=from_background_id,
                    )
                if from_bg.session_character_id != session_character_id:
                    raise InvalidOperationError(
                        "from_background_id does not belong to the specified SessionCharacter."
                    )
                statement = statement.where(
                    SessionCharacterBackgroundTransition.from_background_id
                    == from_background_id
                )

            if to_background_id is not None:
                to_bg = session.get(SessionCharacterBackground, to_background_id)
                if to_bg is None:
                    raise ResourceNotFoundError(
                        resource="SessionCharacterBackground",
                        resource_id=to_background_id,
                    )
                if to_bg.session_character_id != session_character_id:
                    raise InvalidOperationError(
                        "to_background_id does not belong to the specified SessionCharacter."
                    )
                statement = statement.where(
                    SessionCharacterBackgroundTransition.to_background_id
                    == to_background_id
                )

            statement = statement.order_by(SessionCharacterBackgroundTransition.id)
            rows = session.scalars(statement).all()
            return [
                SessionCharacterBackgroundTransitionList.model_validate(row)
                for row in rows
            ]
