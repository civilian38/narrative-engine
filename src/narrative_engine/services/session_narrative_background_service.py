"""Read-only query service for cloned session narrative backgrounds and transitions."""

from __future__ import annotations

from sqlalchemy import or_, select
from sqlalchemy.orm import selectinload

from narrative_engine.domain.database import Database
from narrative_engine.domain.models import (
    SessionNarrative,
    SessionNarrativeBackground,
    SessionNarrativeBackgroundTransition,
)
from narrative_engine.domain.schemas.session_narrative_background import (
    SessionNarrativeBackgroundList,
    SessionNarrativeBackgroundRetrieve,
    SessionNarrativeBackgroundTransitionList,
    SessionNarrativeBackgroundTransitionRetrieve,
)
from narrative_engine.exceptions import InvalidOperationError, ResourceNotFoundError


class SessionNarrativeBackgroundService:
    """Read-only query service for cloned :class:`SessionNarrativeBackground` snapshots."""

    def __init__(self, database: Database):
        """Initialize the service with a database manager.

        Args:
            database: Active :class:`Database` instance.
        """
        self.database = database

    def get(self, resource_id: int) -> SessionNarrativeBackgroundRetrieve:
        """Fetch a session narrative background by ID with its transitions.

        Args:
            resource_id: Primary key of the ``SessionNarrativeBackground``.

        Returns:
            The matching :class:`SessionNarrativeBackgroundRetrieve` snapshot.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        with self.database.session() as session:
            bg_row = session.get(
                SessionNarrativeBackground,
                resource_id,
                options=[
                    selectinload(SessionNarrativeBackground.outgoing_transitions),
                    selectinload(SessionNarrativeBackground.incoming_transitions),
                ],
            )
            if bg_row is None:
                raise ResourceNotFoundError(
                    resource="SessionNarrativeBackground",
                    resource_id=resource_id,
                )
            return SessionNarrativeBackgroundRetrieve.model_validate(bg_row)

    def list(
        self,
        session_narrative_id: int | None = None,
        search_term: str | None = None,
    ) -> list[SessionNarrativeBackgroundList]:
        """List session narrative backgrounds ordered by ID.

        Args:
            session_narrative_id: Optional parent ``SessionNarrative`` ID filter.
            search_term: Optional substring filter matched against ``name`` or ``background``.

        Returns:
            Ordered list of matching :class:`SessionNarrativeBackgroundList` snapshots.
        """
        statement = select(SessionNarrativeBackground)

        if session_narrative_id is not None:
            statement = statement.where(
                SessionNarrativeBackground.session_narrative_id == session_narrative_id
            )

        if search_term and search_term.strip():
            term = search_term.strip()
            statement = statement.where(
                or_(
                    SessionNarrativeBackground.name.contains(term),
                    SessionNarrativeBackground.background.contains(term),
                )
            )

        statement = statement.order_by(SessionNarrativeBackground.id)

        with self.database.session() as session:
            rows = session.scalars(statement).all()
            return [
                SessionNarrativeBackgroundList.model_validate(row)
                for row in rows
            ]

    def get_transition(
        self,
        resource_id: int,
    ) -> SessionNarrativeBackgroundTransitionRetrieve:
        """Fetch a session narrative background transition by ID.

        Args:
            resource_id: Primary key of the ``SessionNarrativeBackgroundTransition``.

        Returns:
            The matching :class:`SessionNarrativeBackgroundTransitionRetrieve` snapshot.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        with self.database.session() as session:
            tr_row = session.get(SessionNarrativeBackgroundTransition, resource_id)
            if tr_row is None:
                raise ResourceNotFoundError(
                    resource="SessionNarrativeBackgroundTransition",
                    resource_id=resource_id,
                )
            return SessionNarrativeBackgroundTransitionRetrieve.model_validate(tr_row)

    def list_transitions(
        self,
        session_narrative_id: int,
        from_background_id: int | None = None,
        to_background_id: int | None = None,
    ) -> list[SessionNarrativeBackgroundTransitionList]:
        """List cloned transitions in a session narrative ordered by ID.

        Args:
            session_narrative_id: Parent ``SessionNarrative`` ID.
            from_background_id: Optional source background ID filter.
            to_background_id: Optional destination background ID filter.

        Returns:
            Ordered list of matching :class:`SessionNarrativeBackgroundTransitionList` snapshots.

        Raises:
            ResourceNotFoundError: If the session or a filtered background ID does not exist.
            InvalidOperationError: If a filtered background belongs to another session.
        """
        with self.database.session() as session:
            session_narrative = session.get(SessionNarrative, session_narrative_id)
            if session_narrative is None:
                raise ResourceNotFoundError(
                    resource="SessionNarrative",
                    resource_id=session_narrative_id,
                )

            statement = select(SessionNarrativeBackgroundTransition).where(
                SessionNarrativeBackgroundTransition.session_narrative_id
                == session_narrative_id
            )

            if from_background_id is not None:
                from_bg = session.get(SessionNarrativeBackground, from_background_id)
                if from_bg is None:
                    raise ResourceNotFoundError(
                        resource="SessionNarrativeBackground",
                        resource_id=from_background_id,
                    )
                if from_bg.session_narrative_id != session_narrative_id:
                    raise InvalidOperationError(
                        "from_background_id does not belong to the specified SessionNarrative."
                    )
                statement = statement.where(
                    SessionNarrativeBackgroundTransition.from_background_id
                    == from_background_id
                )

            if to_background_id is not None:
                to_bg = session.get(SessionNarrativeBackground, to_background_id)
                if to_bg is None:
                    raise ResourceNotFoundError(
                        resource="SessionNarrativeBackground",
                        resource_id=to_background_id,
                    )
                if to_bg.session_narrative_id != session_narrative_id:
                    raise InvalidOperationError(
                        "to_background_id does not belong to the specified SessionNarrative."
                    )
                statement = statement.where(
                    SessionNarrativeBackgroundTransition.to_background_id
                    == to_background_id
                )

            statement = statement.order_by(SessionNarrativeBackgroundTransition.id)
            rows = session.scalars(statement).all()
            return [
                SessionNarrativeBackgroundTransitionList.model_validate(row)
                for row in rows
            ]
