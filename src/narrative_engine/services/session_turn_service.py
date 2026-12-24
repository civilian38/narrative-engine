"""CRUD service for story turns within a session narrative."""

from sqlalchemy import select, func
from sqlalchemy.orm import joinedload, selectinload

from narrative_engine.domain.database import Database
from narrative_engine.domain.models import (
    DialogueType,
    SessionCharacter,
    SessionDialogue,
    SessionNarrative,
    SessionNarrativeBackground,
    SessionTurn,
)
from narrative_engine.domain.schemas.session_turn import (
    SessionTurnCreate,
    SessionTurnRetrieve,
    SessionTurnList,
    SessionTurnUpdate,
)
from narrative_engine.exceptions import InvalidOperationError, ResourceNotFoundError

class SessionTurnService:
    """CRUD service for :class:`SessionTurn` records."""

    def __init__(self, database: Database):
        """Initialize the service with a database manager.

        Args:
            database: Active :class:`Database` instance.
        """
        self.database = database

    def create(
        self,
        session_narrative_id: int,
        user_input: str,
        session_dialogues: list[SessionDialogue],
        event_summary: str = "",
        backdrop: str | None = None,
        background_id: int | None = None,
    ) -> SessionTurnRetrieve:
        """Append a new story turn with the next sequential ``turn_index``.

        Args:
            session_narrative_id: Parent ``SessionNarrative`` ID.
            user_input: User action or prompt text for this turn.
            session_dialogues: Attached ``SessionDialogue`` ORM instances.
            event_summary: Objective factual summary of the turn (<=400 chars).
            backdrop: Optional scene backdrop marker recorded for this turn (<=30 chars).
            background_id: Optional ``SessionNarrativeBackground`` ID recorded for this turn;
                defaults to the session narrative's current ``background_id``.

        Returns:
            The created :class:`SessionTurnRetrieve` record with ordered dialogues.

        Raises:
            ResourceNotFoundError: If ``session_narrative_id`` or ``background_id`` does not exist.
            InvalidOperationError: If ``background_id`` belongs to another session or the session
                has no active ``background_id``.
            pydantic.ValidationError: If turn fields fail validation.
            sqlalchemy.exc.IntegrityError: If attached dialogues violate DB constraints.
        """
        with self.database.session() as session:
            session_narrative = session.get(SessionNarrative, session_narrative_id)
            if session_narrative is None:
                raise ResourceNotFoundError(
                    resource="SessionNarrative",
                    resource_id=session_narrative_id,
                )

            if background_id is None:
                if session_narrative.background_id is None:
                    raise InvalidOperationError(
                        f"SessionNarrative id={session_narrative_id} has no active background_id."
                    )
                resolved_background_id = session_narrative.background_id
            else:
                target_bg = session.get(SessionNarrativeBackground, background_id)
                if target_bg is None:
                    raise ResourceNotFoundError(
                        resource="SessionNarrativeBackground",
                        resource_id=background_id,
                    )
                if target_bg.session_narrative_id != session_narrative_id:
                    raise InvalidOperationError(
                        f"SessionNarrativeBackground id={background_id} does not belong to "
                        f"SessionNarrative id={session_narrative_id}."
                    )
                resolved_background_id = background_id

            next_turn_index = session.scalar(
                select(func.max(SessionTurn.turn_index))
                .where(
                    SessionTurn.session_narrative_id == session_narrative_id
                )
            )

            next_turn_index = (
                next_turn_index + 1
                if next_turn_index is not None
                else 0
            )

            data = SessionTurnCreate(
                turn_index=next_turn_index,
                user_input=user_input,
                event_summary=event_summary,
                backdrop=backdrop,
                session_narrative_id=session_narrative_id,
                background_id=resolved_background_id,
            )

            for dialogue in session_dialogues:
                if (
                    dialogue.kind == DialogueType.Dialogue
                    and dialogue.speaker_id is not None
                    and dialogue.speaker_background_id is None
                ):
                    speaker = session.get(SessionCharacter, dialogue.speaker_id)
                    if speaker is not None and speaker.background_id is not None:
                        dialogue.speaker_background_id = speaker.background_id

            session_turn = SessionTurn(
                **data.model_dump(),
                session_dialogues=session_dialogues
            )

            session.add(session_turn)
            session.flush()

            session.expire(session_turn, ["background", "session_dialogues"])
            loaded = session.get(
                SessionTurn,
                session_turn.id,
                options=[
                    joinedload(SessionTurn.background),
                    selectinload(SessionTurn.session_dialogues).joinedload(
                        SessionDialogue.speaker_background
                    ),
                ],
            )
            assert loaded is not None

            result = SessionTurnRetrieve.model_validate(
                loaded
            )

        return result

    def get(self, resource_id: int) -> SessionTurnRetrieve:
        """Fetch a story turn by ID with its ordered dialogues.

        Args:
            resource_id: Primary key of the ``SessionTurn``.

        Returns:
            The matching :class:`SessionTurnRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        with self.database.session() as session:
            session_turn = session.get(
                SessionTurn,
                resource_id,
                options=[
                    joinedload(SessionTurn.background),
                    selectinload(SessionTurn.session_dialogues).joinedload(
                        SessionDialogue.speaker_background
                    ),
                ],
            )

            if session_turn is None:
                raise ResourceNotFoundError(
                    resource="SessionTurn",
                    resource_id=resource_id,
                )

            return SessionTurnRetrieve.model_validate(
                session_turn
            )

    def list(
            self,
            search_term: str | None = None,
            session_narrative_id: int | None = None,
    ) -> list[SessionTurnList]:
        """List story turns ordered by ``(session_narrative_id, turn_index)``.

        Args:
            search_term: Optional substring filter matched against ``user_input``.
            session_narrative_id: Optional ``SessionNarrative`` ID filter.

        Returns:
            Ordered list of matching :class:`SessionTurnList` summaries.
        """
        statement = select(SessionTurn).options(
            joinedload(SessionTurn.background)
        )

        if session_narrative_id is not None:
            statement = statement.where(
                SessionTurn.session_narrative_id == session_narrative_id
            )

        if search_term and search_term.strip():
            statement = statement.where(
                SessionTurn.user_input.contains(
                    search_term.strip()
                )
            )

        statement = statement.order_by(
            SessionTurn.session_narrative_id,
            SessionTurn.turn_index,
        )

        with self.database.session() as session:
            session_turns = session.scalars(statement).all()

            return [
                SessionTurnList.model_validate(session_turn)
                for session_turn in session_turns
            ]

    def update(
            self,
            resource_id: int,
            **kwargs,
    ) -> SessionTurnRetrieve:
        """Partially update a story turn.

        Args:
            resource_id: Primary key of the ``SessionTurn`` to update.
            **kwargs: Fields accepted by :class:`SessionTurnUpdate`.

        Returns:
            The updated :class:`SessionTurnRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            pydantic.ValidationError: On unknown keys or invalid values.
        """
        data = SessionTurnUpdate(**kwargs)
        update_data = data.model_dump(exclude_unset=True)

        with self.database.session() as session:
            session_turn = session.get(
                SessionTurn,
                resource_id,
                options=[
                    joinedload(SessionTurn.background),
                    selectinload(SessionTurn.session_dialogues).joinedload(
                        SessionDialogue.speaker_background
                    ),
                ],
            )

            if session_turn is None:
                raise ResourceNotFoundError(
                    resource="SessionTurn",
                    resource_id=resource_id,
                )

            for field, value in update_data.items():
                setattr(session_turn, field, value)

            session.flush()

            return SessionTurnRetrieve.model_validate(
                session_turn
            )

    def delete(self, resource_id: int) -> None:
        """Delete a story turn by ID, cascading to dialogues and memories.

        Args:
            resource_id: Primary key of the ``SessionTurn`` to delete.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        with self.database.session() as session:
            session_turn = session.get(SessionTurn, resource_id)

            if session_turn is None:
                raise ResourceNotFoundError(
                    resource="SessionTurn",
                    resource_id=resource_id,
                )

            session.delete(session_turn)
