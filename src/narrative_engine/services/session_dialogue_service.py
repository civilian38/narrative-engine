"""CRUD service for narration and dialogue entries within story turns."""

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from narrative_engine.domain.database import Database
from narrative_engine.domain.models import (
    DialogueType,
    SessionCharacter,
    SessionCharacterBackground,
    SessionDialogue,
    SessionTurn,
)
from narrative_engine.domain.schemas.session_dialogue import (
    SessionDialogueCreate,
    SessionDialogueRetrieve,
    SessionDialogueList,
    SessionDialogueUpdate,
)
from narrative_engine.exceptions import (
    ResourceNotFoundError,
    InvalidOperationError,
)


class SessionDialogueService:
    """CRUD service for :class:`SessionDialogue` records."""

    def __init__(self, database: Database):
        """Initialize the service with a database manager.

        Args:
            database: Active :class:`Database` instance.
        """
        self.database = database

    @staticmethod
    def validate_speaker(
        session: Session,
        session_turn: SessionTurn,
        speaker_id: int | None,
    ) -> SessionCharacter | None:
        """Validate that ``speaker_id`` exists and belongs to the same session as ``session_turn``.

        Args:
            session: Active SQLAlchemy session.
            session_turn: Parent ``SessionTurn`` ORM instance.
            speaker_id: Optional speaking ``SessionCharacter`` ID; returns ``None`` when ``None``.

        Returns:
            Validated :class:`SessionCharacter` instance, or ``None`` if ``speaker_id`` is ``None``.

        Raises:
            ResourceNotFoundError: If ``speaker_id`` does not exist.
            InvalidOperationError: If the speaker belongs to a different session.
        """
        if speaker_id is None:
            return None

        speaker = session.get(SessionCharacter, speaker_id)

        if speaker is None:
            raise ResourceNotFoundError(
                resource="SessionCharacter",
                resource_id=speaker_id,
            )

        if (
            speaker.session_narrative_id
            != session_turn.session_narrative_id
        ):
            raise InvalidOperationError(
                "Dialogue speaker must belong to the same "
                "SessionNarrative as its SessionTurn"
            )

        return speaker

    @staticmethod
    def resolve_speaker_background_id(
        session: Session,
        speaker: SessionCharacter | None,
        speaker_background_id: int | None,
    ) -> int | None:
        """Resolve and validate ``speaker_background_id`` for a dialogue or narration entry.

        Args:
            session: Active SQLAlchemy session.
            speaker: Resolved :class:`SessionCharacter` for dialogue, or ``None`` for narration.
            speaker_background_id: Explicit ``SessionCharacterBackground`` ID, or ``None`` to
                default to ``speaker.background_id``.

        Returns:
            Validated ``SessionCharacterBackground`` ID for dialogue, or ``None`` for narration.

        Raises:
            ResourceNotFoundError: If an explicit ``speaker_background_id`` does not exist.
            InvalidOperationError: If narration specifies a background ID, the speaker lacks an
                active background, or ``speaker_background_id`` belongs to another character.
        """
        if speaker is None:
            if speaker_background_id is not None:
                raise InvalidOperationError("Narration cannot have a speaker_background_id.")
            return None

        if speaker_background_id is None:
            if speaker.background_id is None:
                raise InvalidOperationError(
                    f"SessionCharacter id={speaker.id} has no active background_id."
                )
            return speaker.background_id

        bg_row = session.get(SessionCharacterBackground, speaker_background_id)
        if bg_row is None:
            raise ResourceNotFoundError(
                resource="SessionCharacterBackground",
                resource_id=speaker_background_id,
            )
        if bg_row.session_character_id != speaker.id:
            raise InvalidOperationError(
                f"SessionCharacterBackground id={speaker_background_id} does not belong to "
                f"SessionCharacter id={speaker.id}."
            )
        return speaker_background_id

    def create(
        self,
        session_turn_id: int,
        content: str,
        position: int,
        kind: DialogueType,
        speaker_id: int | None = None,
        emotion: str | None = None,
        speaker_background_id: int | None = None,
    ) -> SessionDialogueRetrieve:
        """Create a narration or dialogue entry within a turn.

        Args:
            session_turn_id: Parent ``SessionTurn`` ID.
            content: Narration or spoken dialogue text.
            position: Non-negative unique position within the turn.
            kind: Entry kind (``DialogueType.Dialogue`` or ``DialogueType.Narration``).
            speaker_id: Speaking ``SessionCharacter`` ID for dialogue, or ``None`` for narration.
            emotion: Optional emotion/expression marker for dialogue (<=30 chars), or ``None`` for narration.
            speaker_background_id: Optional ``SessionCharacterBackground`` ID recorded for dialogue;
                defaults to the speaker's current ``background_id`` when ``kind`` is ``Dialogue``,
                and must be ``None`` when ``kind`` is ``Narration``.

        Returns:
            The created :class:`SessionDialogueRetrieve` record.

        Raises:
            ResourceNotFoundError: If the turn, speaker, or ``speaker_background_id`` does not exist.
            InvalidOperationError: If the speaker belongs to another session, lacks an active
                background, or ``speaker_background_id`` does not belong to the speaker.
            pydantic.ValidationError: If entry fields fail validation.
            sqlalchemy.exc.IntegrityError: If ``position`` is duplicated within the turn.
        """
        data = SessionDialogueCreate(
            session_turn_id=session_turn_id,
            content=content,
            position=position,
            kind=kind,
            speaker_id=speaker_id,
            emotion=emotion,
            speaker_background_id=speaker_background_id,
        )

        with self.database.session() as session:
            session_turn = session.get(SessionTurn, session_turn_id)

            if session_turn is None:
                raise ResourceNotFoundError(
                    resource="SessionTurn",
                    resource_id=session_turn_id,
                )

            speaker = self.validate_speaker(
                session,
                session_turn,
                data.speaker_id,
            )
            resolved_speaker_bg_id = self.resolve_speaker_background_id(
                session,
                speaker,
                data.speaker_background_id,
            )

            payload = data.model_dump()
            payload["speaker_background_id"] = resolved_speaker_bg_id
            session_dialogue = SessionDialogue(**payload)

            session.add(session_dialogue)
            session.flush()

            session.expire(session_dialogue, ["speaker_background"])
            loaded = session.get(
                SessionDialogue,
                session_dialogue.id,
                options=[joinedload(SessionDialogue.speaker_background)],
            )
            assert loaded is not None

            result = SessionDialogueRetrieve.model_validate(
                loaded
            )

        return result

    def get(self, resource_id: int) -> SessionDialogueRetrieve:
        """Fetch a dialogue entry by ID.

        Args:
            resource_id: Primary key of the ``SessionDialogue``.

        Returns:
            The matching :class:`SessionDialogueRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        with self.database.session() as session:
            session_dialogue = session.get(
                SessionDialogue,
                resource_id,
                options=[joinedload(SessionDialogue.speaker_background)],
            )

            if session_dialogue is None:
                raise ResourceNotFoundError(
                    resource="SessionDialogue",
                    resource_id=resource_id,
                )

            return SessionDialogueRetrieve.model_validate(
                session_dialogue
            )

    def list_for_session_turn(
        self,
        session_turn_id: int,
        search_term: str | None = None,
    ) -> list[SessionDialogueList]:
        """List dialogue entries for a turn ordered by ``(position, id)``.

        Args:
            session_turn_id: Parent ``SessionTurn`` ID.
            search_term: Optional substring filter matched against ``content``.

        Returns:
            Ordered list of matching :class:`SessionDialogueList` entries.
        """
        statement = (
            select(SessionDialogue)
            .options(joinedload(SessionDialogue.speaker_background))
            .where(SessionDialogue.session_turn_id == session_turn_id)
        )

        if search_term and search_term.strip():
            statement = statement.where(
                SessionDialogue.content.contains(
                    search_term.strip()
                )
            )

        statement = statement.order_by(
            SessionDialogue.position,
            SessionDialogue.id,
        )

        with self.database.session() as session:
            session_dialogues = session.scalars(statement).all()

            return [
                SessionDialogueList.model_validate(session_dialogue)
                for session_dialogue in session_dialogues
            ]

    def list_for_session_narrative(
        self,
        session_narrative_id: int,
        search_term: str | None = None,
    ) -> list[SessionDialogueList]:
        """List all dialogue entries across a session ordered by ``(turn_index, position, id)``.

        Args:
            session_narrative_id: Parent ``SessionNarrative`` ID.
            search_term: Optional substring filter matched against ``content``.

        Returns:
            Ordered list of matching :class:`SessionDialogueList` entries.
        """
        statement = (
            select(SessionDialogue)
            .options(joinedload(SessionDialogue.speaker_background))
            .join(
                SessionTurn,
                SessionDialogue.session_turn_id == SessionTurn.id,
            )
            .where(
                SessionTurn.session_narrative_id
                == session_narrative_id
            )
        )

        if search_term and search_term.strip():
            statement = statement.where(
                SessionDialogue.content.contains(
                    search_term.strip()
                )
            )

        statement = statement.order_by(
            SessionTurn.turn_index,
            SessionDialogue.position,
            SessionDialogue.id,
        )

        with self.database.session() as session:
            session_dialogues = session.scalars(statement).all()

            return [
                SessionDialogueList.model_validate(session_dialogue)
                for session_dialogue in session_dialogues
            ]

    def update(
        self,
        resource_id: int,
        **kwargs,
    ) -> SessionDialogueRetrieve:
        """Partially update a dialogue entry and validate the merged state.

        Args:
            resource_id: Primary key of the ``SessionDialogue`` to update.
            **kwargs: Fields accepted by :class:`SessionDialogueUpdate`.

        Returns:
            The updated :class:`SessionDialogueRetrieve` record.

        Raises:
            ResourceNotFoundError: If the dialogue, parent turn, or speaker does not exist.
            InvalidOperationError: If the speaker belongs to another session or lacks an active background.
            pydantic.ValidationError: On unknown keys or invalid merged state.
            sqlalchemy.exc.IntegrityError: If ``position`` conflicts within the turn.
        """
        data = SessionDialogueUpdate(**kwargs)
        update_data = data.model_dump(exclude_unset=True)

        with self.database.session() as session:
            session_dialogue = session.get(SessionDialogue, resource_id)

            if session_dialogue is None:
                raise ResourceNotFoundError(
                    resource="SessionDialogue",
                    resource_id=resource_id,
                )

            # Validate the complete resulting state, not just
            # the fields supplied in this partial update.
            validated = SessionDialogueCreate(
                session_turn_id=session_dialogue.session_turn_id,
                content=update_data.get(
                    "content", session_dialogue.content
                ),
                position=update_data.get(
                    "position", session_dialogue.position
                ),
                kind=update_data.get(
                    "kind", session_dialogue.kind
                ),
                speaker_id=update_data.get(
                    "speaker_id", session_dialogue.speaker_id
                ),
                emotion=update_data.get(
                    "emotion", session_dialogue.emotion
                ),
            )

            session_turn = session.get(
                SessionTurn,
                session_dialogue.session_turn_id,
            )

            if session_turn is None:
                raise ResourceNotFoundError(
                    resource="SessionTurn",
                    resource_id=session_dialogue.session_turn_id,
                )

            speaker = self.validate_speaker(
                session,
                session_turn,
                validated.speaker_id,
            )

            previous_speaker_id = session_dialogue.speaker_id
            for field, value in update_data.items():
                setattr(session_dialogue, field, value)

            if validated.kind == DialogueType.Narration:
                session_dialogue.speaker_background_id = None
            elif (
                validated.speaker_id != previous_speaker_id
                or session_dialogue.speaker_background_id is None
            ):
                session_dialogue.speaker_background_id = self.resolve_speaker_background_id(
                    session,
                    speaker,
                    None,
                )

            session.flush()

            session.expire(session_dialogue, ["speaker_background"])
            loaded = session.get(
                SessionDialogue,
                session_dialogue.id,
                options=[joinedload(SessionDialogue.speaker_background)],
            )
            assert loaded is not None

            return SessionDialogueRetrieve.model_validate(
                loaded
            )

    def delete(self, resource_id: int) -> None:
        """Delete a dialogue entry by ID.

        Args:
            resource_id: Primary key of the ``SessionDialogue`` to delete.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        with self.database.session() as session:
            session_dialogue = session.get(SessionDialogue, resource_id)

            if session_dialogue is None:
                raise ResourceNotFoundError(
                    resource="SessionDialogue",
                    resource_id=resource_id,
                )

            session.delete(session_dialogue)
