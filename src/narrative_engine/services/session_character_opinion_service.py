"""CRUD service for directed opinions between session characters."""

from sqlalchemy import select, or_

from narrative_engine.domain.database import Database
from narrative_engine.domain.models import (
    SessionNarrative,
    SessionCharacter,
    SessionCharacterOpinion,
)
from narrative_engine.domain.schemas.session_character_opinion import (
    SessionCharacterOpinionCreate,
    SessionCharacterOpinionRetrieve,
    SessionCharacterOpinionList,
    SessionCharacterOpinionUpdate,
)
from narrative_engine.exceptions import (
    ResourceNotFoundError,
    InvalidOperationError,
)


class SessionCharacterOpinionService:
    """CRUD service for :class:`SessionCharacterOpinion` records."""

    def __init__(self, database: Database):
        """Initialize the service with a database manager.

        Args:
            database: Active :class:`Database` instance.
        """
        self.database = database

    @staticmethod
    def _validate_characters(
        session,
        session_narrative_id: int,
        from_character_id: int,
        to_character_id: int,
    ) -> None:
        """Ensure both characters are distinct, exist, and belong to ``session_narrative_id``.

        Args:
            session: Active SQLAlchemy session.
            session_narrative_id: Expected parent ``SessionNarrative`` ID.
            from_character_id: Source ``SessionCharacter`` ID.
            to_character_id: Target ``SessionCharacter`` ID.

        Raises:
            ResourceNotFoundError: If either character does not exist.
            InvalidOperationError: If the character IDs match or either belongs to another session.
        """
        if from_character_id == to_character_id:
            raise InvalidOperationError(
                "A character cannot have an opinion about themselves"
            )

        session_characters = session.scalars(
            select(SessionCharacter).where(
                SessionCharacter.id.in_([
                    from_character_id,
                    to_character_id,
                ])
            )
        ).all()

        characters_by_id = {
            session_character.id: session_character
            for session_character in session_characters
        }

        for session_character_id in (
            from_character_id,
            to_character_id,
        ):
            session_character = characters_by_id.get(session_character_id)

            if session_character is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacter",
                    resource_id=session_character_id,
                )

            if (
                session_character.session_narrative_id
                != session_narrative_id
            ):
                raise InvalidOperationError(
                    "Both characters must belong to the same "
                    "SessionNarrative"
                )

    def create(
        self,
        session_narrative_id: int,
        from_character_id: int,
        to_character_id: int,
        opinion: str,
    ) -> SessionCharacterOpinionRetrieve:
        """Create a directed opinion between two characters in the same session.

        Args:
            session_narrative_id: Parent ``SessionNarrative`` ID.
            from_character_id: ID of the character holding the opinion.
            to_character_id: ID of the target character.
            opinion: Opinion text (1-300 chars).

        Returns:
            The created :class:`SessionCharacterOpinionRetrieve` record.

        Raises:
            ResourceNotFoundError: If the session or either character does not exist.
            InvalidOperationError: On self-opinion, cross-session character, or duplicate pair.
            pydantic.ValidationError: If input fields fail validation.
        """
        data = SessionCharacterOpinionCreate(
            session_narrative_id=session_narrative_id,
            from_character_id=from_character_id,
            to_character_id=to_character_id,
            opinion=opinion,
        )

        with self.database.session() as session:

            session_narrative = session.get(
                SessionNarrative,
                data.session_narrative_id,
            )

            if session_narrative is None:
                raise ResourceNotFoundError(
                    resource="SessionNarrative",
                    resource_id=session_narrative_id,
                )

            self._validate_characters(
                session=session,
                session_narrative_id=data.session_narrative_id,
                from_character_id=data.from_character_id,
                to_character_id=data.to_character_id,
            )

            # One opinion per directed character pair.
            existing = session.scalar(
                select(SessionCharacterOpinion).where(
                    SessionCharacterOpinion.from_character_id
                    == data.from_character_id,
                    SessionCharacterOpinion.to_character_id
                    == data.to_character_id,
                )
            )

            if existing is not None:
                raise InvalidOperationError(
                    "An opinion already exists for this character pair"
                )

            opinion_record = SessionCharacterOpinion(
                **data.model_dump()
            )

            session.add(opinion_record)
            session.flush()

            result = SessionCharacterOpinionRetrieve.model_validate(
                opinion_record
            )

        return result

    def get(self, resource_id: int) -> SessionCharacterOpinionRetrieve:
        """Fetch a character opinion by ID.

        Args:
            resource_id: Primary key of the ``SessionCharacterOpinion``.

        Returns:
            The matching :class:`SessionCharacterOpinionRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        with self.database.session() as session:

            opinion_record = session.get(
                SessionCharacterOpinion,
                resource_id,
            )

            if opinion_record is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacterOpinion",
                    resource_id=resource_id,
                )

            return SessionCharacterOpinionRetrieve.model_validate(
                opinion_record
            )

    def list(
        self,
        session_narrative_id: int,
        character_id: int | None = None,
    ) -> list[SessionCharacterOpinionList]:
        """List opinions in a session ordered by ID.

        Args:
            session_narrative_id: Parent ``SessionNarrative`` ID.
            character_id: Optional ``SessionCharacter`` ID filter matching either direction.

        Returns:
            Ordered list of matching :class:`SessionCharacterOpinionList` records.

        Raises:
            ResourceNotFoundError: If the session or ``character_id`` does not exist.
            InvalidOperationError: If ``character_id`` belongs to another session.
        """
        with self.database.session() as session:

            # Validate the session.
            session_narrative = session.get(
                SessionNarrative,
                session_narrative_id,
            )

            if session_narrative is None:
                raise ResourceNotFoundError(
                    resource="SessionNarrative",
                    resource_id=session_narrative_id,
                )

            statement = select(
                SessionCharacterOpinion
            ).where(
                SessionCharacterOpinion.session_narrative_id
                == session_narrative_id
            )

            # Optional character-specific filtering.
            if character_id is not None:

                session_character = session.get(
                    SessionCharacter,
                    character_id,
                )

                if session_character is None:
                    raise ResourceNotFoundError(
                        resource="SessionCharacter",
                        resource_id=character_id,
                    )

                if (
                    session_character.session_narrative_id
                    != session_narrative_id
                ):
                    raise InvalidOperationError(
                        "Character must belong to the specified "
                        "SessionNarrative"
                    )

                statement = statement.where(
                    or_(
                        SessionCharacterOpinion.from_character_id
                        == character_id,
                        SessionCharacterOpinion.to_character_id
                        == character_id,
                    )
                )

            statement = statement.order_by(
                SessionCharacterOpinion.id
            )

            opinion_records = session.scalars(statement).all()

            return [
                SessionCharacterOpinionList.model_validate(opinion_record)
                for opinion_record in opinion_records
            ]

    def update(
        self,
        resource_id: int,
        **kwargs,
    ) -> SessionCharacterOpinionRetrieve:
        """Partially update a character opinion.

        Args:
            resource_id: Primary key of the ``SessionCharacterOpinion`` to update.
            **kwargs: Fields accepted by :class:`SessionCharacterOpinionUpdate`.

        Returns:
            The updated :class:`SessionCharacterOpinionRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            pydantic.ValidationError: On unknown keys or invalid values.
        """
        data = SessionCharacterOpinionUpdate(**kwargs)

        update_data = data.model_dump(
            exclude_unset=True
        )

        with self.database.session() as session:

            opinion_record = session.get(
                SessionCharacterOpinion,
                resource_id,
            )

            if opinion_record is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacterOpinion",
                    resource_id=resource_id,
                )

            for field, value in update_data.items():
                setattr(opinion_record, field, value)

            session.flush()

            return SessionCharacterOpinionRetrieve.model_validate(
                opinion_record
            )

    def delete(self, resource_id: int) -> None:
        """Delete a character opinion by ID.

        Args:
            resource_id: Primary key of the ``SessionCharacterOpinion`` to delete.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        with self.database.session() as session:

            opinion_record = session.get(
                SessionCharacterOpinion,
                resource_id,
            )

            if opinion_record is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacterOpinion",
                    resource_id=resource_id,
                )

            session.delete(opinion_record)