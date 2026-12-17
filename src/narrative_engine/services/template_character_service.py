from sqlalchemy import select

from narrative_engine.domain.database import Database
from narrative_engine.domain.models import TemplateCharacter
from narrative_engine.domain.schemas.template_character import (
    TemplateCharacterCreate,
    TemplateCharacterRetrieve, TemplateCharacterList, TemplateCharacterUpdate,
)
from narrative_engine.exceptions import ResourceNotFoundError


class TemplateCharacterService:
    """CRUD service for :class:`TemplateCharacter` records."""

    def __init__(self, database: Database):
        """Initialize the service with a database manager.

        Args:
            database: Active :class:`Database` instance.
        """
        self.database = database

    def create(
        self,
        template_narrative_id: int,
        name: str,
        background_description: str,
        initial_status: str,
        available_emotions: list[str] | None = None,
    ) -> TemplateCharacterRetrieve:
        """Create and persist a character template under a narrative template.

        Args:
            template_narrative_id: Parent ``TemplateNarrative`` ID.
            name: Character name (1-100 chars).
            background_description: Character backstory and traits.
            initial_status: Starting character state (<=500 chars).
            available_emotions: Optional list of allowed character emotion/expression markers (each <=30 chars).
        """
        data = TemplateCharacterCreate(
            template_narrative_id=template_narrative_id,
            name=name,
            background_description=background_description,
            initial_status=initial_status,
            available_emotions=(
                [] if available_emotions is None else list(available_emotions)
            ),
        )

        template_character = TemplateCharacter(**data.model_dump())

        with self.database.session() as session:
            session.add(template_character)
            session.flush()

            result = TemplateCharacterRetrieve.model_validate(
                template_character
            )

        return result

    def get(self, resource_id: int) -> TemplateCharacterRetrieve:
        """Fetch a character template by ID.

        Args:
            resource_id: Primary key of the ``TemplateCharacter``.
        """
        with self.database.session() as session:
            template_character = session.get(TemplateCharacter, resource_id)

            if template_character is None:
                raise ResourceNotFoundError(
                    resource="TemplateCharacter",
                    resource_id=resource_id
                )

            return TemplateCharacterRetrieve.model_validate(
                template_character
            )

    def list(
        self,
        search_term: str | None = None
    ) -> list[TemplateCharacterList]:
        """List character templates ordered by ID.

        Args:
            search_term: Optional substring filter matched against ``name``.
        """
        statement = select(TemplateCharacter)

        if search_term and search_term.strip():
            statement = statement.where(
                TemplateCharacter.name.contains(
                    search_term.strip()
                )
            )

        statement = statement.order_by(TemplateCharacter.id)

        with self.database.session() as session:
            template_characters = session.scalars(statement).all()

            return [
                TemplateCharacterList.model_validate(template_character)
                for template_character in template_characters
            ]

    def update(
        self,
        resource_id: int,
        **kwargs
    ) -> TemplateCharacterRetrieve:
        """Partially update a character template.

        Args:
            resource_id: Primary key of the ``TemplateCharacter`` to update.
            **kwargs: Fields accepted by :class:`TemplateCharacterUpdate`.
        """
        data = TemplateCharacterUpdate(**kwargs)
        update_data = data.model_dump(exclude_unset=True)

        with self.database.session() as session:
            template_character = session.get(TemplateCharacter, resource_id)

            if template_character is None:
                raise ResourceNotFoundError(
                    resource="TemplateCharacter",
                    resource_id=resource_id
                )

            for field, value in update_data.items():
                setattr(template_character, field, value)

            session.flush()

            return TemplateCharacterRetrieve.model_validate(
                template_character
            )

    def delete(self, resource_id: int) -> None:
        """Delete a character template by ID.

        Args:
            resource_id: Primary key of the ``TemplateCharacter`` to delete.
        """
        with self.database.session() as session:
            template_character = session.get(TemplateCharacter, resource_id)

            if template_character is None:
                raise ResourceNotFoundError(
                    resource="TemplateCharacter",
                    resource_id=resource_id
                )

            session.delete(template_character)