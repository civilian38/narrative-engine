from sqlalchemy import select
from sqlalchemy.orm import selectinload

from narrative_engine.domain.database import Database
from narrative_engine.domain.models import TemplateNarrative
from narrative_engine.domain.schemas.template_narrative import (
    TemplateNarrativeCreate,
    TemplateNarrativeRetrieve,
    TemplateNarrativeUpdate,
    TemplateNarrativeList,
)
from narrative_engine.exceptions import ResourceNotFoundError


class TemplateNarrativeService:
    """CRUD service for :class:`TemplateNarrative` records."""

    def __init__(self, database: Database):
        """Initialize the service with a database manager.

        Args:
            database: Active :class:`Database` instance.
        """
        self.database = database

    def create(
        self,
        name: str,
        world_description: str,
        initial_situation: str,
        template_description: str | None = None,
        available_backdrops: list[str] | None = None,
    ) -> TemplateNarrativeRetrieve:
        """Create and persist a narrative template.

        Args:
            name: Template display name (1-100 chars).
            world_description: World setting description.
            initial_situation: Starting world situation (<=1000 chars).
            template_description: Optional authoring notes for the template.
            available_backdrops: Optional list of allowed scene backdrop markers (each <=30 chars).
        """
        data = TemplateNarrativeCreate(
            name=name,
            world_description=world_description,
            initial_situation=initial_situation,
            template_description=template_description,
            available_backdrops=(
                [] if available_backdrops is None else list(available_backdrops)
            ),
        )

        template_narrative = TemplateNarrative(**data.model_dump())

        with self.database.session() as session:
            session.add(template_narrative)
            session.flush()

            result = TemplateNarrativeRetrieve.model_validate(
                template_narrative
            )

        return result

    def get(self, resource_id: int) -> TemplateNarrativeRetrieve:
        """Fetch a narrative template by ID with related characters and sessions.

        Args:
            resource_id: Primary key of the ``TemplateNarrative``.
        """
        with self.database.session() as session:
            template_narrative = session.get(
                TemplateNarrative,
                resource_id,
                options=[
                    selectinload(TemplateNarrative.template_characters),
                    selectinload(TemplateNarrative.session_narratives)
                ],
            )

            if template_narrative is None:
                raise ResourceNotFoundError(
                    resource="TemplateNarrative",
                    resource_id=resource_id,
                )

            return TemplateNarrativeRetrieve.model_validate(
                template_narrative
            )

    def list(
        self,
        search_term: str | None = None,
    ) -> list[TemplateNarrativeList]:
        """List narrative templates ordered by ID.

        Args:
            search_term: Optional substring filter matched against ``name``.
        """
        statement = select(TemplateNarrative)

        if search_term and search_term.strip():
            statement = statement.where(
                TemplateNarrative.name.contains(
                    search_term.strip()
                )
            )

        statement = statement.order_by(TemplateNarrative.id)

        with self.database.session() as session:
            template_narratives = session.scalars(statement).all()

            return [
                TemplateNarrativeList.model_validate(template_narrative)
                for template_narrative in template_narratives
            ]

    def update(
        self,
        resource_id: int,
        **kwargs,
    ) -> TemplateNarrativeRetrieve:
        """Partially update a narrative template.

        Args:
            resource_id: Primary key of the ``TemplateNarrative`` to update.
            **kwargs: Fields accepted by :class:`TemplateNarrativeUpdate`.
        """
        data = TemplateNarrativeUpdate(**kwargs)
        update_data = data.model_dump(exclude_unset=True)

        with self.database.session() as session:
            template_narrative = session.get(
                TemplateNarrative,
                resource_id,
                options=[
                    selectinload(TemplateNarrative.template_characters),
                    selectinload(TemplateNarrative.session_narratives)
                ],
            )

            if template_narrative is None:
                raise ResourceNotFoundError(
                    resource="TemplateNarrative",
                    resource_id=resource_id,
                )

            for field, value in update_data.items():
                setattr(template_narrative, field, value)

            session.flush()

            return TemplateNarrativeRetrieve.model_validate(
                template_narrative
            )

    def delete(self, resource_id: int) -> None:
        """Delete a narrative template by ID.

        Args:
            resource_id: Primary key of the ``TemplateNarrative`` to delete.
        """
        with self.database.session() as session:
            template_narrative = session.get(TemplateNarrative, resource_id)

            if template_narrative is None:
                raise ResourceNotFoundError(
                    resource="TemplateNarrative",
                    resource_id=resource_id,
                )

            session.delete(template_narrative)