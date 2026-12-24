"""CRUD service for narrative templates."""

from sqlalchemy import select
from sqlalchemy.orm import joinedload, selectinload

from narrative_engine.domain.database import Database
from narrative_engine.domain.models import (
    TemplateCharacter,
    TemplateNarrative,
    TemplateNarrativeBackground,
)
from narrative_engine.domain.schemas.template_narrative import (
    TemplateNarrativeCreate,
    TemplateNarrativeRetrieve,
    TemplateNarrativeUpdate,
    TemplateNarrativeList,
)
from narrative_engine.domain.schemas.template_narrative_background import (
    TemplateNarrativeBackgroundBase,
)
from narrative_engine.exceptions import InvalidOperationError, ResourceNotFoundError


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
        initial_situation: str,
        template_description: str | None = None,
    ) -> TemplateNarrativeRetrieve:
        """Create and persist a narrative template without initial backgrounds.

        Follow up with :class:`TemplateNarrativeBackgroundService` (e.g., ``create_graph``)
        to attach backgrounds, transitions, and ``initial_background_id`` before creating sessions.

        Args:
            name: Template display name (1-100 chars).
            initial_situation: Starting world situation (<=1000 chars).
            template_description: Optional authoring notes for the template.

        Returns:
            The created :class:`TemplateNarrativeRetrieve` record.

        Raises:
            pydantic.ValidationError: If any field fails validation.
        """
        data = TemplateNarrativeCreate(
            name=name,
            initial_situation=initial_situation,
            template_description=template_description,
        )

        template_narrative = TemplateNarrative(**data.model_dump())

        with self.database.session() as session:
            session.add(template_narrative)
            session.flush()

            loaded = session.get(
                TemplateNarrative,
                template_narrative.id,
                options=[
                    selectinload(TemplateNarrative.template_characters).joinedload(
                        TemplateCharacter.initial_background
                    ),
                    selectinload(TemplateNarrative.session_narratives),
                    selectinload(TemplateNarrative.narrative_backgrounds),
                    selectinload(TemplateNarrative.initial_background),
                ],
            )
            assert loaded is not None
            result = TemplateNarrativeRetrieve.model_validate(loaded)

        return result

    def create_with_background(
        self,
        name: str,
        initial_background: str,
        initial_situation: str,
        template_description: str | None = None,
        initial_background_name: str = "default",
        available_backdrops: list[str] | None = None,
    ) -> TemplateNarrativeRetrieve:
        """Atomically create a narrative template along with its initial background state.

        Args:
            name: Template display name (1-100 chars).
            initial_background: Initial world background text (1-1000 chars).
            initial_situation: Starting world situation (<=1000 chars).
            template_description: Optional authoring notes for the template.
            initial_background_name: Unique name for the initial background state (1-100 chars;
                defaults to ``"default"``).
            available_backdrops: Optional list of allowed scene backdrop markers for the initial
                background (each <=30 chars).

        Returns:
            The created :class:`TemplateNarrativeRetrieve` with ``initial_background`` populated.

        Raises:
            pydantic.ValidationError: If any field fails validation.
        """
        data = TemplateNarrativeCreate(
            name=name,
            initial_situation=initial_situation,
            template_description=template_description,
        )
        background_data = TemplateNarrativeBackgroundBase(
            name=initial_background_name,
            background=initial_background,
            available_backdrops=(
                [] if available_backdrops is None else list(available_backdrops)
            ),
        )

        with self.database.session() as session:
            template_narrative = TemplateNarrative(**data.model_dump())
            session.add(template_narrative)
            session.flush()

            background_row = TemplateNarrativeBackground(
                template_narrative_id=template_narrative.id,
                name=background_data.name,
                background=background_data.background,
                available_backdrops=list(background_data.available_backdrops),
            )
            session.add(background_row)
            session.flush()

            template_narrative.initial_background_id = background_row.id
            session.flush()

            session.expire(template_narrative, ["initial_background", "narrative_backgrounds"])
            loaded = session.get(
                TemplateNarrative,
                template_narrative.id,
                options=[
                    selectinload(TemplateNarrative.template_characters).joinedload(
                        TemplateCharacter.initial_background
                    ),
                    selectinload(TemplateNarrative.session_narratives),
                    selectinload(TemplateNarrative.narrative_backgrounds),
                    selectinload(TemplateNarrative.initial_background),
                ],
            )
            assert loaded is not None
            result = TemplateNarrativeRetrieve.model_validate(loaded)

        return result

    def get(self, resource_id: int) -> TemplateNarrativeRetrieve:
        """Fetch a narrative template by ID with related backgrounds, characters, and sessions.

        Args:
            resource_id: Primary key of the ``TemplateNarrative``.

        Returns:
            The matching :class:`TemplateNarrativeRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        with self.database.session() as session:
            template_narrative = session.get(
                TemplateNarrative,
                resource_id,
                options=[
                    selectinload(TemplateNarrative.template_characters).joinedload(
                        TemplateCharacter.initial_background
                    ),
                    selectinload(TemplateNarrative.session_narratives),
                    selectinload(TemplateNarrative.narrative_backgrounds),
                    selectinload(TemplateNarrative.initial_background),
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

        Returns:
            Ordered list of matching :class:`TemplateNarrativeList` summaries.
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

        Returns:
            The updated :class:`TemplateNarrativeRetrieve` record.

        Raises:
            ResourceNotFoundError: If the template or ``initial_background_id`` does not exist.
            InvalidOperationError: If ``initial_background_id`` belongs to another template.
            pydantic.ValidationError: On unknown keys or invalid values.
        """
        data = TemplateNarrativeUpdate(**kwargs)
        update_data = data.model_dump(exclude_unset=True)

        with self.database.session() as session:
            template_narrative = session.get(
                TemplateNarrative,
                resource_id,
                options=[
                    selectinload(TemplateNarrative.template_characters).joinedload(
                        TemplateCharacter.initial_background
                    ),
                    selectinload(TemplateNarrative.session_narratives),
                    selectinload(TemplateNarrative.narrative_backgrounds),
                    selectinload(TemplateNarrative.initial_background),
                ],
            )

            if template_narrative is None:
                raise ResourceNotFoundError(
                    resource="TemplateNarrative",
                    resource_id=resource_id,
                )

            if "initial_background_id" in update_data:
                new_bg_id = update_data["initial_background_id"]
                target_bg = session.get(TemplateNarrativeBackground, new_bg_id)
                if target_bg is None:
                    raise ResourceNotFoundError(
                        resource="TemplateNarrativeBackground",
                        resource_id=new_bg_id,
                    )
                if target_bg.template_narrative_id != template_narrative.id:
                    raise InvalidOperationError(
                        f"TemplateNarrativeBackground id={new_bg_id} does not belong to "
                        f"TemplateNarrative id={template_narrative.id}."
                    )

            for field, value in update_data.items():
                setattr(template_narrative, field, value)

            session.flush()
            if "initial_background_id" in update_data:
                session.expire(template_narrative, ["initial_background"])
                loaded = session.get(
                    TemplateNarrative,
                    resource_id,
                    options=[
                        selectinload(TemplateNarrative.template_characters).joinedload(
                        TemplateCharacter.initial_background
                    ),
                        selectinload(TemplateNarrative.session_narratives),
                        selectinload(TemplateNarrative.narrative_backgrounds),
                        selectinload(TemplateNarrative.initial_background),
                    ],
                )
                assert loaded is not None
                template_narrative = loaded

            return TemplateNarrativeRetrieve.model_validate(
                template_narrative
            )

    def delete(self, resource_id: int) -> None:
        """Delete a narrative template by ID.

        Args:
            resource_id: Primary key of the ``TemplateNarrative`` to delete.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        with self.database.session() as session:
            template_narrative = session.get(TemplateNarrative, resource_id)

            if template_narrative is None:
                raise ResourceNotFoundError(
                    resource="TemplateNarrative",
                    resource_id=resource_id,
                )

            session.delete(template_narrative)