"""Authoring CRUD service for template narrative backgrounds and transitions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sqlalchemy import or_, select
from sqlalchemy.orm import selectinload

from narrative_engine.domain.database import Database
from narrative_engine.domain.models import (
    TemplateNarrative,
    TemplateNarrativeBackground,
    TemplateNarrativeBackgroundTransition,
)
from narrative_engine.domain.schemas.template_narrative_background import (
    TemplateNarrativeBackgroundCreate,
    TemplateNarrativeBackgroundGraphResult,
    TemplateNarrativeBackgroundGraphSpec,
    TemplateNarrativeBackgroundList,
    TemplateNarrativeBackgroundNodeSpec,
    TemplateNarrativeBackgroundRetrieve,
    TemplateNarrativeBackgroundTransitionCreate,
    TemplateNarrativeBackgroundTransitionList,
    TemplateNarrativeBackgroundTransitionRetrieve,
    TemplateNarrativeBackgroundTransitionSpec,
    TemplateNarrativeBackgroundTransitionUpdate,
    TemplateNarrativeBackgroundUpdate,
)
from narrative_engine.exceptions import InvalidOperationError, ResourceNotFoundError


class TemplateNarrativeBackgroundService:
    """Authoring CRUD service for :class:`TemplateNarrativeBackground` and its transitions."""

    def __init__(self, database: Database):
        """Initialize the service with a database manager.

        Args:
            database: Active :class:`Database` instance.
        """
        self.database = database

    def create_graph(
        self,
        template_narrative_id: int,
        graph: TemplateNarrativeBackgroundGraphSpec | None = None,
        *,
        backgrounds: Sequence[TemplateNarrativeBackgroundNodeSpec | dict[str, Any]] | None = None,
        transitions: Sequence[TemplateNarrativeBackgroundTransitionSpec | dict[str, Any]] | None = None,
        initial_name: str | None = None,
    ) -> TemplateNarrativeBackgroundGraphResult:
        """Atomically create multiple template backgrounds and transitions in one transaction.

        Supply either a pre-built ``graph`` (:class:`TemplateNarrativeBackgroundGraphSpec`,
        e.g. from ``TemplateNarrativeBackgroundGraphSpec.builder()``) or keyword arguments
        ``backgrounds`` (and optional ``transitions`` / ``initial_name``).

        Args:
            template_narrative_id: Parent ``TemplateNarrative`` ID.
            graph: Pre-validated :class:`TemplateNarrativeBackgroundGraphSpec`.
            backgrounds: Sequence of node specs or dicts with ``name``, ``background``,
                and optional ``available_backdrops``.
            transitions: Optional sequence of transition specs or dicts with ``from_name``,
                ``to_name``, and ``condition``.
            initial_name: Optional node name to assign as ``TemplateNarrative.initial_background_id``.

        Returns:
            :class:`TemplateNarrativeBackgroundGraphResult` with created backgrounds,
            transitions, and a ``background_ids_by_name`` lookup map.

        Raises:
            ResourceNotFoundError: If ``template_narrative_id`` does not exist.
            InvalidOperationError: If arguments are missing, ambiguous, or duplicate an existing name.
            pydantic.ValidationError: If any node, name, condition, or transition fails validation.
        """
        if graph is not None and (
            backgrounds is not None or transitions is not None or initial_name is not None
        ):
            raise InvalidOperationError(
                "Pass either 'graph' or ('backgrounds', 'transitions', 'initial_name'), not both."
            )

        if graph is None:
            if backgrounds is None:
                raise InvalidOperationError(
                    "Either 'graph' or 'backgrounds' must be provided."
                )
            spec = TemplateNarrativeBackgroundGraphSpec.model_validate(
                {
                    "backgrounds": list(backgrounds),
                    "transitions": [] if transitions is None else list(transitions),
                    "initial_name": initial_name,
                }
            )
        else:
            spec = TemplateNarrativeBackgroundGraphSpec.model_validate(graph)

        with self.database.session() as session:
            template_narrative = session.get(TemplateNarrative, template_narrative_id)
            if template_narrative is None:
                raise ResourceNotFoundError(
                    resource="TemplateNarrative",
                    resource_id=template_narrative_id,
                )

            existing_names = set(
                session.scalars(
                    select(TemplateNarrativeBackground.name).where(
                        TemplateNarrativeBackground.template_narrative_id == template_narrative_id
                    )
                ).all()
            )
            for node in spec.backgrounds:
                if node.name in existing_names:
                    raise InvalidOperationError(
                        f"TemplateNarrative id={template_narrative_id} already has a background "
                        f"named {node.name!r}."
                    )

            created_backgrounds: list[tuple[str, TemplateNarrativeBackground]] = []
            for node in spec.backgrounds:
                bg_row = TemplateNarrativeBackground(
                    template_narrative_id=template_narrative_id,
                    name=node.name,
                    background=node.background,
                    available_backdrops=list(node.available_backdrops),
                )
                session.add(bg_row)
                created_backgrounds.append((node.name, bg_row))

            session.flush()

            background_ids_by_name = {
                name: bg_row.id for name, bg_row in created_backgrounds
            }

            created_transitions: list[TemplateNarrativeBackgroundTransition] = []
            for transition in spec.transitions:
                tr_row = TemplateNarrativeBackgroundTransition(
                    template_narrative_id=template_narrative_id,
                    from_background_id=background_ids_by_name[transition.from_name],
                    to_background_id=background_ids_by_name[transition.to_name],
                    condition=transition.condition,
                )
                session.add(tr_row)
                created_transitions.append(tr_row)

            if spec.initial_name is not None:
                template_narrative.initial_background_id = background_ids_by_name[
                    spec.initial_name
                ]

            session.flush()

            created_bg_ids = [bg_row.id for _, bg_row in created_backgrounds]
            loaded_backgrounds = session.scalars(
                select(TemplateNarrativeBackground)
                .where(TemplateNarrativeBackground.id.in_(created_bg_ids))
                .options(
                    selectinload(TemplateNarrativeBackground.outgoing_transitions),
                    selectinload(TemplateNarrativeBackground.incoming_transitions),
                )
                .order_by(TemplateNarrativeBackground.id)
            ).all()

            return TemplateNarrativeBackgroundGraphResult(
                template_narrative_id=template_narrative_id,
                initial_background_id=template_narrative.initial_background_id,
                background_ids_by_name=background_ids_by_name,
                backgrounds=[
                    TemplateNarrativeBackgroundRetrieve.model_validate(bg)
                    for bg in loaded_backgrounds
                ],
                transitions=[
                    TemplateNarrativeBackgroundTransitionList.model_validate(tr)
                    for tr in created_transitions
                ],
            )

    def create(
        self,
        template_narrative_id: int,
        name: str,
        background: str,
        *,
        available_backdrops: list[str] | None = None,
        set_as_initial: bool = False,
    ) -> TemplateNarrativeBackgroundRetrieve:
        """Create a single background state under a narrative template.

        Args:
            template_narrative_id: Parent ``TemplateNarrative`` ID.
            name: Unique background state name within this template (1-100 chars).
            background: World background text (1-1000 chars).
            available_backdrops: Optional list of allowed scene backdrop markers (each <=30 chars).
            set_as_initial: When ``True``, updates ``TemplateNarrative.initial_background_id``
                to the newly created background ID.

        Returns:
            The created :class:`TemplateNarrativeBackgroundRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``template_narrative_id`` does not exist.
            InvalidOperationError: If ``name`` already exists in this template.
            pydantic.ValidationError: If any field fails validation.
        """
        data = TemplateNarrativeBackgroundCreate(
            template_narrative_id=template_narrative_id,
            name=name,
            background=background,
            available_backdrops=(
                [] if available_backdrops is None else list(available_backdrops)
            ),
        )

        with self.database.session() as session:
            template_narrative = session.get(TemplateNarrative, template_narrative_id)
            if template_narrative is None:
                raise ResourceNotFoundError(
                    resource="TemplateNarrative",
                    resource_id=template_narrative_id,
                )

            existing = session.scalar(
                select(TemplateNarrativeBackground.id).where(
                    TemplateNarrativeBackground.template_narrative_id == template_narrative_id,
                    TemplateNarrativeBackground.name == data.name,
                )
            )
            if existing is not None:
                raise InvalidOperationError(
                    f"TemplateNarrative id={template_narrative_id} already has a background "
                    f"named {data.name!r}."
                )

            bg_row = TemplateNarrativeBackground(**data.model_dump())
            session.add(bg_row)
            session.flush()

            if set_as_initial:
                template_narrative.initial_background_id = bg_row.id
                session.flush()

            loaded = session.get(
                TemplateNarrativeBackground,
                bg_row.id,
                options=[
                    selectinload(TemplateNarrativeBackground.outgoing_transitions),
                    selectinload(TemplateNarrativeBackground.incoming_transitions),
                ],
            )
            assert loaded is not None
            return TemplateNarrativeBackgroundRetrieve.model_validate(loaded)

    def get(self, resource_id: int) -> TemplateNarrativeBackgroundRetrieve:
        """Fetch a template narrative background by ID with its transitions.

        Args:
            resource_id: Primary key of the ``TemplateNarrativeBackground``.

        Returns:
            The matching :class:`TemplateNarrativeBackgroundRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        with self.database.session() as session:
            bg_row = session.get(
                TemplateNarrativeBackground,
                resource_id,
                options=[
                    selectinload(TemplateNarrativeBackground.outgoing_transitions),
                    selectinload(TemplateNarrativeBackground.incoming_transitions),
                ],
            )
            if bg_row is None:
                raise ResourceNotFoundError(
                    resource="TemplateNarrativeBackground",
                    resource_id=resource_id,
                )

            return TemplateNarrativeBackgroundRetrieve.model_validate(bg_row)

    def list(
        self,
        template_narrative_id: int | None = None,
        search_term: str | None = None,
    ) -> list[TemplateNarrativeBackgroundList]:
        """List template narrative backgrounds ordered by ID.

        Args:
            template_narrative_id: Optional parent ``TemplateNarrative`` ID filter.
            search_term: Optional substring filter matched against ``name`` or ``background``.

        Returns:
            Ordered list of matching :class:`TemplateNarrativeBackgroundList` summaries.
        """
        statement = select(TemplateNarrativeBackground)

        if template_narrative_id is not None:
            statement = statement.where(
                TemplateNarrativeBackground.template_narrative_id == template_narrative_id
            )

        if search_term and search_term.strip():
            term = search_term.strip()
            statement = statement.where(
                or_(
                    TemplateNarrativeBackground.name.contains(term),
                    TemplateNarrativeBackground.background.contains(term),
                )
            )

        statement = statement.order_by(TemplateNarrativeBackground.id)

        with self.database.session() as session:
            rows = session.scalars(statement).all()
            return [
                TemplateNarrativeBackgroundList.model_validate(row)
                for row in rows
            ]

    def update(
        self,
        resource_id: int,
        **kwargs,
    ) -> TemplateNarrativeBackgroundRetrieve:
        """Partially update a template narrative background (authoring only).

        Args:
            resource_id: Primary key of the ``TemplateNarrativeBackground`` to update.
            **kwargs: Fields accepted by :class:`TemplateNarrativeBackgroundUpdate`.

        Returns:
            The updated :class:`TemplateNarrativeBackgroundRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            InvalidOperationError: If the new ``name`` duplicates another background
                in the same template.
            pydantic.ValidationError: On unknown keys or invalid values.
        """
        data = TemplateNarrativeBackgroundUpdate(**kwargs)
        update_data = data.model_dump(exclude_unset=True)

        with self.database.session() as session:
            bg_row = session.get(
                TemplateNarrativeBackground,
                resource_id,
                options=[
                    selectinload(TemplateNarrativeBackground.outgoing_transitions),
                    selectinload(TemplateNarrativeBackground.incoming_transitions),
                ],
            )
            if bg_row is None:
                raise ResourceNotFoundError(
                    resource="TemplateNarrativeBackground",
                    resource_id=resource_id,
                )

            if "name" in update_data and update_data["name"] != bg_row.name:
                existing = session.scalar(
                    select(TemplateNarrativeBackground.id).where(
                        TemplateNarrativeBackground.template_narrative_id
                        == bg_row.template_narrative_id,
                        TemplateNarrativeBackground.name == update_data["name"],
                    )
                )
                if existing is not None:
                    raise InvalidOperationError(
                        f"TemplateNarrative id={bg_row.template_narrative_id} already has a "
                        f"background named {update_data['name']!r}."
                    )

            for field, value in update_data.items():
                setattr(bg_row, field, value)

            session.flush()
            return TemplateNarrativeBackgroundRetrieve.model_validate(bg_row)

    def delete(self, resource_id: int) -> None:
        """Delete a template narrative background and cascade its transitions.

        Blocked if the background is currently set as ``TemplateNarrative.initial_background_id``.

        Args:
            resource_id: Primary key of the ``TemplateNarrativeBackground`` to delete.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            InvalidOperationError: If referenced as ``TemplateNarrative.initial_background_id``.
        """
        with self.database.session() as session:
            bg_row = session.get(TemplateNarrativeBackground, resource_id)
            if bg_row is None:
                raise ResourceNotFoundError(
                    resource="TemplateNarrativeBackground",
                    resource_id=resource_id,
                )

            template_narrative = session.get(
                TemplateNarrative,
                bg_row.template_narrative_id,
            )
            if (
                template_narrative is not None
                and template_narrative.initial_background_id == resource_id
            ):
                raise InvalidOperationError(
                    f"TemplateNarrativeBackground id={resource_id} cannot be deleted because "
                    f"it is set as initial_background_id for TemplateNarrative "
                    f"id={template_narrative.id}. Update initial_background_id first or delete the template."
                )

            session.delete(bg_row)

    # Transitions

    def create_transition(
        self,
        template_narrative_id: int,
        from_background_id: int,
        to_background_id: int,
        condition: str,
    ) -> TemplateNarrativeBackgroundTransitionRetrieve:
        """Create a directed transition between two backgrounds in the same template.

        Args:
            template_narrative_id: Parent ``TemplateNarrative`` ID.
            from_background_id: Source ``TemplateNarrativeBackground`` ID.
            to_background_id: Destination ``TemplateNarrativeBackground`` ID.
            condition: Transition condition description (1-500 chars).

        Returns:
            The created :class:`TemplateNarrativeBackgroundTransitionRetrieve` record.

        Raises:
            ResourceNotFoundError: If the template or either background does not exist.
            InvalidOperationError: If either background belongs to another template or the
                transition pair already exists.
            pydantic.ValidationError: If IDs are invalid/identical or ``condition`` fails validation.
        """
        data = TemplateNarrativeBackgroundTransitionCreate(
            template_narrative_id=template_narrative_id,
            from_background_id=from_background_id,
            to_background_id=to_background_id,
            condition=condition,
        )

        with self.database.session() as session:
            template_narrative = session.get(TemplateNarrative, template_narrative_id)
            if template_narrative is None:
                raise ResourceNotFoundError(
                    resource="TemplateNarrative",
                    resource_id=template_narrative_id,
                )

            from_bg = session.get(TemplateNarrativeBackground, from_background_id)
            if from_bg is None:
                raise ResourceNotFoundError(
                    resource="TemplateNarrativeBackground",
                    resource_id=from_background_id,
                )

            to_bg = session.get(TemplateNarrativeBackground, to_background_id)
            if to_bg is None:
                raise ResourceNotFoundError(
                    resource="TemplateNarrativeBackground",
                    resource_id=to_background_id,
                )

            if (
                from_bg.template_narrative_id != template_narrative_id
                or to_bg.template_narrative_id != template_narrative_id
            ):
                raise InvalidOperationError(
                    "Both from_background_id and to_background_id must belong to the same TemplateNarrative."
                )

            existing = session.scalar(
                select(TemplateNarrativeBackgroundTransition).where(
                    TemplateNarrativeBackgroundTransition.from_background_id == from_background_id,
                    TemplateNarrativeBackgroundTransition.to_background_id == to_background_id,
                )
            )
            if existing is not None:
                raise InvalidOperationError(
                    f"A transition from TemplateNarrativeBackground id={from_background_id} "
                    f"to id={to_background_id} already exists."
                )

            tr_row = TemplateNarrativeBackgroundTransition(**data.model_dump())
            session.add(tr_row)
            session.flush()
            return TemplateNarrativeBackgroundTransitionRetrieve.model_validate(tr_row)

    def get_transition(
        self,
        resource_id: int,
    ) -> TemplateNarrativeBackgroundTransitionRetrieve:
        """Fetch a template narrative background transition by ID.

        Args:
            resource_id: Primary key of the ``TemplateNarrativeBackgroundTransition``.

        Returns:
            The matching :class:`TemplateNarrativeBackgroundTransitionRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        with self.database.session() as session:
            tr_row = session.get(TemplateNarrativeBackgroundTransition, resource_id)
            if tr_row is None:
                raise ResourceNotFoundError(
                    resource="TemplateNarrativeBackgroundTransition",
                    resource_id=resource_id,
                )
            return TemplateNarrativeBackgroundTransitionRetrieve.model_validate(tr_row)

    def list_transitions(
        self,
        template_narrative_id: int,
        from_background_id: int | None = None,
        to_background_id: int | None = None,
    ) -> list[TemplateNarrativeBackgroundTransitionList]:
        """List transitions in a template narrative ordered by ID.

        Args:
            template_narrative_id: Parent ``TemplateNarrative`` ID.
            from_background_id: Optional source background ID filter.
            to_background_id: Optional destination background ID filter.

        Returns:
            Ordered list of matching :class:`TemplateNarrativeBackgroundTransitionList` records.

        Raises:
            ResourceNotFoundError: If the template or a filtered background ID does not exist.
            InvalidOperationError: If a filtered background belongs to another template.
        """
        with self.database.session() as session:
            template_narrative = session.get(TemplateNarrative, template_narrative_id)
            if template_narrative is None:
                raise ResourceNotFoundError(
                    resource="TemplateNarrative",
                    resource_id=template_narrative_id,
                )

            statement = select(TemplateNarrativeBackgroundTransition).where(
                TemplateNarrativeBackgroundTransition.template_narrative_id
                == template_narrative_id
            )

            if from_background_id is not None:
                from_bg = session.get(TemplateNarrativeBackground, from_background_id)
                if from_bg is None:
                    raise ResourceNotFoundError(
                        resource="TemplateNarrativeBackground",
                        resource_id=from_background_id,
                    )
                if from_bg.template_narrative_id != template_narrative_id:
                    raise InvalidOperationError(
                        "from_background_id does not belong to the specified TemplateNarrative."
                    )
                statement = statement.where(
                    TemplateNarrativeBackgroundTransition.from_background_id
                    == from_background_id
                )

            if to_background_id is not None:
                to_bg = session.get(TemplateNarrativeBackground, to_background_id)
                if to_bg is None:
                    raise ResourceNotFoundError(
                        resource="TemplateNarrativeBackground",
                        resource_id=to_background_id,
                    )
                if to_bg.template_narrative_id != template_narrative_id:
                    raise InvalidOperationError(
                        "to_background_id does not belong to the specified TemplateNarrative."
                    )
                statement = statement.where(
                    TemplateNarrativeBackgroundTransition.to_background_id
                    == to_background_id
                )

            statement = statement.order_by(TemplateNarrativeBackgroundTransition.id)
            rows = session.scalars(statement).all()
            return [
                TemplateNarrativeBackgroundTransitionList.model_validate(row)
                for row in rows
            ]

    def update_transition(
        self,
        resource_id: int,
        **kwargs,
    ) -> TemplateNarrativeBackgroundTransitionRetrieve:
        """Partially update a template narrative background transition (authoring only).

        Args:
            resource_id: Primary key of the ``TemplateNarrativeBackgroundTransition`` to update.
            **kwargs: Fields accepted by :class:`TemplateNarrativeBackgroundTransitionUpdate`.

        Returns:
            The updated :class:`TemplateNarrativeBackgroundTransitionRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            pydantic.ValidationError: On unknown keys or invalid values.
        """
        data = TemplateNarrativeBackgroundTransitionUpdate(**kwargs)
        update_data = data.model_dump(exclude_unset=True)

        with self.database.session() as session:
            tr_row = session.get(TemplateNarrativeBackgroundTransition, resource_id)
            if tr_row is None:
                raise ResourceNotFoundError(
                    resource="TemplateNarrativeBackgroundTransition",
                    resource_id=resource_id,
                )

            for field, value in update_data.items():
                setattr(tr_row, field, value)

            session.flush()
            return TemplateNarrativeBackgroundTransitionRetrieve.model_validate(tr_row)

    def delete_transition(self, resource_id: int) -> None:
        """Delete a template narrative background transition by ID.

        Args:
            resource_id: Primary key of the ``TemplateNarrativeBackgroundTransition`` to delete.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        with self.database.session() as session:
            tr_row = session.get(TemplateNarrativeBackgroundTransition, resource_id)
            if tr_row is None:
                raise ResourceNotFoundError(
                    resource="TemplateNarrativeBackgroundTransition",
                    resource_id=resource_id,
                )
            session.delete(tr_row)
