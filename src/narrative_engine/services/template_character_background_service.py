"""Authoring CRUD service for template character backgrounds and transitions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sqlalchemy import or_, select
from sqlalchemy.orm import selectinload

from narrative_engine.domain.database import Database
from narrative_engine.domain.models import (
    TemplateCharacter,
    TemplateCharacterBackground,
    TemplateCharacterBackgroundTransition,
)
from narrative_engine.domain.schemas.template_character_background import (
    TemplateCharacterBackgroundCreate,
    TemplateCharacterBackgroundGraphResult,
    TemplateCharacterBackgroundGraphSpec,
    TemplateCharacterBackgroundList,
    TemplateCharacterBackgroundNodeSpec,
    TemplateCharacterBackgroundRetrieve,
    TemplateCharacterBackgroundTransitionCreate,
    TemplateCharacterBackgroundTransitionList,
    TemplateCharacterBackgroundTransitionRetrieve,
    TemplateCharacterBackgroundTransitionSpec,
    TemplateCharacterBackgroundTransitionUpdate,
    TemplateCharacterBackgroundUpdate,
)
from narrative_engine.exceptions import InvalidOperationError, ResourceNotFoundError


class TemplateCharacterBackgroundService:
    """Authoring CRUD service for :class:`TemplateCharacterBackground` and its transitions."""

    def __init__(self, database: Database):
        """Initialize the service with a database manager.

        Args:
            database: Active :class:`Database` instance.
        """
        self.database = database

    def create_graph(
        self,
        template_character_id: int,
        graph: TemplateCharacterBackgroundGraphSpec | None = None,
        *,
        backgrounds: Sequence[TemplateCharacterBackgroundNodeSpec | dict[str, Any]] | None = None,
        transitions: Sequence[TemplateCharacterBackgroundTransitionSpec | dict[str, Any]] | None = None,
        initial_name: str | None = None,
    ) -> TemplateCharacterBackgroundGraphResult:
        """Atomically create multiple template character backgrounds and transitions in one transaction.

        Supply either a pre-built ``graph`` (:class:`TemplateCharacterBackgroundGraphSpec`,
        e.g. from ``TemplateCharacterBackgroundGraphSpec.builder()``) or keyword arguments
        ``backgrounds`` (and optional ``transitions`` / ``initial_name``).

        Args:
            template_character_id: Parent ``TemplateCharacter`` ID.
            graph: Pre-validated :class:`TemplateCharacterBackgroundGraphSpec`.
            backgrounds: Sequence of node specs or dicts with ``name``, ``background``,
                and optional ``available_emotions``.
            transitions: Optional sequence of transition specs or dicts with ``from_name``,
                ``to_name``, and ``condition``.
            initial_name: Optional node name to assign as ``TemplateCharacter.initial_background_id``.

        Returns:
            :class:`TemplateCharacterBackgroundGraphResult` with created backgrounds,
            transitions, and a ``background_ids_by_name`` lookup map.

        Raises:
            ResourceNotFoundError: If ``template_character_id`` does not exist.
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
            spec = TemplateCharacterBackgroundGraphSpec.model_validate(
                {
                    "backgrounds": list(backgrounds),
                    "transitions": [] if transitions is None else list(transitions),
                    "initial_name": initial_name,
                }
            )
        else:
            spec = TemplateCharacterBackgroundGraphSpec.model_validate(graph)

        with self.database.session() as session:
            template_character = session.get(TemplateCharacter, template_character_id)
            if template_character is None:
                raise ResourceNotFoundError(
                    resource="TemplateCharacter",
                    resource_id=template_character_id,
                )

            existing_names = set(
                session.scalars(
                    select(TemplateCharacterBackground.name).where(
                        TemplateCharacterBackground.template_character_id == template_character_id
                    )
                ).all()
            )
            for node in spec.backgrounds:
                if node.name in existing_names:
                    raise InvalidOperationError(
                        f"TemplateCharacter id={template_character_id} already has a background "
                        f"named {node.name!r}."
                    )

            created_backgrounds: list[tuple[str, TemplateCharacterBackground]] = []
            for node in spec.backgrounds:
                bg_row = TemplateCharacterBackground(
                    template_character_id=template_character_id,
                    name=node.name,
                    background=node.background,
                    available_emotions=list(node.available_emotions),
                )
                session.add(bg_row)
                created_backgrounds.append((node.name, bg_row))

            session.flush()

            background_ids_by_name = {
                name: bg_row.id for name, bg_row in created_backgrounds
            }

            created_transitions: list[TemplateCharacterBackgroundTransition] = []
            for transition in spec.transitions:
                tr_row = TemplateCharacterBackgroundTransition(
                    template_character_id=template_character_id,
                    from_background_id=background_ids_by_name[transition.from_name],
                    to_background_id=background_ids_by_name[transition.to_name],
                    condition=transition.condition,
                )
                session.add(tr_row)
                created_transitions.append(tr_row)

            if spec.initial_name is not None:
                template_character.initial_background_id = background_ids_by_name[
                    spec.initial_name
                ]

            session.flush()

            created_bg_ids = [bg_row.id for _, bg_row in created_backgrounds]
            loaded_backgrounds = session.scalars(
                select(TemplateCharacterBackground)
                .where(TemplateCharacterBackground.id.in_(created_bg_ids))
                .options(
                    selectinload(TemplateCharacterBackground.outgoing_transitions),
                    selectinload(TemplateCharacterBackground.incoming_transitions),
                )
                .order_by(TemplateCharacterBackground.id)
            ).all()

            return TemplateCharacterBackgroundGraphResult(
                template_character_id=template_character_id,
                initial_background_id=template_character.initial_background_id,
                background_ids_by_name=background_ids_by_name,
                backgrounds=[
                    TemplateCharacterBackgroundRetrieve.model_validate(bg)
                    for bg in loaded_backgrounds
                ],
                transitions=[
                    TemplateCharacterBackgroundTransitionList.model_validate(tr)
                    for tr in created_transitions
                ],
            )

    def create(
        self,
        template_character_id: int,
        name: str,
        background: str,
        *,
        available_emotions: list[str] | None = None,
        set_as_initial: bool = False,
    ) -> TemplateCharacterBackgroundRetrieve:
        """Create a single background state under a character template.

        Args:
            template_character_id: Parent ``TemplateCharacter`` ID.
            name: Unique background state name within this character template (1-100 chars).
            background: Character background text (1-1000 chars).
            available_emotions: Optional list of allowed emotion/expression markers (each <=30 chars).
            set_as_initial: When ``True``, updates ``TemplateCharacter.initial_background_id``
                to the newly created background ID.

        Returns:
            The created :class:`TemplateCharacterBackgroundRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``template_character_id`` does not exist.
            InvalidOperationError: If ``name`` already exists on this character template.
            pydantic.ValidationError: If any field fails validation.
        """
        data = TemplateCharacterBackgroundCreate(
            template_character_id=template_character_id,
            name=name,
            background=background,
            available_emotions=(
                [] if available_emotions is None else list(available_emotions)
            ),
        )

        with self.database.session() as session:
            template_character = session.get(TemplateCharacter, template_character_id)
            if template_character is None:
                raise ResourceNotFoundError(
                    resource="TemplateCharacter",
                    resource_id=template_character_id,
                )

            existing = session.scalar(
                select(TemplateCharacterBackground.id).where(
                    TemplateCharacterBackground.template_character_id == template_character_id,
                    TemplateCharacterBackground.name == data.name,
                )
            )
            if existing is not None:
                raise InvalidOperationError(
                    f"TemplateCharacter id={template_character_id} already has a background "
                    f"named {data.name!r}."
                )

            bg_row = TemplateCharacterBackground(**data.model_dump())
            session.add(bg_row)
            session.flush()

            if set_as_initial:
                template_character.initial_background_id = bg_row.id
                session.flush()

            loaded = session.get(
                TemplateCharacterBackground,
                bg_row.id,
                options=[
                    selectinload(TemplateCharacterBackground.outgoing_transitions),
                    selectinload(TemplateCharacterBackground.incoming_transitions),
                ],
            )
            assert loaded is not None
            return TemplateCharacterBackgroundRetrieve.model_validate(loaded)

    def get(self, resource_id: int) -> TemplateCharacterBackgroundRetrieve:
        """Fetch a template character background by ID with its transitions.

        Args:
            resource_id: Primary key of the ``TemplateCharacterBackground``.

        Returns:
            The matching :class:`TemplateCharacterBackgroundRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        with self.database.session() as session:
            bg_row = session.get(
                TemplateCharacterBackground,
                resource_id,
                options=[
                    selectinload(TemplateCharacterBackground.outgoing_transitions),
                    selectinload(TemplateCharacterBackground.incoming_transitions),
                ],
            )
            if bg_row is None:
                raise ResourceNotFoundError(
                    resource="TemplateCharacterBackground",
                    resource_id=resource_id,
                )

            return TemplateCharacterBackgroundRetrieve.model_validate(bg_row)

    def list(
        self,
        template_character_id: int | None = None,
        search_term: str | None = None,
    ) -> list[TemplateCharacterBackgroundList]:
        """List template character backgrounds ordered by ID.

        Args:
            template_character_id: Optional parent ``TemplateCharacter`` ID filter.
            search_term: Optional substring filter matched against ``name`` or ``background``.

        Returns:
            Ordered list of matching :class:`TemplateCharacterBackgroundList` summaries.
        """
        statement = select(TemplateCharacterBackground)

        if template_character_id is not None:
            statement = statement.where(
                TemplateCharacterBackground.template_character_id == template_character_id
            )

        if search_term and search_term.strip():
            term = search_term.strip()
            statement = statement.where(
                or_(
                    TemplateCharacterBackground.name.contains(term),
                    TemplateCharacterBackground.background.contains(term),
                )
            )

        statement = statement.order_by(TemplateCharacterBackground.id)

        with self.database.session() as session:
            rows = session.scalars(statement).all()
            return [
                TemplateCharacterBackgroundList.model_validate(row)
                for row in rows
            ]

    def update(
        self,
        resource_id: int,
        **kwargs,
    ) -> TemplateCharacterBackgroundRetrieve:
        """Partially update a template character background (authoring only).

        Args:
            resource_id: Primary key of the ``TemplateCharacterBackground`` to update.
            **kwargs: Fields accepted by :class:`TemplateCharacterBackgroundUpdate`.

        Returns:
            The updated :class:`TemplateCharacterBackgroundRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            InvalidOperationError: If the new ``name`` duplicates another background
                on the same character template.
            pydantic.ValidationError: On unknown keys or invalid values.
        """
        data = TemplateCharacterBackgroundUpdate(**kwargs)
        update_data = data.model_dump(exclude_unset=True)

        with self.database.session() as session:
            bg_row = session.get(
                TemplateCharacterBackground,
                resource_id,
                options=[
                    selectinload(TemplateCharacterBackground.outgoing_transitions),
                    selectinload(TemplateCharacterBackground.incoming_transitions),
                ],
            )
            if bg_row is None:
                raise ResourceNotFoundError(
                    resource="TemplateCharacterBackground",
                    resource_id=resource_id,
                )

            if "name" in update_data and update_data["name"] != bg_row.name:
                existing = session.scalar(
                    select(TemplateCharacterBackground.id).where(
                        TemplateCharacterBackground.template_character_id
                        == bg_row.template_character_id,
                        TemplateCharacterBackground.name == update_data["name"],
                    )
                )
                if existing is not None:
                    raise InvalidOperationError(
                        f"TemplateCharacter id={bg_row.template_character_id} already has a "
                        f"background named {update_data['name']!r}."
                    )

            for field, value in update_data.items():
                setattr(bg_row, field, value)

            session.flush()
            return TemplateCharacterBackgroundRetrieve.model_validate(bg_row)

    def delete(self, resource_id: int) -> None:
        """Delete a template character background and cascade its transitions.

        Blocked if the background is currently set as ``TemplateCharacter.initial_background_id``.

        Args:
            resource_id: Primary key of the ``TemplateCharacterBackground`` to delete.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            InvalidOperationError: If referenced as ``TemplateCharacter.initial_background_id``.
        """
        with self.database.session() as session:
            bg_row = session.get(TemplateCharacterBackground, resource_id)
            if bg_row is None:
                raise ResourceNotFoundError(
                    resource="TemplateCharacterBackground",
                    resource_id=resource_id,
                )

            template_character = session.get(
                TemplateCharacter,
                bg_row.template_character_id,
            )
            if (
                template_character is not None
                and template_character.initial_background_id == resource_id
            ):
                raise InvalidOperationError(
                    f"TemplateCharacterBackground id={resource_id} cannot be deleted because "
                    f"it is set as initial_background_id for TemplateCharacter "
                    f"id={template_character.id}. Update initial_background_id first or delete the character template."
                )

            session.delete(bg_row)

    # Transitions

    def create_transition(
        self,
        template_character_id: int,
        from_background_id: int,
        to_background_id: int,
        condition: str,
    ) -> TemplateCharacterBackgroundTransitionRetrieve:
        """Create a directed transition between two backgrounds of the same template character.

        Args:
            template_character_id: Parent ``TemplateCharacter`` ID.
            from_background_id: Source ``TemplateCharacterBackground`` ID.
            to_background_id: Destination ``TemplateCharacterBackground`` ID.
            condition: Transition condition description (1-500 chars).

        Returns:
            The created :class:`TemplateCharacterBackgroundTransitionRetrieve` record.

        Raises:
            ResourceNotFoundError: If the character template or either background does not exist.
            InvalidOperationError: If either background belongs to another character template
                or the transition pair already exists.
            pydantic.ValidationError: If IDs are invalid/identical or ``condition`` fails validation.
        """
        data = TemplateCharacterBackgroundTransitionCreate(
            template_character_id=template_character_id,
            from_background_id=from_background_id,
            to_background_id=to_background_id,
            condition=condition,
        )

        with self.database.session() as session:
            template_character = session.get(TemplateCharacter, template_character_id)
            if template_character is None:
                raise ResourceNotFoundError(
                    resource="TemplateCharacter",
                    resource_id=template_character_id,
                )

            from_bg = session.get(TemplateCharacterBackground, from_background_id)
            if from_bg is None:
                raise ResourceNotFoundError(
                    resource="TemplateCharacterBackground",
                    resource_id=from_background_id,
                )

            to_bg = session.get(TemplateCharacterBackground, to_background_id)
            if to_bg is None:
                raise ResourceNotFoundError(
                    resource="TemplateCharacterBackground",
                    resource_id=to_background_id,
                )

            if (
                from_bg.template_character_id != template_character_id
                or to_bg.template_character_id != template_character_id
            ):
                raise InvalidOperationError(
                    "Both from_background_id and to_background_id must belong to the same TemplateCharacter."
                )

            existing = session.scalar(
                select(TemplateCharacterBackgroundTransition).where(
                    TemplateCharacterBackgroundTransition.from_background_id == from_background_id,
                    TemplateCharacterBackgroundTransition.to_background_id == to_background_id,
                )
            )
            if existing is not None:
                raise InvalidOperationError(
                    f"A transition from TemplateCharacterBackground id={from_background_id} "
                    f"to id={to_background_id} already exists."
                )

            tr_row = TemplateCharacterBackgroundTransition(**data.model_dump())
            session.add(tr_row)
            session.flush()
            return TemplateCharacterBackgroundTransitionRetrieve.model_validate(tr_row)

    def get_transition(
        self,
        resource_id: int,
    ) -> TemplateCharacterBackgroundTransitionRetrieve:
        """Fetch a template character background transition by ID.

        Args:
            resource_id: Primary key of the ``TemplateCharacterBackgroundTransition``.

        Returns:
            The matching :class:`TemplateCharacterBackgroundTransitionRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        with self.database.session() as session:
            tr_row = session.get(TemplateCharacterBackgroundTransition, resource_id)
            if tr_row is None:
                raise ResourceNotFoundError(
                    resource="TemplateCharacterBackgroundTransition",
                    resource_id=resource_id,
                )
            return TemplateCharacterBackgroundTransitionRetrieve.model_validate(tr_row)

    def list_transitions(
        self,
        template_character_id: int,
        from_background_id: int | None = None,
        to_background_id: int | None = None,
    ) -> list[TemplateCharacterBackgroundTransitionList]:
        """List transitions in a template character ordered by ID.

        Args:
            template_character_id: Parent ``TemplateCharacter`` ID.
            from_background_id: Optional source background ID filter.
            to_background_id: Optional destination background ID filter.

        Returns:
            Ordered list of matching :class:`TemplateCharacterBackgroundTransitionList` records.

        Raises:
            ResourceNotFoundError: If the character template or a filtered background ID does not exist.
            InvalidOperationError: If a filtered background belongs to another character template.
        """
        with self.database.session() as session:
            template_character = session.get(TemplateCharacter, template_character_id)
            if template_character is None:
                raise ResourceNotFoundError(
                    resource="TemplateCharacter",
                    resource_id=template_character_id,
                )

            statement = select(TemplateCharacterBackgroundTransition).where(
                TemplateCharacterBackgroundTransition.template_character_id
                == template_character_id
            )

            if from_background_id is not None:
                from_bg = session.get(TemplateCharacterBackground, from_background_id)
                if from_bg is None:
                    raise ResourceNotFoundError(
                        resource="TemplateCharacterBackground",
                        resource_id=from_background_id,
                    )
                if from_bg.template_character_id != template_character_id:
                    raise InvalidOperationError(
                        "from_background_id does not belong to the specified TemplateCharacter."
                    )
                statement = statement.where(
                    TemplateCharacterBackgroundTransition.from_background_id
                    == from_background_id
                )

            if to_background_id is not None:
                to_bg = session.get(TemplateCharacterBackground, to_background_id)
                if to_bg is None:
                    raise ResourceNotFoundError(
                        resource="TemplateCharacterBackground",
                        resource_id=to_background_id,
                    )
                if to_bg.template_character_id != template_character_id:
                    raise InvalidOperationError(
                        "to_background_id does not belong to the specified TemplateCharacter."
                    )
                statement = statement.where(
                    TemplateCharacterBackgroundTransition.to_background_id
                    == to_background_id
                )

            statement = statement.order_by(TemplateCharacterBackgroundTransition.id)
            rows = session.scalars(statement).all()
            return [
                TemplateCharacterBackgroundTransitionList.model_validate(row)
                for row in rows
            ]

    def update_transition(
        self,
        resource_id: int,
        **kwargs,
    ) -> TemplateCharacterBackgroundTransitionRetrieve:
        """Partially update a template character background transition (authoring only).

        Args:
            resource_id: Primary key of the ``TemplateCharacterBackgroundTransition`` to update.
            **kwargs: Fields accepted by :class:`TemplateCharacterBackgroundTransitionUpdate`.

        Returns:
            The updated :class:`TemplateCharacterBackgroundTransitionRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            pydantic.ValidationError: On unknown keys or invalid values.
        """
        data = TemplateCharacterBackgroundTransitionUpdate(**kwargs)
        update_data = data.model_dump(exclude_unset=True)

        with self.database.session() as session:
            tr_row = session.get(TemplateCharacterBackgroundTransition, resource_id)
            if tr_row is None:
                raise ResourceNotFoundError(
                    resource="TemplateCharacterBackgroundTransition",
                    resource_id=resource_id,
                )

            for field, value in update_data.items():
                setattr(tr_row, field, value)

            session.flush()
            return TemplateCharacterBackgroundTransitionRetrieve.model_validate(tr_row)

    def delete_transition(self, resource_id: int) -> None:
        """Delete a template character background transition by ID.

        Args:
            resource_id: Primary key of the ``TemplateCharacterBackgroundTransition`` to delete.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        with self.database.session() as session:
            tr_row = session.get(TemplateCharacterBackgroundTransition, resource_id)
            if tr_row is None:
                raise ResourceNotFoundError(
                    resource="TemplateCharacterBackgroundTransition",
                    resource_id=resource_id,
                )
            session.delete(tr_row)
