"""CRUD and memory-compaction service for playable session characters."""

from __future__ import annotations

from collections.abc import Sequence
import logging
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import joinedload, selectinload

from narrative_engine.domain.database import Database
from narrative_engine.domain.models import (
    SessionCharacter,
    SessionCharacterBackground,
    SessionCharacterBackgroundTransition,
    SessionDialogue,
    SessionNarrative,
)
from narrative_engine.domain.schemas.session_character import (
    SessionCharacterCreate,
    SessionCharacterList,
    SessionCharacterMemoryCompactionUpdate,
    SessionCharacterRetrieve,
    SessionCharacterUpdate,
)
from narrative_engine.domain.schemas.template_character_background import (
    TemplateCharacterBackgroundBase,
    TemplateCharacterBackgroundGraphSpec,
    TemplateCharacterBackgroundNodeSpec,
    TemplateCharacterBackgroundTransitionSpec,
)
from narrative_engine.exceptions import ResourceNotFoundError, InvalidOperationError


logger = logging.getLogger(__name__)


class SessionCharacterService:
    """CRUD and memory-compaction service for :class:`SessionCharacter` records."""

    def __init__(self, database: Database):
        """Initialize the service with a database manager.

        Args:
            database: Active :class:`Database` instance.
        """
        self.database = database

    def create(
        self,
        session_narrative_id: int,
        name: str,
        initial_background: str,
        status: str,
        initial_background_name: str = "default",
        available_emotions: list[str] | None = None,
        current_emotion: str | None = None,
    ) -> SessionCharacterRetrieve:
        """Add a character with a single immutable background snapshot to an existing session.

        Use this method when introducing a straightforward mid-story character that needs
        only one background description. For characters that require multiple dynamic
        background states and transition conditions, use
        :meth:`create_with_background_graph` instead.

        Once created, session character backgrounds are read-only snapshots and cannot be
        modified via :meth:`update` or :class:`SessionCharacterBackgroundService`.

        Args:
            session_narrative_id: Parent ``SessionNarrative`` ID.
            name: Character name (1-100 chars).
            initial_background: Initial character background description (1-1000 chars),
                stored as a read-only ``SessionCharacterBackground`` row.
            status: Current character state (<=500 chars).
            initial_background_name: Unique name for the initial background state (1-100 chars;
                defaults to ``"default"``).
            available_emotions: Optional list of allowed character emotion/expression markers
                for the initial background (each <=30 chars).
            current_emotion: Optional initial emotion/expression marker (<=30 chars).

        Returns:
            The created :class:`SessionCharacterRetrieve` with its initial background snapshot.

        Raises:
            ResourceNotFoundError: If ``session_narrative_id`` does not exist.
            pydantic.ValidationError: If any field fails validation.
        """
        data = SessionCharacterCreate(
            session_narrative_id=session_narrative_id,
            name=name,
            status=status,
            current_emotion=current_emotion,
        )
        background_data = TemplateCharacterBackgroundBase(
            name=initial_background_name,
            background=initial_background,
            available_emotions=(
                [] if available_emotions is None else list(available_emotions)
            ),
        )

        with self.database.session() as session:
            if session.get(SessionNarrative, session_narrative_id) is None:
                raise ResourceNotFoundError(
                    resource="SessionNarrative",
                    resource_id=session_narrative_id,
                )

            session_character = SessionCharacter(**data.model_dump())
            session.add(session_character)
            session.flush()

            bg_row = SessionCharacterBackground(
                session_character_id=session_character.id,
                name=background_data.name,
                background=background_data.background,
                available_emotions=list(background_data.available_emotions),
            )
            session.add(bg_row)
            session.flush()

            session_character.background_id = bg_row.id
            session.flush()

            session.expire(session_character, ["background"])
            loaded = session.get(
                SessionCharacter,
                session_character.id,
                options=[
                    joinedload(SessionCharacter.background),
                    selectinload(SessionCharacter.opinions_to_others),
                    selectinload(SessionCharacter.opinions_from_others),
                ],
            )
            assert loaded is not None
            result = SessionCharacterRetrieve.model_validate(loaded)

        return result

    def create_with_background_graph(
        self,
        session_narrative_id: int,
        name: str,
        status: str,
        graph: TemplateCharacterBackgroundGraphSpec | None = None,
        *,
        backgrounds: Sequence[TemplateCharacterBackgroundNodeSpec | dict[str, Any]] | None = None,
        transitions: Sequence[TemplateCharacterBackgroundTransitionSpec | dict[str, Any]] | None = None,
        initial_name: str | None = None,
        current_emotion: str | None = None,
    ) -> SessionCharacterRetrieve:
        """Atomically add a character with a multi-state dynamic background graph to an existing session.

        Use this method when adding an NPC or new character mid-session whose backstory
        should support multiple states and transition conditions. Pass either a pre-built
        ``graph`` (:class:`TemplateCharacterBackgroundGraphSpec`, e.g. from
        ``TemplateCharacterBackgroundGraphSpec.builder().add_background(..., is_initial=True)...build()``)
        or ``backgrounds`` / ``transitions`` / ``initial_name`` keyword arguments.

        Unlike template graph authoring, ``initial_name`` (or ``is_initial=True`` on one node)
        is **required** because an active ``SessionCharacter`` must immediately reference a
        valid starting ``SessionCharacterBackground``. Once created, the character's
        backgrounds and transitions are read-only snapshots.

        Args:
            session_narrative_id: Parent ``SessionNarrative`` ID.
            name: Character name (1-100 chars).
            status: Current character state (<=500 chars).
            graph: Pre-built :class:`TemplateCharacterBackgroundGraphSpec` with ``initial_name`` set.
            backgrounds: Sequence of node specs or dicts with ``name``, ``background``,
                and optional ``available_emotions``.
            transitions: Optional sequence of transition specs or dicts with ``from_name``,
                ``to_name``, and ``condition``.
            initial_name: Required node name (when not using ``graph``) selecting the active starting background.
            current_emotion: Optional initial emotion/expression marker (<=30 chars).

        Returns:
            The created :class:`SessionCharacterRetrieve` with its starting background active.

        Raises:
            ResourceNotFoundError: If ``session_narrative_id`` does not exist.
            InvalidOperationError: If graph arguments are missing, ambiguous, or omit ``initial_name``.
            pydantic.ValidationError: If character fields or graph specification fail validation.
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

        if spec.initial_name is None:
            raise InvalidOperationError(
                "initial_name (or is_initial=True on a background node) is required when "
                "creating a SessionCharacter with a background graph."
            )

        data = SessionCharacterCreate(
            session_narrative_id=session_narrative_id,
            name=name,
            status=status,
            current_emotion=current_emotion,
        )

        with self.database.session() as session:
            if session.get(SessionNarrative, session_narrative_id) is None:
                raise ResourceNotFoundError(
                    resource="SessionNarrative",
                    resource_id=session_narrative_id,
                )

            session_character = SessionCharacter(**data.model_dump())
            session.add(session_character)
            session.flush()

            created_backgrounds: list[tuple[str, SessionCharacterBackground]] = []
            for node in spec.backgrounds:
                bg_row = SessionCharacterBackground(
                    session_character_id=session_character.id,
                    name=node.name,
                    background=node.background,
                    available_emotions=list(node.available_emotions),
                )
                session.add(bg_row)
                created_backgrounds.append((node.name, bg_row))

            session.flush()

            bg_id_by_name = {bg_name: bg_row.id for bg_name, bg_row in created_backgrounds}

            for transition in spec.transitions:
                session.add(
                    SessionCharacterBackgroundTransition(
                        session_character_id=session_character.id,
                        from_background_id=bg_id_by_name[transition.from_name],
                        to_background_id=bg_id_by_name[transition.to_name],
                        condition=transition.condition,
                    )
                )

            session_character.background_id = bg_id_by_name[spec.initial_name]
            session.flush()

            session.expire(session_character, ["background"])
            loaded = session.get(
                SessionCharacter,
                session_character.id,
                options=[
                    joinedload(SessionCharacter.background),
                    selectinload(SessionCharacter.opinions_to_others),
                    selectinload(SessionCharacter.opinions_from_others),
                ],
            )
            assert loaded is not None
            return SessionCharacterRetrieve.model_validate(loaded)

    def get(self, resource_id: int) -> SessionCharacterRetrieve:
        """Fetch a session character by ID with its current background and opinions.

        Args:
            resource_id: Primary key of the ``SessionCharacter``.

        Returns:
            The matching :class:`SessionCharacterRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        with self.database.session() as session:
            session_character = session.get(
                SessionCharacter,
                resource_id,
                options=[
                    joinedload(SessionCharacter.background),
                    selectinload(SessionCharacter.opinions_to_others),
                    selectinload(SessionCharacter.opinions_from_others)
                ],
            )

            if session_character is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacter",
                    resource_id=resource_id
                )

            return SessionCharacterRetrieve.model_validate(
                session_character
            )

    def list(
        self,
        search_term: str | None = None,
        session_narrative_id: int | None = None
    ) -> list[SessionCharacterList]:
        """List session characters ordered by ID.

        Args:
            search_term: Optional substring filter matched against ``name``.
            session_narrative_id: Optional ``SessionNarrative`` ID filter.

        Returns:
            Ordered list of matching :class:`SessionCharacterList` summaries.
        """
        statement = select(SessionCharacter).options(
            joinedload(SessionCharacter.background)
        )
        if session_narrative_id is not None:
            statement = statement.where(
                SessionCharacter.session_narrative_id == session_narrative_id
            )

        if search_term and search_term.strip():
            statement = statement.where(
                SessionCharacter.name.contains(
                    search_term.strip()
                )
            )

        statement = statement.order_by(SessionCharacter.id)

        with self.database.session() as session:
            session_characters = session.scalars(statement).all()

            return [
                SessionCharacterList.model_validate(session_character)
                for session_character in session_characters
            ]

    def update(
        self,
        resource_id: int,
        **kwargs
    ) -> SessionCharacterRetrieve:
        """Partially update a session character.

        Args:
            resource_id: Primary key of the ``SessionCharacter`` to update.
            **kwargs: Fields accepted by :class:`SessionCharacterUpdate`.

        Returns:
            The updated :class:`SessionCharacterRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            pydantic.ValidationError: On unknown keys or invalid values.
        """
        data = SessionCharacterUpdate(**kwargs)
        update_data = data.model_dump(exclude_unset=True)

        with self.database.session() as session:
            session_character = session.get(
                SessionCharacter,
                resource_id,
                options=[
                    joinedload(SessionCharacter.background),
                    selectinload(SessionCharacter.opinions_to_others),
                    selectinload(SessionCharacter.opinions_from_others)
                ],
            )

            if session_character is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacter",
                    resource_id=resource_id
                )

            for field, value in update_data.items():
                setattr(session_character, field, value)

            session.flush()

            return SessionCharacterRetrieve.model_validate(
                session_character
            )

    def update_memory_compaction(
        self,
        resource_id: int,
        memory_cutoff_index: int,
        pre_cutoff_memory_summary: str | None,
    ) -> SessionCharacterRetrieve:
        """Atomically update ``memory_cutoff_index`` and ``pre_cutoff_memory_summary``.

        Not editable via :meth:`update`. Changing ``memory_cutoff_index`` emits a
        warning log because misalignment with verbatim memories can degrade LLM output.

        Args:
            resource_id: Primary key of the ``SessionCharacter`` to update.
            memory_cutoff_index: Non-negative compaction boundary turn index.
            pre_cutoff_memory_summary: Consolidated memory summary before the cutoff, or ``None``.

        Returns:
            The updated :class:`SessionCharacterRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            pydantic.ValidationError: If compaction fields fail validation.
        """
        data = SessionCharacterMemoryCompactionUpdate(
            memory_cutoff_index=memory_cutoff_index,
            pre_cutoff_memory_summary=pre_cutoff_memory_summary,
        )

        with self.database.session() as session:
            session_character = session.get(
                SessionCharacter,
                resource_id,
                options=[
                    joinedload(SessionCharacter.background),
                    selectinload(SessionCharacter.opinions_to_others),
                    selectinload(SessionCharacter.opinions_from_others),
                ],
            )

            if session_character is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacter",
                    resource_id=resource_id,
                )

            previous_cutoff = session_character.memory_cutoff_index
            session_character.memory_cutoff_index = data.memory_cutoff_index
            session_character.pre_cutoff_memory_summary = data.pre_cutoff_memory_summary

            session.flush()

            if previous_cutoff != data.memory_cutoff_index:
                logger.warning(
                    "SessionCharacter %s memory_cutoff_index changed (%s -> %s). "
                    "Arbitrarily modifying memory_cutoff_index may desynchronize "
                    "pre_cutoff_memory_summary from character memories and degrade LLM response quality.",
                    resource_id,
                    previous_cutoff,
                    data.memory_cutoff_index,
                )

            return SessionCharacterRetrieve.model_validate(
                session_character
            )

    def delete(self, resource_id: int) -> None:
        """Delete a session character if no dialogue references it as speaker.

        Args:
            resource_id: Primary key of the ``SessionCharacter`` to delete.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            InvalidOperationError: If any ``SessionDialogue`` references this character as speaker.
        """
        with self.database.session() as session:
            session_character = session.get(SessionCharacter, resource_id)

            if session_character is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacter",
                    resource_id=resource_id
                )

            # Reject before scheduling any deletion; preserve all story history.
            # The deferred FK remains the database-level integrity safeguard.
            referenced = session.scalar(
                select(SessionDialogue.id)
                .where(SessionDialogue.speaker_id == resource_id)
                .limit(1)
            )
            if referenced is not None:
                raise InvalidOperationError(
                    f"Session character {resource_id} cannot be deleted because a dialogue references it."
                )
            session.delete(session_character)
