"""CRUD and story-compaction service for playable session narratives."""

import logging

from sqlalchemy import select
from sqlalchemy.orm import joinedload, selectinload

from narrative_engine.domain.database import Database
from narrative_engine.domain.models import (
    SessionCharacter,
    SessionCharacterBackground,
    SessionCharacterBackgroundTransition,
    SessionNarrative,
    SessionNarrativeBackground,
    SessionNarrativeBackgroundTransition,
    TemplateCharacter,
    TemplateNarrative,
)
from narrative_engine.domain.schemas.session_narrative import (
    SessionNarrativeCreate,
    SessionNarrativeList,
    SessionNarrativeRetrieve,
    SessionNarrativeStoryCompactionUpdate,
    SessionNarrativeUpdate,
)
from narrative_engine.exceptions import InvalidOperationError, ResourceNotFoundError


logger = logging.getLogger(__name__)


class SessionNarrativeService:
    """CRUD and compaction service for :class:`SessionNarrative` records."""

    def __init__(self, database: Database):
        """Initialize the service with a database manager.

        Args:
            database: Active :class:`Database` instance.
        """
        self.database = database

    def create(
            self,
            template_narrative_id: int,
            title: str | None = None,
            user_note: str | None = None,
            current_backdrop: str | None = None,
    ) -> SessionNarrativeRetrieve:
        """Create a playable session narrative snapshot from a template and clone its characters.

        Args:
            template_narrative_id: Source ``TemplateNarrative`` ID.
            title: Optional session title (1-100 chars); defaults to template ``name``.
            user_note: Optional user-authored guidance injected into prompts.
            current_backdrop: Optional initial backdrop marker for the session (<=30 chars).

        Returns:
            The created :class:`SessionNarrativeRetrieve` snapshot with cloned characters.

        Raises:
            ResourceNotFoundError: If ``template_narrative_id`` does not exist.
            InvalidOperationError: If the template or any template character lacks an
                ``initial_background_id``.
            pydantic.ValidationError: If any field fails validation.
        """
        with self.database.session() as session:
            template_narrative = session.get(
                TemplateNarrative,
                template_narrative_id,
                options=[
                    selectinload(TemplateNarrative.template_characters).options(
                        selectinload(TemplateCharacter.character_backgrounds),
                        selectinload(TemplateCharacter.character_background_transitions),
                    ),
                    selectinload(TemplateNarrative.narrative_backgrounds),
                    selectinload(TemplateNarrative.narrative_background_transitions),
                ],
            )

            if template_narrative is None:
                raise ResourceNotFoundError(
                    resource="TemplateNarrative",
                    resource_id=template_narrative_id,
                )

            if template_narrative.initial_background_id is None:
                raise InvalidOperationError(
                    f"TemplateNarrative id={template_narrative_id} has no initial_background_id "
                    "configured. Create a template background and set initial_background_id "
                    "before creating a session."
                )

            for template_character in template_narrative.template_characters:
                if template_character.initial_background_id is None:
                    raise InvalidOperationError(
                        f"TemplateCharacter id={template_character.id} ({template_character.name!r}) "
                        "has no initial_background_id configured. Create a template character "
                        "background and set initial_background_id before creating a session."
                    )

            data = SessionNarrativeCreate(
                template_narrative_id=template_narrative_id,
                title=title if title is not None else template_narrative.name,
                situation=template_narrative.initial_situation,
                user_note=user_note,
                current_backdrop=current_backdrop,
            )

            character_pairs: list[tuple[TemplateCharacter, SessionCharacter]] = []
            for template_character in template_narrative.template_characters:
                session_character = SessionCharacter(
                    name=template_character.name,
                    status=template_character.initial_status,
                )
                character_pairs.append((template_character, session_character))

            session_narrative = SessionNarrative(
                **data.model_dump(),
                session_characters=[
                    session_character for _, session_character in character_pairs
                ],
            )

            session.add(session_narrative)
            session.flush()

            cloned_backgrounds: list[tuple[int, SessionNarrativeBackground]] = []
            for template_bg in template_narrative.narrative_backgrounds:
                session_bg = SessionNarrativeBackground(
                    session_narrative_id=session_narrative.id,
                    name=template_bg.name,
                    background=template_bg.background,
                    available_backdrops=list(template_bg.available_backdrops),
                )
                session.add(session_bg)
                cloned_backgrounds.append((template_bg.id, session_bg))

            cloned_char_bg_records: list[
                tuple[TemplateCharacter, SessionCharacter, list[tuple[int, SessionCharacterBackground]]]
            ] = []
            for template_character, session_character in character_pairs:
                char_cloned_bgs: list[tuple[int, SessionCharacterBackground]] = []
                for template_char_bg in template_character.character_backgrounds:
                    session_char_bg = SessionCharacterBackground(
                        session_character_id=session_character.id,
                        name=template_char_bg.name,
                        background=template_char_bg.background,
                        available_emotions=list(template_char_bg.available_emotions),
                    )
                    session.add(session_char_bg)
                    char_cloned_bgs.append((template_char_bg.id, session_char_bg))
                cloned_char_bg_records.append(
                    (template_character, session_character, char_cloned_bgs)
                )

            session.flush()

            bg_id_map = {
                template_bg_id: session_bg.id
                for template_bg_id, session_bg in cloned_backgrounds
            }
            if template_narrative.initial_background_id not in bg_id_map:
                raise InvalidOperationError(
                    f"TemplateNarrative id={template_narrative_id} initial_background_id="
                    f"{template_narrative.initial_background_id} does not match any template background."
                )

            for template_tr in template_narrative.narrative_background_transitions:
                session.add(
                    SessionNarrativeBackgroundTransition(
                        session_narrative_id=session_narrative.id,
                        from_background_id=bg_id_map[template_tr.from_background_id],
                        to_background_id=bg_id_map[template_tr.to_background_id],
                        condition=template_tr.condition,
                    )
                )

            session_narrative.background_id = bg_id_map[
                template_narrative.initial_background_id
            ]

            for template_character, session_character, char_cloned_bgs in cloned_char_bg_records:
                char_bg_id_map = {
                    template_bg_id: session_char_bg.id
                    for template_bg_id, session_char_bg in char_cloned_bgs
                }
                assert template_character.initial_background_id is not None
                if template_character.initial_background_id not in char_bg_id_map:
                    raise InvalidOperationError(
                        f"TemplateCharacter id={template_character.id} initial_background_id="
                        f"{template_character.initial_background_id} does not match any template character background."
                    )

                for template_char_tr in template_character.character_background_transitions:
                    session.add(
                        SessionCharacterBackgroundTransition(
                            session_character_id=session_character.id,
                            from_background_id=char_bg_id_map[template_char_tr.from_background_id],
                            to_background_id=char_bg_id_map[template_char_tr.to_background_id],
                            condition=template_char_tr.condition,
                        )
                    )

                session_character.background_id = char_bg_id_map[
                    template_character.initial_background_id
                ]

            session.flush()

            session.expire(session_narrative, ["background", "session_characters"])
            loaded = session.get(
                SessionNarrative,
                session_narrative.id,
                options=[
                    selectinload(SessionNarrative.session_characters).joinedload(
                        SessionCharacter.background
                    ),
                    joinedload(SessionNarrative.background),
                ],
            )
            assert loaded is not None
            result = SessionNarrativeRetrieve.model_validate(loaded)

        return result

    def get(self, resource_id: int) -> SessionNarrativeRetrieve:
        """Fetch a session narrative by ID with its characters and current background.

        Args:
            resource_id: Primary key of the ``SessionNarrative``.

        Returns:
            The matching :class:`SessionNarrativeRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        with self.database.session() as session:
            session_narrative = session.get(
                SessionNarrative,
                resource_id,
                options=[
                    selectinload(SessionNarrative.session_characters).joinedload(
                        SessionCharacter.background
                    ),
                    joinedload(SessionNarrative.background),
                ]
            )

            if session_narrative is None:
                raise ResourceNotFoundError(
                    resource="SessionNarrative",
                    resource_id=resource_id
                )

            return SessionNarrativeRetrieve.model_validate(
                session_narrative
            )

    def list(
        self,
        search_term: str | None = None,
    ) -> list[SessionNarrativeList]:
        """List session narratives ordered by ID.

        Args:
            search_term: Optional substring filter matched against ``title``.

        Returns:
            Ordered list of matching :class:`SessionNarrativeList` summaries.
        """
        statement = select(SessionNarrative)

        if search_term and search_term.strip():
            statement = statement.where(
                SessionNarrative.title.contains(
                    search_term.strip()
                )
            )

        statement = statement.order_by(SessionNarrative.id)

        with self.database.session() as session:
            session_narratives = session.scalars(statement).all()

            return [
                SessionNarrativeList.model_validate(session_narrative)
                for session_narrative in session_narratives
            ]

    def update(
        self,
        resource_id: int,
        **kwargs,
    ) -> SessionNarrativeRetrieve:
        """Partially update a session narrative.

        Args:
            resource_id: Primary key of the ``SessionNarrative`` to update.
            **kwargs: Fields accepted by :class:`SessionNarrativeUpdate`.

        Returns:
            The updated :class:`SessionNarrativeRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            pydantic.ValidationError: On unknown keys or invalid values.
        """
        data = SessionNarrativeUpdate(**kwargs)
        update_data = data.model_dump(exclude_unset=True)

        with self.database.session() as session:
            session_narrative = session.get(
                SessionNarrative,
                resource_id,
                options=[
                    selectinload(SessionNarrative.session_characters).joinedload(
                        SessionCharacter.background
                    ),
                    joinedload(SessionNarrative.background),
                ]
            )

            if session_narrative is None:
                raise ResourceNotFoundError(
                    resource="SessionNarrative",
                    resource_id=resource_id
                )

            for field, value in update_data.items():
                setattr(session_narrative, field, value)

            session.flush()

            return SessionNarrativeRetrieve.model_validate(session_narrative)

    def update_story_compaction(
        self,
        resource_id: int,
        story_cutoff_index: int,
        pre_cutoff_story_summary: str | None,
    ) -> SessionNarrativeRetrieve:
        """Atomically update ``story_cutoff_index`` and ``pre_cutoff_story_summary``.

        Not editable via :meth:`update`. Changing ``story_cutoff_index`` emits a
        warning log because misalignment with verbatim turns can degrade LLM output.

        Args:
            resource_id: Primary key of the ``SessionNarrative`` to update.
            story_cutoff_index: Non-negative compaction boundary turn index.
            pre_cutoff_story_summary: Consolidated summary before the cutoff, or ``None``.

        Returns:
            The updated :class:`SessionNarrativeRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            pydantic.ValidationError: If compaction fields fail validation.
        """
        data = SessionNarrativeStoryCompactionUpdate(
            story_cutoff_index=story_cutoff_index,
            pre_cutoff_story_summary=pre_cutoff_story_summary,
        )

        with self.database.session() as session:
            session_narrative = session.get(
                SessionNarrative,
                resource_id,
                options=[
                    selectinload(SessionNarrative.session_characters).joinedload(
                        SessionCharacter.background
                    ),
                    joinedload(SessionNarrative.background),
                ],
            )

            if session_narrative is None:
                raise ResourceNotFoundError(
                    resource="SessionNarrative",
                    resource_id=resource_id,
                )

            previous_cutoff = session_narrative.story_cutoff_index
            session_narrative.story_cutoff_index = data.story_cutoff_index
            session_narrative.pre_cutoff_story_summary = data.pre_cutoff_story_summary

            session.flush()

            if previous_cutoff != data.story_cutoff_index:
                logger.warning(
                    "SessionNarrative %s story_cutoff_index changed (%s -> %s). "
                    "Arbitrarily modifying story_cutoff_index may desynchronize "
                    "pre_cutoff_story_summary from turn history and degrade LLM response quality.",
                    resource_id,
                    previous_cutoff,
                    data.story_cutoff_index,
                )

            return SessionNarrativeRetrieve.model_validate(session_narrative)

    def delete(self, resource_id: int) -> None:
        """Delete a session narrative by ID, cascading to child session records.

        Args:
            resource_id: Primary key of the ``SessionNarrative`` to delete.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        with self.database.session() as session:
            session_narrative = session.get(SessionNarrative, resource_id)

            if session_narrative is None:
                raise ResourceNotFoundError(
                    resource="SessionNarrative",
                    resource_id=resource_id
                )

            session.delete(session_narrative)