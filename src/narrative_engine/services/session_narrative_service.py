import logging

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from narrative_engine.domain.database import Database
from narrative_engine.domain.models import TemplateNarrative, SessionNarrative, SessionCharacter
from narrative_engine.domain.schemas.session_narrative import (
    SessionNarrativeCreate,
    SessionNarrativeList,
    SessionNarrativeRetrieve,
    SessionNarrativeStoryCompactionUpdate,
    SessionNarrativeUpdate,
)
from narrative_engine.exceptions import ResourceNotFoundError


logger = logging.getLogger(__name__)


class SessionNarrativeService:
    def __init__(self, database: Database):
        self.database = database

    def create(
            self,
            template_narrative_id: int,
            title: str | None = None,
            user_note: str | None = None,
    ) -> SessionNarrativeRetrieve:

        with self.database.session() as session:
            template = session.get(
                TemplateNarrative,
                template_narrative_id,
                options=[
                    selectinload(
                        TemplateNarrative.template_characters
                    )
                ],
            )

            if template is None:
                raise ResourceNotFoundError(
                    resource="TemplateNarrative",
                    resource_id=template_narrative_id,
                )

            data = SessionNarrativeCreate(
                template_narrative_id=template_narrative_id,
                title=title if title is not None else template.name,
                world_description=template.world_description,
                situation=template.initial_situation,
                user_note=user_note,
            )

            session_narrative = SessionNarrative(
                **data.model_dump(),
                session_characters=[
                    SessionCharacter(
                        name=character.name,
                        background_description=character.background_description,
                        status=character.initial_status,
                    )
                    for character in template.template_characters
                ],
            )

            session.add(session_narrative)
            session.flush()

            result = SessionNarrativeRetrieve.model_validate(
                session_narrative
            )

        return result

    def get(self, id: int) -> SessionNarrativeRetrieve:
        with self.database.session() as session:
            session_narrative = session.get(
                SessionNarrative,
                id,
                options=[
                    selectinload(SessionNarrative.session_characters)
                ]
            )

            if session_narrative is None:
                raise ResourceNotFoundError(
                    resource="SessionNarrative",
                    resource_id=id
                )

            return SessionNarrativeRetrieve.model_validate(
                session_narrative
            )

    def list(
        self,
        search_term: str | None = None,
    ) -> list[SessionNarrativeList]:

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
        id: int,
        **kwargs,
    ) -> SessionNarrativeRetrieve:

        data = SessionNarrativeUpdate(**kwargs)
        update_data = data.model_dump(exclude_unset=True)

        with self.database.session() as session:
            session_narrative = session.get(
                SessionNarrative,
                id,
                options=[
                    selectinload(SessionNarrative.session_characters)
                ]
            )

            if session_narrative is None:
                raise ResourceNotFoundError(
                    resource="SessionNarrative",
                    resource_id=id
                )

            for field, value in update_data.items():
                setattr(session_narrative, field, value)

            session.flush()

            return SessionNarrativeRetrieve.model_validate(session_narrative)

    def update_story_compaction(
        self,
        id: int,
        story_cutoff_index: int,
        pre_cutoff_story_summary: str | None,
    ) -> SessionNarrativeRetrieve:
        """Atomically update story cutoff index and pre-cutoff story summary.

        Warning:
            Both ``pre_cutoff_story_summary`` and ``story_cutoff_index`` affect
            the context passed to the LLM and cannot be modified through
            :meth:`update`. In particular, arbitrarily changing
            ``story_cutoff_index`` can misalign ``pre_cutoff_story_summary``
            with the verbatim turn history (causing missing, duplicated, or
            over-budget context) and degrade LLM response quality; a warning log
            is emitted whenever ``story_cutoff_index`` changes.
        """
        data = SessionNarrativeStoryCompactionUpdate(
            story_cutoff_index=story_cutoff_index,
            pre_cutoff_story_summary=pre_cutoff_story_summary,
        )

        with self.database.session() as session:
            session_narrative = session.get(
                SessionNarrative,
                id,
                options=[
                    selectinload(SessionNarrative.session_characters)
                ],
            )

            if session_narrative is None:
                raise ResourceNotFoundError(
                    resource="SessionNarrative",
                    resource_id=id,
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
                    id,
                    previous_cutoff,
                    data.story_cutoff_index,
                )

            return SessionNarrativeRetrieve.model_validate(session_narrative)

    def delete(self, id: int) -> None:
        with self.database.session() as session:
            session_narrative = session.get(SessionNarrative, id)

            if session_narrative is None:
                raise ResourceNotFoundError(
                    resource="SessionNarrative",
                    resource_id=id
                )

            session.delete(session_narrative)