import logging

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from narrative_engine.domain.database import Database
from narrative_engine.domain.models import SessionCharacter, SessionNarrative, SessionDialogue
from narrative_engine.domain.schemas.session_character import (
    SessionCharacterCreate,
    SessionCharacterList,
    SessionCharacterMemoryCompactionUpdate,
    SessionCharacterRetrieve,
    SessionCharacterUpdate,
)
from narrative_engine.exceptions import ResourceNotFoundError, InvalidOperationError


logger = logging.getLogger(__name__)


class SessionCharacterService:
    def __init__(self, database: Database):
        self.database = database

    def create(
        self,
        session_narrative_id: int,
        name: str,
        background_description: str,
        status: str
    ) -> SessionCharacterRetrieve:
        data = SessionCharacterCreate(
            session_narrative_id=session_narrative_id,
            name=name,
            background_description=background_description,
            status=status
        )

        character = SessionCharacter(**data.model_dump())

        with self.database.session() as session:
            if session.get(SessionNarrative, session_narrative_id) is None:
                raise ResourceNotFoundError(
                    resource="SessionNarrative",
                    resource_id=session_narrative_id,
                )
            session.add(character)
            session.flush()

            result = SessionCharacterRetrieve.model_validate(
                character
            )

        return result

    def get(self, id: int) -> SessionCharacterRetrieve:
        with self.database.session() as session:
            character = session.get(
                SessionCharacter,
                id,
                options=[
                    selectinload(SessionCharacter.opinions_to_others),
                    selectinload(SessionCharacter.opinions_from_others)
                ],
            )

            if character is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacter",
                    resource_id=id
                )

            return SessionCharacterRetrieve.model_validate(
                character
            )

    def list(
        self,
        search_term: str | None = None,
        session_narrative_id: int | None = None
    ) -> list[SessionCharacterList]:

        statement = select(SessionCharacter)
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
            characters = session.scalars(statement).all()

            return [
                SessionCharacterList.model_validate(character)
                for character in characters
            ]

    def update(
        self,
        id: int,
        **kwargs
    ) -> SessionCharacterRetrieve:

        data = SessionCharacterUpdate(**kwargs)
        update_data = data.model_dump(exclude_unset=True)

        with self.database.session() as session:
            character = session.get(
                SessionCharacter,
                id,
                options=[
                    selectinload(SessionCharacter.opinions_to_others),
                    selectinload(SessionCharacter.opinions_from_others)
                ],
            )

            if character is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacter",
                    resource_id=id
                )

            for field, value in update_data.items():
                setattr(character, field, value)

            session.flush()

            return SessionCharacterRetrieve.model_validate(
                character
            )

    def update_memory_compaction(
        self,
        id: int,
        memory_cutoff_index: int,
        pre_cutoff_memory_summary: str | None,
    ) -> SessionCharacterRetrieve:
        """Atomically update memory cutoff index and pre-cutoff memory summary.

        Warning:
            Both ``pre_cutoff_memory_summary`` and ``memory_cutoff_index``
            affect the context passed to the LLM and cannot be modified through
            :meth:`update`. In particular, arbitrarily changing
            ``memory_cutoff_index`` can misalign ``pre_cutoff_memory_summary``
            with the verbatim character memories (causing missing, duplicated,
            or over-budget context) and degrade LLM response quality; a warning
            log is emitted whenever ``memory_cutoff_index`` changes.
        """
        data = SessionCharacterMemoryCompactionUpdate(
            memory_cutoff_index=memory_cutoff_index,
            pre_cutoff_memory_summary=pre_cutoff_memory_summary,
        )

        with self.database.session() as session:
            character = session.get(
                SessionCharacter,
                id,
                options=[
                    selectinload(SessionCharacter.opinions_to_others),
                    selectinload(SessionCharacter.opinions_from_others),
                ],
            )

            if character is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacter",
                    resource_id=id,
                )

            previous_cutoff = character.memory_cutoff_index
            character.memory_cutoff_index = data.memory_cutoff_index
            character.pre_cutoff_memory_summary = data.pre_cutoff_memory_summary

            session.flush()

            if previous_cutoff != data.memory_cutoff_index:
                logger.warning(
                    "SessionCharacter %s memory_cutoff_index changed (%s -> %s). "
                    "Arbitrarily modifying memory_cutoff_index may desynchronize "
                    "pre_cutoff_memory_summary from character memories and degrade LLM response quality.",
                    id,
                    previous_cutoff,
                    data.memory_cutoff_index,
                )

            return SessionCharacterRetrieve.model_validate(
                character
            )

    def delete(self, id: int) -> None:
        with self.database.session() as session:
            character = session.get(SessionCharacter, id)

            if character is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacter",
                    resource_id=id
                )

            # Reject before scheduling any deletion; preserve all story history.
            # The deferred FK remains the database-level integrity safeguard.
            referenced = session.scalar(
                select(SessionDialogue.id)
                .where(SessionDialogue.speaker_id == id)
                .limit(1)
            )
            if referenced is not None:
                raise InvalidOperationError(
                    f"Session character {id} cannot be deleted because a dialogue references it."
                )
            session.delete(character)
