from typing import cast

from sqlalchemy import select, func
from sqlalchemy.orm import selectinload

from narrative_engine.domain.database import Database
from narrative_engine.domain.models import (
    SessionCharacter,
    SessionNarrative,
    SessionTurn, DialogueType, SessionDialogue, SessionCharacterOpinion, SessionCharacterMemory,
)
from narrative_engine.domain.schemas.llm_io import (
    CharacterUpdateResponse,
    DialogueOutput,
    StoryCreationResponse,
)
from narrative_engine.domain.schemas.session_character import SessionCharacterRetrieve
from narrative_engine.domain.schemas.session_character_memory import SessionCharacterMemoryCreate
from narrative_engine.domain.schemas.session_character_opinion import SessionCharacterOpinionCreate
from narrative_engine.domain.schemas.session_dialogue import SessionDialogueCreate
from narrative_engine.domain.schemas.session_turn import SessionTurnCreate, SessionTurnRetrieve
from narrative_engine.exceptions import ResourceNotFoundError, InvalidOperationError
from narrative_engine.prompts import PromptBuilder, PromptPack, resolve_prompt_pack
from narrative_engine.services.session_dialogue_service import SessionDialogueService


class LLMService:
    """Build localized LLM prompts, validation contexts, and persist generation results."""

    def __init__(
        self,
        database: Database,
        *,
        language: str | None = None,
        prompt_pack: PromptPack | None = None,
    ):
        self.database = database
        self.prompt_pack = resolve_prompt_pack(
            language=language,
            prompt_pack=prompt_pack,
        )
        self.prompt_builder = PromptBuilder(self.prompt_pack)

    @staticmethod
    def allowed_id_config_generator(
        allowed_ids: list[int] | None = None,
        prompt_pack: PromptPack | None = None,
    ) -> dict[str, object] | None:
        if allowed_ids is None and prompt_pack is None:
            return None

        context: dict[str, object] = {}
        if allowed_ids is not None:
            context["allowed_ids"] = set(allowed_ids)
        if prompt_pack is not None:
            context.update(
                {
                    "max_world_situation_length": prompt_pack.max_world_situation_length,
                    "max_character_status_length": prompt_pack.max_character_status_length,
                    "max_opinion_length": prompt_pack.max_opinion_length,
                    "max_turn_event_summary_length": prompt_pack.max_turn_event_summary_length,
                    "max_memory_length": prompt_pack.max_memory_length,
                }
            )
        return context

    def build_validation_context(
        self,
        allowed_ids: list[int] | None = None,
    ) -> dict[str, object] | None:
        """Build Pydantic validation context with allowed IDs and active locale length limits."""
        return self.allowed_id_config_generator(
            allowed_ids,
            prompt_pack=self.prompt_pack,
        )

    def create_story_prompt(
        self,
        session_narrative_id: int,
        user_input: str,
        return_allowed_ids: bool = False,
    ) -> tuple[list[int], str] | str:
        """Create a story-generation prompt from the current session state."""
        with self.database.session() as session:
            session_narrative = session.get(
                SessionNarrative,
                session_narrative_id,
                options=[
                    selectinload(SessionNarrative.session_characters).options(
                        selectinload(SessionCharacter.opinions_to_others),
                    ),
                    selectinload(SessionNarrative.session_turns)
                    .selectinload(SessionTurn.session_dialogues),
                ],
            )
            if session_narrative is None:
                raise ResourceNotFoundError(
                    resource="SessionNarrative",
                    resource_id=session_narrative_id,
                )

            character_ids, prompt = self.prompt_builder.build_story_prompt(
                session_narrative,
                user_input,
            )
            if return_allowed_ids:
                return character_ids, prompt
            return prompt

    def push_story_creation_result(
        self,
        session_narrative_id: int,
        user_input: str,
        creation_result: StoryCreationResponse
    ) -> SessionTurnRetrieve:
        with self.database.session() as session:
            session_turn = self._push_story_creation_result(
                session,
                session_narrative_id,
                user_input,
                creation_result,
            )
            return SessionTurnRetrieve.model_validate(session_turn)

    def push_story_and_character_updates(
        self,
        session_narrative_id: int,
        user_input: str,
        story_result: StoryCreationResponse,
        character_updates: list[tuple[int, CharacterUpdateResponse]],
    ) -> SessionTurnRetrieve:
        """Persist the new turn and all character updates in one transaction."""
        with self.database.session() as session:
            session_turn = self._push_story_creation_result(
                session,
                session_narrative_id,
                user_input,
                story_result,
            )

            for character_id, update_result in character_updates:
                self._push_character_update_result(
                    session,
                    character_id,
                    session_turn,
                    update_result,
                )

            session.flush()
            return SessionTurnRetrieve.model_validate(session_turn)

    @staticmethod
    def _push_story_creation_result(
        session,
        session_narrative_id: int,
        user_input: str,
        creation_result: StoryCreationResponse,
    ) -> SessionTurn:
        story = session.get(SessionNarrative, session_narrative_id)
        if story is None:
            raise ResourceNotFoundError(
                resource="SessionNarrative",
                resource_id=session_narrative_id,
            )

        next_turn_index = session.scalar(
            select(func.max(SessionTurn.turn_index)).where(
                SessionTurn.session_narrative_id == session_narrative_id
            )
        )
        session_turn_data = SessionTurnCreate(
            turn_index=(next_turn_index + 1) if next_turn_index is not None else 0,
            user_input=user_input,
            event_summary=creation_result.event_summary,
            session_narrative_id=session_narrative_id,
        )
        session_turn = SessionTurn(**session_turn_data.model_dump())
        session.add(session_turn)
        session.flush()

        for index, content in enumerate(creation_result.contents):
            dialogue_data = SessionDialogueCreate(
                session_turn_id=session_turn.id,
                content=content.content,
                position=index,
                kind=cast(DialogueType, cast(object, content.kind)),
                speaker_id=content.speaker_id if isinstance(content, DialogueOutput) else None,
            )
            SessionDialogueService.validate_speaker(
                session,
                session_turn,
                dialogue_data.speaker_id,
            )
            session.add(SessionDialogue(**dialogue_data.model_dump()))

        story.situation = creation_result.new_world_situation
        session.flush()
        return session_turn

    def create_character_update_prompt(
        self,
        session_character_id: int,
        story_result: StoryCreationResponse,
        return_allowed_ids: bool = False,
    ) -> tuple[list[int], str] | str:
        """Create a prompt to update one character from their perspective."""
        with self.database.session() as session:
            character = session.get(
                SessionCharacter,
                session_character_id,
                options=[
                    selectinload(SessionCharacter.opinions_to_others),
                    selectinload(
                        SessionCharacter.session_character_memories
                    ).selectinload(SessionCharacterMemory.session_turn),
                    selectinload(SessionCharacter.session_narrative).selectinload(
                        SessionNarrative.session_turns
                    ).selectinload(SessionTurn.session_dialogues),
                ],
            )
            if character is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacter",
                    resource_id=session_character_id,
                )

            other_character_ids, prompt = (
                self.prompt_builder.build_character_update_prompt(
                    character,
                    story_result,
                )
            )
            if return_allowed_ids:
                return other_character_ids, prompt
            return prompt

    def push_character_update_result(
        self,
        session_character_id: int,
        session_turn_id: int,
        creation_result: CharacterUpdateResponse
    ) -> SessionCharacterRetrieve:
        with self.database.session() as session:
            session_turn = session.get(
                SessionTurn,
                session_turn_id
            )
            if session_turn is None:
                raise ResourceNotFoundError(
                    resource="SessionTurn",
                    resource_id=session_turn_id,
                )

            character = self._push_character_update_result(
                session,
                session_character_id,
                session_turn,
                creation_result,
            )
            return SessionCharacterRetrieve.model_validate(character)

    @staticmethod
    def _push_character_update_result(
        session,
        session_character_id: int,
        session_turn: SessionTurn,
        creation_result: CharacterUpdateResponse,
    ) -> SessionCharacter:
        character = session.get(
            SessionCharacter,
            session_character_id,
            options=[selectinload(SessionCharacter.opinions_to_others)],
        )
        if character is None:
            raise ResourceNotFoundError(
                resource="SessionCharacter",
                resource_id=session_character_id,
            )

        if character.session_narrative_id != session_turn.session_narrative_id:
            raise InvalidOperationError(
                "The character update cannot be applied because the character and turn belong to different sessions.",
            )

        character.status = creation_result.new_status

        for alter_data in creation_result.opinion_alter.alter_data:
            opinion_to = next(
                (opinion for opinion in character.opinions_to_others
                 if opinion.to_character_id == alter_data.target_character_id),
                None,
            )

            if opinion_to is None:
                to_character = session.get(SessionCharacter, alter_data.target_character_id)
                if to_character is not None and to_character.session_narrative_id == character.session_narrative_id:
                    new_opinion_data = SessionCharacterOpinionCreate(
                        session_narrative_id=character.session_narrative_id,
                        from_character_id=session_character_id,
                        to_character_id=alter_data.target_character_id,
                        opinion=alter_data.new_opinion
                    )

                    new_opinion = SessionCharacterOpinion(**new_opinion_data.model_dump())
                    session.add(new_opinion)

                else:
                    raise InvalidOperationError(
                        f"The model returned target character ID {alter_data.target_character_id}, "
                        "which does not belong to the current session."
                    )
            else:
                opinion_to.opinion = alter_data.new_opinion

        new_memory_data = SessionCharacterMemoryCreate(
            session_character_id=session_character_id,
            session_turn_id=session_turn.id,
            memory=creation_result.new_memory
        )
        new_memory = SessionCharacterMemory(**new_memory_data.model_dump())
        session.add(new_memory)

        return character
