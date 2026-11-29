from typing import cast, Any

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
    NarrationOutput,
    StoryCreationResponse,
)
from narrative_engine.domain.schemas.session_character import SessionCharacterRetrieve
from narrative_engine.domain.schemas.session_character_memory import SessionCharacterMemoryCreate
from narrative_engine.domain.schemas.session_character_opinion import SessionCharacterOpinionCreate
from narrative_engine.domain.schemas.session_dialogue import SessionDialogueCreate
from narrative_engine.domain.schemas.session_turn import SessionTurnCreate, SessionTurnRetrieve
from narrative_engine.exceptions import ResourceNotFoundError, InvalidOperationError
from narrative_engine.services.session_dialogue_service import SessionDialogueService


class LLMService:
    """Build prompts for story and character-state generation."""

    def __init__(self, database: Database):
        self.database = database

    @staticmethod
    def allowed_id_config_generator(
            allowed_ids: list[int] | None = None,
    ):
        if allowed_ids is None:
            return None

        id_set = set(allowed_ids)
        return (
            {"allowed_ids": id_set}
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
                    selectinload(SessionNarrative.session_characters).selectinload(
                        SessionCharacter.opinions_to_others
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

            character_ids = [character.id for character in session_narrative.session_characters]
            character_text = "\n\n".join(
                character.to_prompt_text(
                    opinion_to_ids=[
                        character_id
                        for character_id in character_ids
                        if character_id != character.id
                    ]
                )
                for character in session_narrative.session_characters
            )
            history_text = "\n\n".join(
                turn.to_prompt_text(include_user_input=False)
                for turn in session_narrative.session_turns
            )
            allowed_id_pair = str(session_narrative.get_character_name_id_pairs())

            sections = [
                "아래 세계관의 현재 상태와 등장인물 정보를 바탕으로 이야기를 이어서 생성하라.",
                session_narrative.to_prompt_text(),
                "===등장인물 현재 상태===\n" + character_text,
                "===이전 이야기===\n" + (history_text or "(이전 이야기 없음)"),
                "===사용자 입력===\n" + user_input,
                "출력은 JSON 객체로 작성하고, 최상위 `contents` 배열에 순서대로 이야기 항목을, "
                "`new_world_situation` 문자열에 이번 사건 이후의 현재 상황을 넣어라.\n"
                "대사는 {\"kind\": \"Dialogue\", \"speaker_name\": 이름, \"speaker_id\": ID, \"content\": 내용} 형식, "
                "서술은 {\"kind\": \"Narration\", \"content\": 내용} 형식으로 작성하라. "
                "Dialogue는 해당 발화자의 이름과 ID를 정확히 사용하고, 인물의 발화가 아닌 서술은 Narration으로 작성하라.",
                "사용할 수 있는 ID 목록: " + allowed_id_pair
            ]

            if return_allowed_ids:
                return character_ids, "\n\n".join(sections)
            return "\n\n".join(sections)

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
                    selectinload(SessionCharacter.session_character_memories),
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

            story = character.session_narrative
            other_character_ids = [
                other.id
                for other in story.session_characters
                if other.id != character.id
            ]
            character_text = character.to_prompt_text(
                opinion_to_ids=other_character_ids,
                opinion_from_ids=None,
                enable_history=True
            )
            turns = story.session_turns
            history_parts = [
                turn.to_prompt_text(include_user_input=False)
                for turn in turns
            ]
            next_turn_index = max(
                (turn.turn_index for turn in turns),
                default=-1,
            ) + 1
            current_turn_lines = [f"===Turn {next_turn_index}==="]
            for content in story_result.contents:
                if isinstance(content, DialogueOutput):
                    content_text = f"[{content.speaker_name}(id:{content.speaker_id})] {content.content}"
                elif isinstance(content, NarrationOutput):
                    content_text = f"[{content.content}]"
                else:
                    raise InvalidOperationError(
                        f"Unsupported story content type: {type(content).__name__}"
                    )
                current_turn_lines.append(content_text)

            history_parts.append(
                "===이 시점을 기준으로 캐릭터의 상태를 변경하라===\n"
                + "\n".join(current_turn_lines)
            )
            history_text = "\n\n".join(history_parts) or "(이전 이야기 없음)"
            allowed_id_pair = str(story.get_character_name_id_pairs(exclude_ids=[session_character_id,]))

            return_text = "\n\n".join(
                [
                    "아래 세계관과 이야기의 흐름을 고려하여, 지정된 인물의 관점에서 현재 상태를 갱신하고, 이 인물이 이 사건을 어떻게 기억할지를 기록하라.",
                    story.to_prompt_text(),
                    "===상태를 갱신할 등장인물===\n" + character_text,
                    "===이전 이야기===\n" + history_text,
                    "이 인물이 직접 알 수 있는 정보만 사용하라. 다른 인물들의 현재 상태나 이 인물에 대한 그들의 의견은 입력에 포함되어 있지 않으며 추측하여 상태에 추가하지 말라.\n"
                    "출력은 JSON 객체로 작성하라: `new_status`, 'new_memory' 문자열과 `opinion_alter` 객체를 포함하고, "
                    "`opinion_alter`에는 `alter_data` 배열을 둔다. 배열에는 바뀐 의견만 "
                    "{\"target_character_name\": 이름, \"target_character_id\": ID, \"new_opinion\": 의견} 형식으로 넣어라. "
                    "바뀐 의견이 없으면 빈 배열을 사용하라.",
                    "사용할 수 있는 ID 목록: " + allowed_id_pair
                ]
            )
            if return_allowed_ids:
                return other_character_ids, return_text
            return return_text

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
