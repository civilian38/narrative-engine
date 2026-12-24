"""Prompt-snapshot loading, context-budget search, and atomic LLM result persistence."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import cast

from sqlalchemy import func, select
from sqlalchemy.orm import joinedload, raiseload, selectinload

from narrative_engine.config import (
    CHARACTER_UPDATE_MAX_TOKENS_CAP,
    MAX_TOKENS,
    N_CTX,
    PROJECTED_STORY_USER_INPUT_TOKENS,
    SUMMARY_TARGET_CONTEXT_RATIO,
    SUMMARY_TRIGGER_CONTEXT_RATIO,
)
from narrative_engine.domain.database import Database
from narrative_engine.domain.models import (
    DialogueType,
    SessionCharacter,
    SessionCharacterBackground,
    SessionCharacterBackgroundTransition,
    SessionCharacterMemory,
    SessionCharacterOpinion,
    SessionDialogue,
    SessionNarrative,
    SessionNarrativeBackground,
    SessionNarrativeBackgroundTransition,
    SessionTurn,
)
from narrative_engine.domain.schemas.llm_io import (
    CharacterMemorySummaryResponse,
    CharacterUpdateResponse,
    LLMDialogueOutput,
    StoryCreationResponse,
    StorySummaryResponse,
)
from narrative_engine.domain.schemas.session_character import SessionCharacterRetrieve
from narrative_engine.domain.schemas.session_narrative import SessionNarrativeRetrieve
from narrative_engine.domain.schemas.session_character_memory import SessionCharacterMemoryCreate
from narrative_engine.domain.schemas.session_character_opinion import SessionCharacterOpinionCreate
from narrative_engine.domain.schemas.session_dialogue import SessionDialogueCreate
from narrative_engine.domain.schemas.session_turn import SessionTurnCreate, SessionTurnRetrieve
from narrative_engine.exceptions import InvalidOperationError, ResourceNotFoundError
from narrative_engine.prompts import (
    BackgroundTransitionCandidateInput,
    CharacterBackgroundTransitionPromptInput,
    CharacterIdentityInput,
    CharacterMemoryInput,
    CharacterMemorySummaryInput,
    CharacterOpinionInput,
    CharacterPromptInput,
    CharacterUpdatePromptInput,
    DialogueInput,
    DialogueKind,
    NarrativeBackgroundTransitionPromptInput,
    NarrativeContextInput,
    PromptBuilder,
    PromptPack,
    StoryPromptInput,
    StorySummaryInput,
    TokenCounter,
    TurnInput,
    TurnMemoryPairInput,
    resolve_prompt_pack,
)
from narrative_engine.services.session_dialogue_service import SessionDialogueService


@dataclass(frozen=True, slots=True)
class StoryStreamBackgroundMetadata:
    """Active narrative and character background identity captured from one prompt snapshot."""

    narrative_background_id: int
    narrative_background_name: str
    character_backgrounds: dict[int, tuple[int, str]]


class LLMService:
    """Load prompt snapshots cleanly from SQLite, build localized prompts, and persist results."""

    def __init__(
        self,
        database: Database,
        *,
        language: str | None = None,
        prompt_pack: PromptPack | None = None,
    ):
        """Initialize the LLM service with database access and localized prompt builder.

        Args:
            database: Active :class:`Database` instance.
            language: Optional built-in prompt language code; defaults to ``DEFAULT_LANGUAGE``.
            prompt_pack: Optional custom :class:`PromptPack` overriding ``language``.
        """
        self.database = database
        self.prompt_pack = resolve_prompt_pack(
            language=language,
            prompt_pack=prompt_pack,
        )
        self.prompt_builder = PromptBuilder(self.prompt_pack)

    @staticmethod
    def create_validation_context(
        allowed_ids: list[int] | None = None,
        prompt_pack: PromptPack | None = None,
        *,
        allowed_character_names: Mapping[int, str] | None = None,
        allowed_backdrops: Sequence[str] | None = None,
        allowed_character_emotions: Mapping[int, Sequence[str]] | None = None,
        allowed_target_backgrounds: Mapping[int, str] | None = None,
    ) -> dict[str, object] | None:
        """Build a Pydantic validation context dictionary for LLM output schemas.

        Args:
            allowed_ids: Optional list of permitted character IDs.
            prompt_pack: Optional :class:`PromptPack` supplying per-language length limits.
            allowed_character_names: Optional ``{character_id: character_name}`` map used
                to verify returned character names match DB records.
            allowed_backdrops: Optional sequence of permitted scene backdrop markers.
            allowed_character_emotions: Optional ``{character_id: allowed_emotions}`` map
                used to validate speaker emotion markers per character.
            allowed_target_backgrounds: Optional ``{background_id: background_name}`` map
                used to validate background transition decisions.

        Returns:
            Validation context dictionary for Pydantic, or ``None`` if all arguments are ``None``.
        """
        if (
            allowed_ids is None
            and prompt_pack is None
            and allowed_character_names is None
            and allowed_backdrops is None
            and allowed_character_emotions is None
            and allowed_target_backgrounds is None
        ):
            return None

        context: dict[str, object] = {}
        allowed_id_set: set[int] | None = None
        if allowed_ids is not None:
            allowed_id_set = set(allowed_ids)
            context["allowed_ids"] = allowed_id_set
            if allowed_character_names is not None:
                context["allowed_character_names"] = {
                    character_id: name
                    for character_id, name in allowed_character_names.items()
                    if character_id in allowed_id_set
                }
        elif allowed_character_names is not None:
            names_map = dict(allowed_character_names)
            allowed_id_set = set(names_map.keys())
            context["allowed_ids"] = allowed_id_set
            context["allowed_character_names"] = names_map
        if allowed_backdrops is not None:
            context["allowed_backdrops"] = list(allowed_backdrops)
        if allowed_character_emotions is not None:
            context["allowed_character_emotions"] = {
                character_id: list(emotions)
                for character_id, emotions in allowed_character_emotions.items()
                if allowed_id_set is None or character_id in allowed_id_set
            }
        if allowed_target_backgrounds is not None:
            context["allowed_target_backgrounds"] = {
                int(bg_id): str(bg_name)
                for bg_id, bg_name in allowed_target_backgrounds.items()
            }
        if prompt_pack is not None:
            context.update(
                {
                    "max_world_situation_length": prompt_pack.max_world_situation_length,
                    "max_character_status_length": prompt_pack.max_character_status_length,
                    "max_opinion_length": prompt_pack.max_opinion_length,
                    "max_turn_event_summary_length": prompt_pack.max_turn_event_summary_length,
                    "max_memory_length": prompt_pack.max_memory_length,
                    "max_story_summary_length": prompt_pack.max_story_summary_length,
                    "max_memory_summary_length": prompt_pack.max_memory_summary_length,
                }
            )
        return context

    def build_validation_context(
        self,
        allowed_ids: list[int] | None = None,
        *,
        allowed_character_names: Mapping[int, str] | None = None,
        allowed_backdrops: Sequence[str] | None = None,
        allowed_character_emotions: Mapping[int, Sequence[str]] | None = None,
        allowed_target_backgrounds: Mapping[int, str] | None = None,
    ) -> dict[str, object] | None:
        """Build Pydantic validation context using this service's active prompt pack.

        Args:
            allowed_ids: Optional list of permitted character IDs.
            allowed_character_names: Optional ``{character_id: character_name}`` mapping.
            allowed_backdrops: Optional sequence of permitted scene backdrop markers.
            allowed_character_emotions: Optional ``{character_id: allowed_emotions}`` mapping.
            allowed_target_backgrounds: Optional ``{background_id: background_name}`` mapping.

        Returns:
            Validation context dictionary for Pydantic, or ``None`` if empty.
        """
        return self.create_validation_context(
            allowed_ids,
            prompt_pack=self.prompt_pack,
            allowed_character_names=allowed_character_names,
            allowed_backdrops=allowed_backdrops,
            allowed_character_emotions=allowed_character_emotions,
            allowed_target_backgrounds=allowed_target_backgrounds,
        )

    @staticmethod
    def _to_dialogue_input(session_dialogue: SessionDialogue) -> DialogueInput:
        """Convert a :class:`SessionDialogue` ORM row into a :class:`DialogueInput` DTO.

        Args:
            session_dialogue: Loaded ``SessionDialogue`` instance (with ``speaker`` if dialogue).

        Returns:
            Immutable :class:`DialogueInput` DTO.

        Raises:
            InvalidOperationError: If a ``Dialogue`` row is missing its ``speaker``.
        """
        kind = cast(DialogueKind, session_dialogue.kind.value)
        if session_dialogue.kind == DialogueType.Narration:
            return DialogueInput(kind=kind, content=session_dialogue.content)

        if session_dialogue.speaker is None:
            raise InvalidOperationError(
                f"Dialogue {session_dialogue.id} is missing its speaker."
            )
        return DialogueInput(
            kind=kind,
            content=session_dialogue.content,
            speaker_id=session_dialogue.speaker.id,
            speaker_name=session_dialogue.speaker.name,
            emotion=session_dialogue.emotion,
        )

    @classmethod
    def _to_turn_input(cls, session_turn: SessionTurn) -> TurnInput:
        """Convert a :class:`SessionTurn` ORM row into a :class:`TurnInput` DTO.

        Args:
            session_turn: Loaded ``SessionTurn`` instance with eager-loaded dialogues.

        Returns:
            Immutable :class:`TurnInput` DTO.
        """
        return TurnInput(
            turn_index=session_turn.turn_index,
            event_summary=session_turn.event_summary,
            dialogues=tuple(
                cls._to_dialogue_input(session_dialogue)
                for session_dialogue in session_turn.session_dialogues
            ),
            user_input=session_turn.user_input,
            backdrop=session_turn.backdrop,
        )

    @classmethod
    def _to_narrative_context_input(
        cls,
        session_narrative: SessionNarrative,
    ) -> NarrativeContextInput:
        """Convert a :class:`SessionNarrative` ORM row into a :class:`NarrativeContextInput` DTO.

        Args:
            session_narrative: Loaded ``SessionNarrative`` instance with eager-loaded background and turns.

        Returns:
            Immutable :class:`NarrativeContextInput` DTO.

        Raises:
            InvalidOperationError: If the session narrative has no active ``background``.
        """
        if session_narrative.background is None:
            raise InvalidOperationError(
                f"SessionNarrative id={session_narrative.id} is missing its active background."
            )
        available_backdrops = tuple(session_narrative.background.available_backdrops)
        current_backdrop = (
            session_narrative.current_backdrop
            if session_narrative.current_backdrop in available_backdrops
            else None
        )
        return NarrativeContextInput(
            title=session_narrative.title,
            world_description=session_narrative.background.background,
            situation=session_narrative.situation,
            user_note=session_narrative.user_note,
            background_id=session_narrative.background.id,
            background_name=session_narrative.background.name,
            available_backdrops=available_backdrops,
            current_backdrop=current_backdrop,
            story_cutoff_index=session_narrative.story_cutoff_index,
            pre_cutoff_story_summary=session_narrative.pre_cutoff_story_summary,
            turns=tuple(
                cls._to_turn_input(session_turn)
                for session_turn in session_narrative.session_turns
            ),
        )

    @staticmethod
    def _to_character_prompt_input(
        session_character: SessionCharacter,
        *,
        include_memories: bool,
    ) -> CharacterPromptInput:
        """Convert a :class:`SessionCharacter` ORM row into a :class:`CharacterPromptInput` DTO.

        Args:
            session_character: Loaded ``SessionCharacter`` instance with eager-loaded opinions
                (and memories when ``include_memories=True``).
            include_memories: Whether to populate ``memories`` on the returned DTO.

        Returns:
            Immutable :class:`CharacterPromptInput` DTO.

        Raises:
            InvalidOperationError: If the session character has no active ``background``.
        """
        memories = (
            tuple(
                CharacterMemoryInput(
                    turn_index=memory_record.session_turn.turn_index,
                    memory=memory_record.memory,
                )
                for memory_record in session_character.session_character_memories
            )
            if include_memories
            else ()
        )
        opinions_to_others = tuple(
            CharacterOpinionInput(
                character_id=opinion_record.to_character.id,
                character_name=opinion_record.to_character.name,
                opinion=opinion_record.opinion,
            )
            for opinion_record in session_character.opinions_to_others
        )
        if session_character.background is None:
            raise InvalidOperationError(
                f"SessionCharacter id={session_character.id} is missing its active background."
            )
        available_emotions = tuple(session_character.background.available_emotions)
        current_emotion = (
            session_character.current_emotion
            if session_character.current_emotion in available_emotions
            else None
        )
        return CharacterPromptInput(
            id=session_character.id,
            name=session_character.name,
            background_description=session_character.background.background,
            status=session_character.status,
            background_id=session_character.background.id,
            background_name=session_character.background.name,
            available_emotions=available_emotions,
            current_emotion=current_emotion,
            memory_cutoff_index=session_character.memory_cutoff_index,
            pre_cutoff_memory_summary=session_character.pre_cutoff_memory_summary,
            memories=memories,
            opinions_to_others=opinions_to_others,
        )

    def load_story_prompt_input(
        self,
        session_narrative_id: int,
    ) -> StoryPromptInput:
        """Load an immutable :class:`StoryPromptInput` snapshot without lazy queries.

        Args:
            session_narrative_id: Primary key of the ``SessionNarrative``.

        Returns:
            Immutable :class:`StoryPromptInput` snapshot.

        Raises:
            ResourceNotFoundError: If ``session_narrative_id`` does not exist.
            InvalidOperationError: If the narrative or a character lacks an active background.
        """
        with self.database.session() as session:
            session_narrative = session.get(
                SessionNarrative,
                session_narrative_id,
                options=[
                    joinedload(SessionNarrative.background).raiseload("*"),
                    selectinload(SessionNarrative.session_characters).options(
                        joinedload(SessionCharacter.background).raiseload("*"),
                        selectinload(SessionCharacter.opinions_to_others).options(
                            selectinload(SessionCharacterOpinion.to_character).raiseload("*"),
                            raiseload("*"),
                        ),
                        raiseload("*"),
                    ),
                    selectinload(SessionNarrative.session_turns).options(
                        selectinload(SessionTurn.session_dialogues).options(
                            selectinload(SessionDialogue.speaker).raiseload("*"),
                            raiseload("*"),
                        ),
                        raiseload("*"),
                    ),
                    raiseload("*"),
                ],
            )
            if session_narrative is None:
                raise ResourceNotFoundError(
                    resource="SessionNarrative",
                    resource_id=session_narrative_id,
                )

            return StoryPromptInput(
                narrative=self._to_narrative_context_input(session_narrative),
                characters=tuple(
                    self._to_character_prompt_input(session_character, include_memories=False)
                    for session_character in session_narrative.session_characters
                ),
            )

    def load_character_update_prompt_input(
        self,
        session_character_id: int,
    ) -> CharacterUpdatePromptInput:
        """Load an immutable :class:`CharacterUpdatePromptInput` snapshot without lazy queries.

        Args:
            session_character_id: Primary key of the target ``SessionCharacter``.

        Returns:
            Immutable :class:`CharacterUpdatePromptInput` snapshot.

        Raises:
            ResourceNotFoundError: If ``session_character_id`` does not exist.
            InvalidOperationError: If the character or narrative lacks an active background.
        """
        with self.database.session() as session:
            session_character = session.get(
                SessionCharacter,
                session_character_id,
                options=[
                    joinedload(SessionCharacter.background).raiseload("*"),
                    selectinload(SessionCharacter.opinions_to_others).options(
                        selectinload(SessionCharacterOpinion.to_character).raiseload("*"),
                        raiseload("*"),
                    ),
                    selectinload(SessionCharacter.session_character_memories).options(
                        selectinload(SessionCharacterMemory.session_turn).raiseload("*"),
                        raiseload("*"),
                    ),
                    selectinload(SessionCharacter.session_narrative).options(
                        joinedload(SessionNarrative.background).raiseload("*"),
                        selectinload(SessionNarrative.session_characters).raiseload("*"),
                        selectinload(SessionNarrative.session_turns).options(
                            selectinload(SessionTurn.session_dialogues).options(
                                selectinload(SessionDialogue.speaker).raiseload("*"),
                                raiseload("*"),
                            ),
                            raiseload("*"),
                        ),
                        raiseload("*"),
                    ),
                    raiseload("*"),
                ],
            )
            if session_character is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacter",
                    resource_id=session_character_id,
                )

            session_narrative = session_character.session_narrative
            other_characters = tuple(
                CharacterIdentityInput(id=other.id, name=other.name)
                for other in session_narrative.session_characters
                if other.id != session_character.id
            )
            return CharacterUpdatePromptInput(
                narrative=self._to_narrative_context_input(session_narrative),
                character=self._to_character_prompt_input(session_character, include_memories=True),
                other_characters=other_characters,
            )

    def load_narrative_transition_prompt_input(
        self,
        session_narrative_id: int,
    ) -> NarrativeBackgroundTransitionPromptInput | None:
        """Load an immutable narrative transition snapshot, or ``None`` if no outgoing transitions exist.

        Args:
            session_narrative_id: Primary key of the ``SessionNarrative``.

        Returns:
            :class:`NarrativeBackgroundTransitionPromptInput` snapshot, or ``None`` when
            the active background has no outgoing transitions.

        Raises:
            ResourceNotFoundError: If ``session_narrative_id`` does not exist.
            InvalidOperationError: If the narrative has no active ``background``.
        """
        with self.database.session() as session:
            session_narrative = session.get(
                SessionNarrative,
                session_narrative_id,
                options=[
                    joinedload(SessionNarrative.background).options(
                        selectinload(SessionNarrativeBackground.outgoing_transitions).options(
                            joinedload(SessionNarrativeBackgroundTransition.to_background).raiseload("*"),
                            raiseload("*"),
                        ),
                        raiseload("*"),
                    ),
                    selectinload(SessionNarrative.session_turns).options(
                        selectinload(SessionTurn.session_dialogues).options(
                            selectinload(SessionDialogue.speaker).raiseload("*"),
                            raiseload("*"),
                        ),
                        raiseload("*"),
                    ),
                    raiseload("*"),
                ],
            )
            if session_narrative is None:
                raise ResourceNotFoundError(
                    resource="SessionNarrative",
                    resource_id=session_narrative_id,
                )
            if session_narrative.background is None:
                raise InvalidOperationError(
                    f"SessionNarrative id={session_narrative.id} is missing its active background."
                )

            outgoing = session_narrative.background.outgoing_transitions
            if not outgoing:
                return None

            candidates = tuple(
                BackgroundTransitionCandidateInput(
                    target_background_id=transition.to_background_id,
                    target_background_name=transition.to_background.name,
                    condition=transition.condition,
                )
                for transition in outgoing
            )
            return NarrativeBackgroundTransitionPromptInput(
                narrative=self._to_narrative_context_input(session_narrative),
                current_background_name=session_narrative.background.name,
                candidates=candidates,
            )

    def load_character_transition_prompt_input(
        self,
        session_character_id: int,
        story_result: StoryCreationResponse,
        update_result: CharacterUpdateResponse,
    ) -> CharacterBackgroundTransitionPromptInput | None:
        """Load an immutable character transition snapshot with in-memory turn updates merged.

        Args:
            session_character_id: Primary key of the ``SessionCharacter``.
            story_result: Newly generated story output for the current turn.
            update_result: Newly generated character update output for the current turn.

        Returns:
            :class:`CharacterBackgroundTransitionPromptInput` snapshot, or ``None`` when
            the character's active background has no outgoing transitions.

        Raises:
            ResourceNotFoundError: If ``session_character_id`` does not exist.
            InvalidOperationError: If the character or narrative has no active ``background``.
        """
        with self.database.session() as session:
            session_character = session.get(
                SessionCharacter,
                session_character_id,
                options=[
                    joinedload(SessionCharacter.background).options(
                        selectinload(SessionCharacterBackground.outgoing_transitions).options(
                            joinedload(SessionCharacterBackgroundTransition.to_background).raiseload("*"),
                            raiseload("*"),
                        ),
                        raiseload("*"),
                    ),
                    selectinload(SessionCharacter.opinions_to_others).options(
                        selectinload(SessionCharacterOpinion.to_character).raiseload("*"),
                        raiseload("*"),
                    ),
                    selectinload(SessionCharacter.session_character_memories).options(
                        selectinload(SessionCharacterMemory.session_turn).raiseload("*"),
                        raiseload("*"),
                    ),
                    selectinload(SessionCharacter.session_narrative).options(
                        joinedload(SessionNarrative.background).raiseload("*"),
                        selectinload(SessionNarrative.session_characters).raiseload("*"),
                        selectinload(SessionNarrative.session_turns).options(
                            selectinload(SessionTurn.session_dialogues).options(
                                selectinload(SessionDialogue.speaker).raiseload("*"),
                                raiseload("*"),
                            ),
                            raiseload("*"),
                        ),
                        raiseload("*"),
                    ),
                    raiseload("*"),
                ],
            )
            if session_character is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacter",
                    resource_id=session_character_id,
                )
            if session_character.background is None:
                raise InvalidOperationError(
                    f"SessionCharacter id={session_character.id} is missing its active background."
                )

            outgoing = session_character.background.outgoing_transitions
            if not outgoing:
                return None

            session_narrative = session_character.session_narrative
            narrative_input = self._to_narrative_context_input(session_narrative)
            base_character = self._to_character_prompt_input(
                session_character,
                include_memories=True,
            )

            next_turn_index = (
                max((turn.turn_index for turn in narrative_input.turns), default=-1) + 1
            )
            merged_memories = base_character.memories + (
                CharacterMemoryInput(
                    turn_index=next_turn_index,
                    memory=update_result.new_memory,
                ),
            )

            opinions_by_target = {
                opinion.character_id: opinion
                for opinion in base_character.opinions_to_others
            }
            for alter_data in update_result.opinion_alter.alter_data:
                opinions_by_target[alter_data.target_character_id] = CharacterOpinionInput(
                    character_id=alter_data.target_character_id,
                    character_name=alter_data.target_character_name,
                    opinion=alter_data.new_opinion,
                )

            latest_emotion = base_character.current_emotion
            for item in story_result.contents:
                if (
                    isinstance(item, LLMDialogueOutput)
                    and item.speaker_id == session_character.id
                    and item.emotion is not None
                ):
                    latest_emotion = item.emotion
            if latest_emotion not in base_character.available_emotions:
                latest_emotion = None

            updated_character = replace(
                base_character,
                status=update_result.new_status,
                current_emotion=latest_emotion,
                memories=merged_memories,
                opinions_to_others=tuple(opinions_by_target.values()),
            )
            other_characters = tuple(
                CharacterIdentityInput(id=other.id, name=other.name)
                for other in session_narrative.session_characters
                if other.id != session_character.id
            )
            candidates = tuple(
                BackgroundTransitionCandidateInput(
                    target_background_id=transition.to_background_id,
                    target_background_name=transition.to_background.name,
                    condition=transition.condition,
                )
                for transition in outgoing
            )
            return CharacterBackgroundTransitionPromptInput(
                narrative=narrative_input,
                character=updated_character,
                other_characters=other_characters,
                current_background_name=session_character.background.name,
                candidates=candidates,
            )

    def create_narrative_transition_prompt_and_validation_context(
        self,
        session_narrative_id: int,
        story_result: StoryCreationResponse,
    ) -> tuple[str, dict[str, object] | None] | None:
        """Build a narrative transition prompt and validation context, or ``None`` if no transitions exist.

        Args:
            session_narrative_id: Primary key of the ``SessionNarrative``.
            story_result: Newly generated story output for the current turn.

        Returns:
            ``(prompt, validation_context)`` tuple, or ``None`` when no outgoing transitions exist.

        Raises:
            ResourceNotFoundError: If ``session_narrative_id`` does not exist.
            InvalidOperationError: If the narrative has no active ``background``.
        """
        transition_input = self.load_narrative_transition_prompt_input(session_narrative_id)
        if transition_input is None:
            return None
        allowed_targets, prompt = (
            self.prompt_builder.build_narrative_background_transition_prompt(
                transition_input,
                story_result,
            )
        )
        validation_context = self.build_validation_context(
            allowed_target_backgrounds=allowed_targets,
        )
        return prompt, validation_context

    def create_character_transition_prompt_and_validation_context(
        self,
        session_character_id: int,
        story_result: StoryCreationResponse,
        update_result: CharacterUpdateResponse,
    ) -> tuple[str, dict[str, object] | None] | None:
        """Build a character transition prompt and validation context, or ``None`` if no transitions exist.

        Args:
            session_character_id: Primary key of the ``SessionCharacter``.
            story_result: Newly generated story output for the current turn.
            update_result: Newly generated character update output for the current turn.

        Returns:
            ``(prompt, validation_context)`` tuple, or ``None`` when no outgoing transitions exist.

        Raises:
            ResourceNotFoundError: If ``session_character_id`` does not exist.
            InvalidOperationError: If the character or narrative has no active ``background``.
        """
        transition_input = self.load_character_transition_prompt_input(
            session_character_id,
            story_result,
            update_result,
        )
        if transition_input is None:
            return None
        allowed_targets, prompt = (
            self.prompt_builder.build_character_background_transition_prompt(
                transition_input,
                story_result,
            )
        )
        validation_context = self.build_validation_context(
            allowed_target_backgrounds=allowed_targets,
        )
        return prompt, validation_context

    def load_story_summary_input(
        self,
        session_narrative_id: int,
        target_turn_index: int,
    ) -> StorySummaryInput:
        """Load a :class:`StorySummaryInput` via bounded queries up through ``target_turn_index``.

        Args:
            session_narrative_id: Primary key of the ``SessionNarrative``.
            target_turn_index: Inclusive non-negative upper bound turn index to fetch.

        Returns:
            Immutable :class:`StorySummaryInput` snapshot.

        Raises:
            ValueError: If ``target_turn_index`` is negative or not an integer.
            ResourceNotFoundError: If ``session_narrative_id`` does not exist.
            InvalidOperationError: If the narrative has no active ``background``.
        """
        if (
            isinstance(target_turn_index, bool)
            or not isinstance(target_turn_index, int)
            or target_turn_index < 0
        ):
            raise ValueError("target_turn_index must be a non-negative integer.")

        with self.database.session() as session:
            session_narrative = session.get(
                SessionNarrative,
                session_narrative_id,
                options=[
                    joinedload(SessionNarrative.background).raiseload("*"),
                    raiseload("*"),
                ],
            )
            if session_narrative is None:
                raise ResourceNotFoundError(
                    resource="SessionNarrative",
                    resource_id=session_narrative_id,
                )
            if session_narrative.background is None:
                raise InvalidOperationError(
                    f"SessionNarrative id={session_narrative.id} is missing its active background."
                )

            turn_rows = session.scalars(
                select(SessionTurn)
                .where(
                    SessionTurn.session_narrative_id == session_narrative_id,
                    SessionTurn.turn_index <= target_turn_index,
                )
                .options(
                    selectinload(SessionTurn.session_dialogues).options(
                        selectinload(SessionDialogue.speaker).raiseload("*"),
                        raiseload("*"),
                    ),
                    raiseload("*"),
                )
                .order_by(SessionTurn.turn_index)
            ).all()

            return StorySummaryInput(
                narrative_id=session_narrative.id,
                title=session_narrative.title,
                world_description=session_narrative.background.background,
                story_cutoff_index=session_narrative.story_cutoff_index,
                pre_cutoff_story_summary=session_narrative.pre_cutoff_story_summary,
                turns=tuple(self._to_turn_input(session_turn) for session_turn in turn_rows),
            )

    def load_character_memory_summary_input(
        self,
        session_character_id: int,
        target_turn_index: int,
    ) -> CharacterMemorySummaryInput:
        """Load a :class:`CharacterMemorySummaryInput` via bounded JOIN queries up through ``target_turn_index``.

        Args:
            session_character_id: Primary key of the ``SessionCharacter``.
            target_turn_index: Inclusive non-negative upper bound turn index to fetch.

        Returns:
            Immutable :class:`CharacterMemorySummaryInput` snapshot.

        Raises:
            ValueError: If ``target_turn_index`` is negative or not an integer.
            ResourceNotFoundError: If ``session_character_id`` does not exist.
            InvalidOperationError: If the character has no active ``background``.
        """
        if (
            isinstance(target_turn_index, bool)
            or not isinstance(target_turn_index, int)
            or target_turn_index < 0
        ):
            raise ValueError("target_turn_index must be a non-negative integer.")

        with self.database.session() as session:
            session_character = session.get(
                SessionCharacter,
                session_character_id,
                options=[
                    joinedload(SessionCharacter.background).raiseload("*"),
                    raiseload("*"),
                ],
            )
            if session_character is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacter",
                    resource_id=session_character_id,
                )
            if session_character.background is None:
                raise InvalidOperationError(
                    f"SessionCharacter id={session_character.id} is missing its active background."
                )

            rows = session.execute(
                select(
                    SessionTurn.id,
                    SessionTurn.turn_index,
                    SessionTurn.event_summary,
                    SessionCharacterMemory.memory,
                )
                .join(
                    SessionTurn,
                    SessionCharacterMemory.session_turn_id == SessionTurn.id,
                )
                .where(
                    SessionCharacterMemory.session_character_id == session_character_id,
                    SessionTurn.turn_index <= target_turn_index,
                )
                .order_by(SessionTurn.turn_index)
            ).all()

            empty_summary_turn_ids = [
                row.id for row in rows if not (row.event_summary or "").strip()
            ]
            dialogues_by_turn_id: dict[int, list[DialogueInput]] = {}
            if empty_summary_turn_ids:
                dialogue_rows = session.scalars(
                    select(SessionDialogue)
                    .where(SessionDialogue.session_turn_id.in_(empty_summary_turn_ids))
                    .options(
                        selectinload(SessionDialogue.speaker).raiseload("*"),
                        raiseload("*"),
                    )
                    .order_by(SessionDialogue.session_turn_id, SessionDialogue.position)
                ).all()
                for session_dialogue in dialogue_rows:
                    dialogues_by_turn_id.setdefault(session_dialogue.session_turn_id, []).append(
                        self._to_dialogue_input(session_dialogue)
                    )

            turn_pairs = tuple(
                TurnMemoryPairInput(
                    turn_index=row.turn_index,
                    event_summary=row.event_summary,
                    memory=row.memory,
                    dialogues=tuple(dialogues_by_turn_id.get(row.id, ())),
                )
                for row in rows
            )
            return CharacterMemorySummaryInput(
                character_id=session_character.id,
                character_name=session_character.name,
                background_description=session_character.background.background,
                memory_cutoff_index=session_character.memory_cutoff_index,
                pre_cutoff_memory_summary=session_character.pre_cutoff_memory_summary,
                turn_pairs=turn_pairs,
            )

    def create_story_prompt(
        self,
        session_narrative_id: int,
        user_input: str,
        return_allowed_ids: bool = False,
    ) -> tuple[list[int], str] | str:
        """Create a story-generation prompt from the current session state.

        Args:
            session_narrative_id: Primary key of the ``SessionNarrative``.
            user_input: User action or direction text driving the next turn.
            return_allowed_ids: When ``True``, returns ``(allowed_ids, prompt)``;
                otherwise returns only ``prompt``.

        Returns:
            Either ``(allowed_ids, prompt)`` or ``prompt`` depending on ``return_allowed_ids``.
        """
        story_input = self.load_story_prompt_input(session_narrative_id)
        character_ids, prompt = self.prompt_builder.build_story_prompt(
            story_input,
            user_input,
        )
        if return_allowed_ids:
            return character_ids, prompt
        return prompt

    def create_story_prompt_and_stream_context(
        self,
        session_narrative_id: int,
        user_input: str,
    ) -> tuple[str, dict[str, object] | None, StoryStreamBackgroundMetadata]:
        """Create a story prompt, validation context, and active background metadata from one snapshot.

        Args:
            session_narrative_id: Primary key of the ``SessionNarrative``.
            user_input: User action or direction text driving the next turn.

        Returns:
            Tuple of ``(prompt, validation_context, background_metadata)``.
        """
        story_input = self.load_story_prompt_input(session_narrative_id)
        character_ids, prompt = self.prompt_builder.build_story_prompt(
            story_input,
            user_input,
        )
        allowed_character_names = {
            character.id: character.name
            for character in story_input.characters
        }
        allowed_character_emotions = {
            character.id: list(character.available_emotions)
            for character in story_input.characters
        }
        validation_context = self.build_validation_context(
            character_ids,
            allowed_character_names=allowed_character_names,
            allowed_backdrops=story_input.narrative.available_backdrops,
            allowed_character_emotions=allowed_character_emotions,
        )
        assert story_input.narrative.background_id is not None
        assert story_input.narrative.background_name is not None
        character_backgrounds: dict[int, tuple[int, str]] = {}
        for character in story_input.characters:
            assert character.background_id is not None
            assert character.background_name is not None
            character_backgrounds[character.id] = (
                character.background_id,
                character.background_name,
            )
        background_metadata = StoryStreamBackgroundMetadata(
            narrative_background_id=story_input.narrative.background_id,
            narrative_background_name=story_input.narrative.background_name,
            character_backgrounds=character_backgrounds,
        )
        return prompt, validation_context, background_metadata

    def create_story_prompt_and_validation_context(
        self,
        session_narrative_id: int,
        user_input: str,
    ) -> tuple[str, dict[str, object] | None]:
        """Create a story-generation prompt and its DB-backed validation context from one snapshot.

        Args:
            session_narrative_id: Primary key of the ``SessionNarrative``.
            user_input: User action or direction text driving the next turn.

        Returns:
            Tuple of ``(prompt, validation_context)``.
        """
        prompt, validation_context, _ = self.create_story_prompt_and_stream_context(
            session_narrative_id,
            user_input,
        )
        return prompt, validation_context

    def create_story_summary_prompt(
        self,
        session_narrative_id: int,
        target_turn_index: int,
        token_counter: TokenCounter,
        n_ctx: int = N_CTX,
        *,
        max_output_tokens: int = MAX_TOKENS,
    ) -> str:
        """Create a story compaction prompt for turns up through ``target_turn_index``.

        Args:
            session_narrative_id: Primary key of the ``SessionNarrative``.
            target_turn_index: Inclusive upper bound turn index to summarize.
            token_counter: Tokenizer callback used for budget checks.
            n_ctx: Total model context window size in tokens.
            max_output_tokens: Reserved output tokens for the summary response.

        Returns:
            Assembled story compaction prompt string.
        """
        summary_input = self.load_story_summary_input(
            session_narrative_id,
            target_turn_index,
        )
        return self.prompt_builder.build_story_summary_prompt(
            summary_input,
            target_turn_index,
            token_counter,
            n_ctx=n_ctx,
            max_output_tokens=max_output_tokens,
        )

    def create_character_memory_summary_prompt(
        self,
        session_character_id: int,
        target_turn_index: int,
        token_counter: TokenCounter,
        n_ctx: int = N_CTX,
        *,
        max_output_tokens: int = CHARACTER_UPDATE_MAX_TOKENS_CAP,
    ) -> str:
        """Create a character memory compaction prompt for turns up through ``target_turn_index``.

        Args:
            session_character_id: Primary key of the ``SessionCharacter``.
            target_turn_index: Inclusive upper bound turn index to summarize.
            token_counter: Tokenizer callback used for budget checks.
            n_ctx: Total model context window size in tokens.
            max_output_tokens: Reserved output tokens for the summary response.

        Returns:
            Assembled character memory compaction prompt string.
        """
        summary_input = self.load_character_memory_summary_input(
            session_character_id,
            target_turn_index,
        )
        return self.prompt_builder.build_character_memory_summary_prompt(
            summary_input,
            target_turn_index,
            token_counter,
            n_ctx=n_ctx,
            max_output_tokens=max_output_tokens,
        )

    @staticmethod
    def _load_persisted_turn_for_retrieve(session, turn_id: int) -> SessionTurn:
        """Reload a persisted ``SessionTurn`` with eager background and dialogue background snapshots.

        Args:
            session: Active SQLAlchemy session.
            turn_id: Primary key of the persisted ``SessionTurn``.

        Returns:
            Eagerly loaded :class:`SessionTurn` ORM instance.
        """
        loaded = session.get(
            SessionTurn,
            turn_id,
            options=[
                joinedload(SessionTurn.background),
                selectinload(SessionTurn.session_dialogues).joinedload(
                    SessionDialogue.speaker_background
                ),
            ],
        )
        assert loaded is not None
        return loaded

    def push_story_creation_result(
        self,
        session_narrative_id: int,
        user_input: str,
        story_result: StoryCreationResponse,
    ) -> SessionTurnRetrieve:
        """Persist a newly generated story turn and updated world situation.

        Args:
            session_narrative_id: Primary key of the ``SessionNarrative``.
            user_input: User action or prompt text that produced this turn.
            story_result: Validated story creation output from the LLM.

        Returns:
            The persisted :class:`SessionTurnRetrieve` record.
        """
        with self.database.session() as session:
            session_turn = self._push_story_creation_result(
                session,
                session_narrative_id,
                user_input,
                story_result,
            )
            session.expire(session_turn, ["background", "session_dialogues"])
            loaded_turn = self._load_persisted_turn_for_retrieve(session, session_turn.id)
            return SessionTurnRetrieve.model_validate(loaded_turn)

    def push_story_and_character_updates(
        self,
        session_narrative_id: int,
        user_input: str,
        story_result: StoryCreationResponse,
        character_updates: Sequence[tuple[int, CharacterUpdateResponse]],
        *,
        narrative_next_background_id: int | None = None,
        character_next_background_ids: Mapping[int, int] | None = None,
    ) -> SessionTurnRetrieve:
        """Persist the new turn, character updates, and post-turn background transitions in one transaction.

        Args:
            session_narrative_id: Primary key of the ``SessionNarrative``.
            user_input: User action or prompt text that produced this turn.
            story_result: Validated story creation output from the LLM.
            character_updates: Sequence of ``(session_character_id, CharacterUpdateResponse)`` pairs.
            narrative_next_background_id: Optional post-turn target ``SessionNarrativeBackground`` ID.
            character_next_background_ids: Optional ``{session_character_id: target_background_id}`` map
                of post-turn character background transitions.

        Returns:
            The persisted :class:`SessionTurnRetrieve` record reflecting the pre-transition turn snapshot.
        """
        with self.database.session() as session:
            # Ordering invariant for dynamic background transitions:
            # 1. Persist SessionTurn and SessionDialogue using the pre-transition active
            #    background IDs and validate backdrop/emotion markers against those active
            #    backgrounds' allowed lists.
            # 2. Apply character updates and any post-turn narrative/character background
            #    transitions AFTER step 1, and clear current_backdrop/current_emotion if the
            #    persisted marker is not allowed in the newly transitioned background.
            session_turn = self._push_story_creation_result(
                session,
                session_narrative_id,
                user_input,
                story_result,
            )

            for session_character_id, update_result in character_updates:
                self._push_character_update_result(
                    session,
                    session_character_id,
                    session_turn,
                    update_result,
                )

            if narrative_next_background_id is not None:
                self._apply_narrative_background_transition(
                    session,
                    session_narrative_id,
                    narrative_next_background_id,
                )

            if character_next_background_ids:
                for session_character_id, target_background_id in character_next_background_ids.items():
                    self._apply_character_background_transition(
                        session,
                        session_character_id,
                        session_narrative_id,
                        target_background_id,
                    )

            session.flush()
            session.expire(session_turn, ["background", "session_dialogues"])
            loaded_turn = self._load_persisted_turn_for_retrieve(session, session_turn.id)
            return SessionTurnRetrieve.model_validate(loaded_turn)

    @staticmethod
    def _apply_narrative_background_transition(
        session,
        session_narrative_id: int,
        target_background_id: int,
    ) -> None:
        """Apply a validated post-turn narrative background transition inside an open session.

        Clears ``current_backdrop`` if it is not allowed in the destination background.

        Args:
            session: Active SQLAlchemy session.
            session_narrative_id: Primary key of the ``SessionNarrative``.
            target_background_id: Destination ``SessionNarrativeBackground`` ID.

        Raises:
            ResourceNotFoundError: If ``session_narrative_id`` does not exist.
            InvalidOperationError: If no active background or matching outgoing transition exists.
        """
        session_narrative = session.get(SessionNarrative, session_narrative_id)
        if session_narrative is None:
            raise ResourceNotFoundError(
                resource="SessionNarrative",
                resource_id=session_narrative_id,
            )
        if session_narrative.background_id is None:
            raise InvalidOperationError(
                f"SessionNarrative id={session_narrative.id} has no active background_id."
            )

        transition = session.scalar(
            select(SessionNarrativeBackgroundTransition)
            .where(
                SessionNarrativeBackgroundTransition.session_narrative_id == session_narrative.id,
                SessionNarrativeBackgroundTransition.from_background_id == session_narrative.background_id,
                SessionNarrativeBackgroundTransition.to_background_id == target_background_id,
            )
            .options(joinedload(SessionNarrativeBackgroundTransition.to_background))
        )
        if transition is None:
            raise InvalidOperationError(
                f"No outgoing narrative background transition exists from background_id="
                f"{session_narrative.background_id} to background_id={target_background_id} "
                f"for SessionNarrative id={session_narrative.id}."
            )

        session_narrative.background_id = target_background_id
        allowed_backdrops = transition.to_background.available_backdrops
        if (
            session_narrative.current_backdrop is not None
            and session_narrative.current_backdrop not in allowed_backdrops
        ):
            session_narrative.current_backdrop = None

    @staticmethod
    def _apply_character_background_transition(
        session,
        session_character_id: int,
        session_narrative_id: int,
        target_background_id: int,
    ) -> None:
        """Apply a validated post-turn character background transition inside an open session.

        Clears ``current_emotion`` if it is not allowed in the destination background.

        Args:
            session: Active SQLAlchemy session.
            session_character_id: Primary key of the ``SessionCharacter``.
            session_narrative_id: Expected parent ``SessionNarrative`` ID.
            target_background_id: Destination ``SessionCharacterBackground`` ID.

        Raises:
            ResourceNotFoundError: If ``session_character_id`` does not exist.
            InvalidOperationError: If the character belongs to another session, has no
                active background, or lacks a matching outgoing transition.
        """
        session_character = session.get(SessionCharacter, session_character_id)
        if session_character is None:
            raise ResourceNotFoundError(
                resource="SessionCharacter",
                resource_id=session_character_id,
            )
        if session_character.session_narrative_id != session_narrative_id:
            raise InvalidOperationError(
                "The character background transition cannot be applied because the character "
                "belongs to a different session narrative."
            )
        if session_character.background_id is None:
            raise InvalidOperationError(
                f"SessionCharacter id={session_character.id} has no active background_id."
            )

        transition = session.scalar(
            select(SessionCharacterBackgroundTransition)
            .where(
                SessionCharacterBackgroundTransition.session_character_id == session_character.id,
                SessionCharacterBackgroundTransition.from_background_id == session_character.background_id,
                SessionCharacterBackgroundTransition.to_background_id == target_background_id,
            )
            .options(joinedload(SessionCharacterBackgroundTransition.to_background))
        )
        if transition is None:
            raise InvalidOperationError(
                f"No outgoing character background transition exists from background_id="
                f"{session_character.background_id} to background_id={target_background_id} "
                f"for SessionCharacter id={session_character.id}."
            )

        session_character.background_id = target_background_id
        allowed_emotions = transition.to_background.available_emotions
        if (
            session_character.current_emotion is not None
            and session_character.current_emotion not in allowed_emotions
        ):
            session_character.current_emotion = None

    def push_story_summary_result(
        self,
        session_narrative_id: int,
        story_cutoff_index: int,
        summary_result: StorySummaryResponse,
    ) -> SessionNarrativeRetrieve:
        """Persist updated story compaction cutoff and pre-cutoff summary.

        Args:
            session_narrative_id: Primary key of the ``SessionNarrative``.
            story_cutoff_index: New non-negative story compaction cutoff index.
            summary_result: Validated story summary output from the LLM.

        Returns:
            The updated :class:`SessionNarrativeRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``session_narrative_id`` does not exist.
        """
        with self.database.session() as session:
            session_narrative = session.get(
                SessionNarrative,
                session_narrative_id,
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
                    resource_id=session_narrative_id,
                )

            session_narrative.story_cutoff_index = story_cutoff_index
            session_narrative.pre_cutoff_story_summary = summary_result.new_summary
            session.flush()

            return SessionNarrativeRetrieve.model_validate(session_narrative)

    def push_character_memory_summary_result(
        self,
        session_character_id: int,
        memory_cutoff_index: int,
        summary_result: CharacterMemorySummaryResponse,
    ) -> SessionCharacterRetrieve:
        """Persist updated character memory compaction cutoff and pre-cutoff summary.

        Args:
            session_character_id: Primary key of the ``SessionCharacter``.
            memory_cutoff_index: New non-negative memory compaction cutoff index.
            summary_result: Validated character memory summary output from the LLM.

        Returns:
            The updated :class:`SessionCharacterRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``session_character_id`` does not exist.
        """
        with self.database.session() as session:
            session_character = session.get(
                SessionCharacter,
                session_character_id,
                options=[
                    joinedload(SessionCharacter.background),
                    selectinload(SessionCharacter.opinions_to_others),
                    selectinload(SessionCharacter.opinions_from_others),
                ],
            )
            if session_character is None:
                raise ResourceNotFoundError(
                    resource="SessionCharacter",
                    resource_id=session_character_id,
                )

            session_character.memory_cutoff_index = memory_cutoff_index
            session_character.pre_cutoff_memory_summary = summary_result.new_summary
            session.flush()

            return SessionCharacterRetrieve.model_validate(session_character)

    @staticmethod
    def _push_story_creation_result(
        session,
        session_narrative_id: int,
        user_input: str,
        story_result: StoryCreationResponse,
    ) -> SessionTurn:
        """Insert the turn, dialogues, and updated world situation inside an open session.

        Args:
            session: Active SQLAlchemy session.
            session_narrative_id: Primary key of the ``SessionNarrative``.
            user_input: User action or prompt text for the turn.
            story_result: Validated story creation output from the LLM.

        Returns:
            The newly inserted :class:`SessionTurn` ORM instance.

        Raises:
            ResourceNotFoundError: If ``session_narrative_id`` does not exist.
            InvalidOperationError: On missing active backgrounds, mismatched speaker names,
                or invalid backdrop/emotion markers.
        """
        session_narrative = session.get(
            SessionNarrative,
            session_narrative_id,
            options=[joinedload(SessionNarrative.background)],
        )
        if session_narrative is None:
            raise ResourceNotFoundError(
                resource="SessionNarrative",
                resource_id=session_narrative_id,
            )

        if session_narrative.background_id is None or session_narrative.background is None:
            raise InvalidOperationError(
                f"SessionNarrative id={session_narrative.id} has no active background_id."
            )

        # Validate markers and record background_id against the pre-transition active
        # background used to generate this turn before any post-turn transition is applied.
        allowed_backdrops = list(session_narrative.background.available_backdrops)
        if allowed_backdrops:
            if story_result.backdrop not in allowed_backdrops:
                raise InvalidOperationError(
                    f"Story backdrop {story_result.backdrop!r} is not in SessionNarrative "
                    f"id={session_narrative.id} active background id={session_narrative.background.id} "
                    f"available_backdrops {allowed_backdrops}."
                )
        elif story_result.backdrop is not None:
            raise InvalidOperationError(
                f"Story backdrop {story_result.backdrop!r} is not allowed because "
                f"SessionNarrative id={session_narrative.id} active background "
                f"id={session_narrative.background.id} has no available_backdrops configured."
            )

        next_turn_index = session.scalar(
            select(func.max(SessionTurn.turn_index)).where(
                SessionTurn.session_narrative_id == session_narrative_id
            )
        )
        session_turn_data = SessionTurnCreate(
            turn_index=(next_turn_index + 1) if next_turn_index is not None else 0,
            user_input=user_input,
            event_summary=story_result.event_summary,
            backdrop=story_result.backdrop,
            session_narrative_id=session_narrative_id,
            background_id=session_narrative.background_id,
        )
        session_turn = SessionTurn(**session_turn_data.model_dump())
        session.add(session_turn)
        session.flush()

        for index, content in enumerate(story_result.contents):
            raw_speaker_id = (
                content.speaker_id if isinstance(content, LLMDialogueOutput) else None
            )
            speaker = SessionDialogueService.validate_speaker(
                session,
                session_turn,
                raw_speaker_id,
            )
            speaker_background_id = (
                SessionDialogueService.resolve_speaker_background_id(
                    session,
                    speaker,
                    None,
                )
                if speaker is not None
                else None
            )
            dialogue_data = SessionDialogueCreate(
                session_turn_id=session_turn.id,
                content=content.content,
                position=index,
                kind=cast(DialogueType, cast(object, content.kind)),
                speaker_id=raw_speaker_id,
                speaker_background_id=speaker_background_id,
                emotion=content.emotion if isinstance(content, LLMDialogueOutput) else None,
            )
            if isinstance(content, LLMDialogueOutput) and speaker is not None:
                if content.speaker_name != speaker.name:
                    raise InvalidOperationError(
                        f"Dialogue speaker_name {content.speaker_name!r} does not match "
                        f"SessionCharacter id={speaker.id} (expected {speaker.name!r})."
                    )
                if speaker.background is None:
                    raise InvalidOperationError(
                        f"SessionCharacter id={speaker.id} is missing its active background."
                    )
                allowed_emotions = list(speaker.background.available_emotions)
                if allowed_emotions:
                    if content.emotion not in allowed_emotions:
                        raise InvalidOperationError(
                            f"Dialogue emotion {content.emotion!r} is not in SessionCharacter "
                            f"id={speaker.id} active background id={speaker.background.id} "
                            f"available_emotions {allowed_emotions}."
                        )
                elif content.emotion is not None:
                    raise InvalidOperationError(
                        f"Dialogue emotion {content.emotion!r} is not allowed because "
                        f"SessionCharacter id={speaker.id} active background "
                        f"id={speaker.background.id} has no available_emotions configured."
                    )
                if content.emotion is not None:
                    speaker.current_emotion = content.emotion
            session.add(SessionDialogue(**dialogue_data.model_dump()))

        session_narrative.situation = story_result.new_world_situation
        if story_result.backdrop is not None:
            session_narrative.current_backdrop = story_result.backdrop
        session.flush()
        return session_turn

    def create_character_update_prompt(
        self,
        session_character_id: int,
        story_result: StoryCreationResponse,
        return_allowed_ids: bool = False,
    ) -> tuple[list[int], str] | str:
        """Create a prompt to update one character from their perspective.

        Args:
            session_character_id: Primary key of the target ``SessionCharacter``.
            story_result: Newly generated story output for the current turn.
            return_allowed_ids: When ``True``, returns ``(allowed_target_ids, prompt)``;
                otherwise returns only ``prompt``.

        Returns:
            Either ``(allowed_target_ids, prompt)`` or ``prompt`` depending on ``return_allowed_ids``.
        """
        update_input = self.load_character_update_prompt_input(session_character_id)
        other_character_ids, prompt = (
            self.prompt_builder.build_character_update_prompt(
                update_input,
                story_result,
            )
        )
        if return_allowed_ids:
            return other_character_ids, prompt
        return prompt

    def create_character_update_prompt_and_validation_context(
        self,
        session_character_id: int,
        story_result: StoryCreationResponse,
    ) -> tuple[str, dict[str, object] | None]:
        """Create a character-update prompt and its DB-backed validation context from one snapshot.

        Args:
            session_character_id: Primary key of the target ``SessionCharacter``.
            story_result: Newly generated story output for the current turn.

        Returns:
            Tuple of ``(prompt, validation_context)``.
        """
        update_input = self.load_character_update_prompt_input(session_character_id)
        other_character_ids, prompt = (
            self.prompt_builder.build_character_update_prompt(
                update_input,
                story_result,
            )
        )
        allowed_character_names = {
            other.id: other.name
            for other in update_input.other_characters
            if other.id != update_input.character.id
        }
        validation_context = self.build_validation_context(
            other_character_ids,
            allowed_character_names=allowed_character_names,
        )
        return prompt, validation_context

    def push_character_update_result(
        self,
        session_character_id: int,
        session_turn_id: int,
        update_result: CharacterUpdateResponse,
    ) -> SessionCharacterRetrieve:
        """Persist a single character's status, memory, and changed opinions for a turn.

        Args:
            session_character_id: Primary key of the ``SessionCharacter``.
            session_turn_id: Primary key of the ``SessionTurn``.
            update_result: Validated character update output from the LLM.

        Returns:
            The updated :class:`SessionCharacterRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``session_turn_id`` or ``session_character_id`` does not exist.
            InvalidOperationError: On cross-session mismatch or invalid opinion target.
        """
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

            session_character = self._push_character_update_result(
                session,
                session_character_id,
                session_turn,
                update_result,
            )
            return SessionCharacterRetrieve.model_validate(session_character)

    @staticmethod
    def _push_character_update_result(
        session,
        session_character_id: int,
        session_turn: SessionTurn,
        update_result: CharacterUpdateResponse,
    ) -> SessionCharacter:
        """Apply status, opinion changes, and new turn memory inside an open session.

        Args:
            session: Active SQLAlchemy session.
            session_character_id: Primary key of the ``SessionCharacter``.
            session_turn: Persisted ``SessionTurn`` ORM instance.
            update_result: Validated character update output from the LLM.

        Returns:
            The updated :class:`SessionCharacter` ORM instance.

        Raises:
            ResourceNotFoundError: If ``session_character_id`` does not exist.
            InvalidOperationError: On cross-session mismatch or invalid opinion target.
        """
        session_character = session.get(
            SessionCharacter,
            session_character_id,
            options=[
                joinedload(SessionCharacter.background),
                selectinload(SessionCharacter.opinions_to_others).selectinload(
                    SessionCharacterOpinion.to_character
                ),
                selectinload(SessionCharacter.opinions_from_others),
            ],
        )
        if session_character is None:
            raise ResourceNotFoundError(
                resource="SessionCharacter",
                resource_id=session_character_id,
            )

        if session_character.session_narrative_id != session_turn.session_narrative_id:
            raise InvalidOperationError(
                "The character update cannot be applied because the character and turn belong to different sessions.",
            )

        session_character.status = update_result.new_status

        for alter_data in update_result.opinion_alter.alter_data:
            opinion_to = next(
                (opinion for opinion in session_character.opinions_to_others
                 if opinion.to_character_id == alter_data.target_character_id),
                None,
            )

            if opinion_to is None:
                to_character = session.get(SessionCharacter, alter_data.target_character_id)
                if to_character is not None and to_character.session_narrative_id == session_character.session_narrative_id:
                    if alter_data.target_character_name != to_character.name:
                        raise InvalidOperationError(
                            f"Opinion target_character_name {alter_data.target_character_name!r} "
                            f"does not match SessionCharacter id={to_character.id} "
                            f"(expected {to_character.name!r})."
                        )
                    new_opinion_data = SessionCharacterOpinionCreate(
                        session_narrative_id=session_character.session_narrative_id,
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
                to_character = opinion_to.to_character
                if (
                    to_character is not None
                    and alter_data.target_character_name != to_character.name
                ):
                    raise InvalidOperationError(
                        f"Opinion target_character_name {alter_data.target_character_name!r} "
                        f"does not match SessionCharacter id={to_character.id} "
                        f"(expected {to_character.name!r})."
                    )
                opinion_to.opinion = alter_data.new_opinion

        new_memory_data = SessionCharacterMemoryCreate(
            session_character_id=session_character_id,
            session_turn_id=session_turn.id,
            memory=update_result.new_memory
        )
        new_memory = SessionCharacterMemory(**new_memory_data.model_dump())
        session.add(new_memory)

        return session_character

    def get_story_cutoff_index(
        self,
        session_narrative_id: int,
    ) -> int:
        """Return the current ``story_cutoff_index`` of a session narrative.

        Args:
            session_narrative_id: Primary key of the ``SessionNarrative``.

        Returns:
            Current non-negative ``story_cutoff_index``.

        Raises:
            ResourceNotFoundError: If ``session_narrative_id`` does not exist.
        """
        with self.database.session() as session:
            session_narrative = session.get(
                SessionNarrative,
                session_narrative_id,
            )
            if session_narrative is None:
                raise ResourceNotFoundError(
                    resource="SessionNarrative",
                    resource_id=session_narrative_id,
                )

            return session_narrative.story_cutoff_index

    def find_target_story_cutoff_index(
        self,
        session_narrative_id: int,
        n_ctx: int,
        token_counter: TokenCounter,
        target_ratio: float = SUMMARY_TARGET_CONTEXT_RATIO,
        trigger_ratio: float = SUMMARY_TRIGGER_CONTEXT_RATIO,
        max_output_tokens: int = MAX_TOKENS,
        sample_user_input: str = "",
    ) -> int:
        """Compute the next ``story_cutoff_index`` if projected tokens exceed ``trigger_ratio``.

        Args:
            session_narrative_id: Primary key of the ``SessionNarrative``.
            n_ctx: Total model context window size in tokens.
            token_counter: Tokenizer callback returning prompt token count.
            target_ratio: Post-compaction context ratio target in ``(0.0, 1.0]``.
            trigger_ratio: Context ratio threshold in ``(0.0, 1.0]`` that triggers compaction.
            max_output_tokens: Output tokens reserved for story generation.
            sample_user_input: Optional representative user input text for token projection.

        Returns:
            Recommended next ``story_cutoff_index`` (unchanged if compaction is not needed).

        Raises:
            ValueError: If ``trigger_ratio`` or ``target_ratio`` is outside ``(0.0, 1.0]``.
        """
        if not (0.0 < trigger_ratio <= 1.0):
            raise ValueError("trigger_ratio must be in the range (0.0, 1.0].")
        if not (0.0 < target_ratio <= 1.0):
            raise ValueError("target_ratio must be in the range (0.0, 1.0].")

        story_input = self.load_story_prompt_input(session_narrative_id)
        projected_tokens = self.prompt_builder.estimate_story_projected_tokens(
            story_input,
            token_counter,
            n_ctx=n_ctx,
            max_output_tokens=max_output_tokens,
            projected_user_input_tokens=0 if sample_user_input else PROJECTED_STORY_USER_INPUT_TOKENS,
            user_input=sample_user_input,
        )

        if projected_tokens > int(n_ctx * trigger_ratio):
            # needs summary
            return self.prompt_builder.find_target_story_cutoff_index(
                story_input,
                token_counter,
                target_context_ratio=target_ratio,
                n_ctx=n_ctx,
                max_output_tokens=max_output_tokens,
            )
        return story_input.narrative.story_cutoff_index

    def get_character_memory_cutoff_indices(
        self,
        session_narrative_id: int,
    ) -> dict[int, int]:
        """Return a ``{session_character_id: memory_cutoff_index}`` map for a session narrative.

        Args:
            session_narrative_id: Primary key of the ``SessionNarrative``.

        Returns:
            Dictionary mapping each character ID in the session to its ``memory_cutoff_index``.

        Raises:
            ResourceNotFoundError: If ``session_narrative_id`` does not exist.
        """
        with self.database.session() as session:
            session_narrative = session.get(
                SessionNarrative,
                session_narrative_id,
                options=[
                    selectinload(SessionNarrative.session_characters)
                ]
            )
            if session_narrative is None:
                raise ResourceNotFoundError(
                    resource="SessionNarrative",
                    resource_id=session_narrative_id,
                )

            return {
                session_character.id: session_character.memory_cutoff_index
                for session_character in session_narrative.session_characters
            }

    def find_target_character_memory_cutoff_index(
        self,
        session_character_id: int,
        n_ctx: int,
        token_counter: TokenCounter,
        target_ratio: float = SUMMARY_TARGET_CONTEXT_RATIO,
        trigger_ratio: float = SUMMARY_TRIGGER_CONTEXT_RATIO,
        max_output_tokens: int = CHARACTER_UPDATE_MAX_TOKENS_CAP
    ) -> int:
        """Compute the next ``memory_cutoff_index`` if projected tokens exceed ``trigger_ratio``.

        Args:
            session_character_id: Primary key of the ``SessionCharacter``.
            n_ctx: Total model context window size in tokens.
            token_counter: Tokenizer callback returning prompt token count.
            target_ratio: Post-compaction context ratio target in ``(0.0, 1.0]``.
            trigger_ratio: Context ratio threshold in ``(0.0, 1.0]`` that triggers compaction.
            max_output_tokens: Output tokens reserved for character updates.

        Returns:
            Recommended next ``memory_cutoff_index`` (unchanged if compaction is not needed).

        Raises:
            ValueError: If ``trigger_ratio`` or ``target_ratio`` is outside ``(0.0, 1.0]``.
        """
        if not (0.0 < trigger_ratio <= 1.0):
            raise ValueError("trigger_ratio must be in the range (0.0, 1.0].")
        if not (0.0 < target_ratio <= 1.0):
            raise ValueError("target_ratio must be in the range (0.0, 1.0].")

        update_input = self.load_character_update_prompt_input(session_character_id)
        projected_tokens = self.prompt_builder.estimate_character_update_projected_tokens(
            update_input,
            token_counter,
            n_ctx=n_ctx,
            max_output_tokens=max_output_tokens,
        )

        if projected_tokens > int(n_ctx * trigger_ratio):
            # needs summary
            return self.prompt_builder.find_target_character_memory_cutoff_index(
                update_input,
                token_counter,
                target_context_ratio=target_ratio,
                n_ctx=n_ctx,
                max_output_tokens=max_output_tokens,
            )
        return update_input.character.memory_cutoff_index
