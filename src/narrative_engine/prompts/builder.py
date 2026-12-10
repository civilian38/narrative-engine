"""Prompt assembly built from domain ORM entities and a PromptPack."""

from collections.abc import Callable

from narrative_engine.config import (
    CHARACTER_MIN_VERBATIM_MEMORIES,
    CHARACTER_UPDATE_MAX_TOKENS_CAP,
    CONTEXT_SAFETY_MARGIN_MIN_TOKENS,
    CONTEXT_SAFETY_MARGIN_RATIO,
    MAX_TOKENS,
    N_CTX,
    PROJECTED_CHARACTER_NEXT_TURN_TOKENS,
    PROJECTED_STORY_USER_INPUT_TOKENS,
    RECENT_FULL_TURNS_COUNT,
    STORY_MIN_VERBATIM_TURNS,
    SUMMARY_TARGET_CONTEXT_RATIO,
)
from narrative_engine.domain.models import (
    DialogueType,
    SessionCharacter,
    SessionCharacterMemory,
    SessionCharacterOpinion,
    SessionDialogue,
    SessionNarrative,
    SessionTurn,
)
from narrative_engine.domain.schemas.llm_io import (
    DialogueOutput,
    NarrationOutput,
    StoryContentItem,
    StoryCreationResponse,
)
from narrative_engine.exceptions import InvalidOperationError
from narrative_engine.prompts.base import PromptPack

TokenCounter = Callable[[str], int]
_UNSET = object()


class _AttributeOverrideProxy:
    """Read-only proxy that overrides specific attributes without mutating ORM objects."""

    def __init__(self, target: object, **overrides: object):
        self._target = target
        self._overrides = overrides

    def __getattr__(self, name: str) -> object:
        if name in self._overrides:
            return self._overrides[name]
        return getattr(self._target, name)


class PromptBuilder:
    """Assemble localized story, character-update, and retry prompts."""

    def __init__(self, prompt_pack: PromptPack):
        self.prompt_pack = prompt_pack

    @staticmethod
    def format_name_id(name: str, character_id: int) -> str:
        """Format a character name and identifier consistently across prompts."""
        return f"{name}(id:{character_id})"

    @classmethod
    def format_character_name_id_pairs(
        cls,
        session_narrative: SessionNarrative,
        *,
        exclude_ids: list[int] | None = None,
    ) -> list[str]:
        """Format all character ``name(id:N)`` pairs for a session narrative."""
        excluded = set(exclude_ids or ())
        return [
            cls.format_name_id(character.name, character.id)
            for character in session_narrative.session_characters
            if character.id not in excluded
        ]

    def format_narrative(self, session_narrative: SessionNarrative) -> str:
        """Render the world title, world setting, and current situation."""
        pack = self.prompt_pack
        return "\n".join(
            [
                pack.world_header_template.format(title=session_narrative.title),
                f"{pack.world_description_label}: {session_narrative.world_description}",
                f"{pack.world_situation_label}: {session_narrative.situation}",
            ]
        )

    def format_user_note(self, session_narrative: SessionNarrative) -> str | None:
        """Render the optional user-authored note when non-empty."""
        note = session_narrative.user_note
        if not note or not note.strip():
            return None
        return f"{self.prompt_pack.user_note_header}\n{note.strip()}"

    def format_opinion_to_someone(self, opinion: SessionCharacterOpinion) -> str:
        """Render an outgoing opinion from a character toward another character."""
        name_id = self.format_name_id(opinion.to_character.name, opinion.to_character.id)
        return self.prompt_pack.opinion_to_someone_template.format(
            name_id=name_id,
            opinion=opinion.opinion,
        )

    def format_opinion_from_someone(self, opinion: SessionCharacterOpinion) -> str:
        """Render an incoming opinion from another character toward this character."""
        name_id = self.format_name_id(opinion.from_character.name, opinion.from_character.id)
        return self.prompt_pack.opinion_from_someone_template.format(
            name_id=name_id,
            opinion=opinion.opinion,
        )

    def format_memory(self, memory: SessionCharacterMemory) -> str:
        """Render a single turn memory entry for a character."""
        return self.prompt_pack.memory_entry_template.format(
            turn_index=memory.session_turn.turn_index,
            memory=memory.memory,
        )

    def format_character(
        self,
        character: SessionCharacter,
        *,
        opinion_to_ids: list[int] | None = None,
        opinion_from_ids: list[int] | None = None,
        enable_history: bool = False,
        max_memory_length: int = -1,
    ) -> str:
        """Render one character's profile, status, opinions, and optional memories."""
        pack = self.prompt_pack
        name_id = self.format_name_id(character.name, character.id)
        result = [
            pack.character_header_template.format(name_id=name_id),
            f"{pack.character_background_label}: {character.background_description}",
        ]

        if enable_history and max_memory_length != 0:
            cutoff_index = character.memory_cutoff_index
            pre_cutoff_summary = ""
            if cutoff_index > 0:
                memories = [
                    memory
                    for memory in character.session_character_memories
                    if memory.session_turn.turn_index >= cutoff_index
                ]
                pre_cutoff_summary = (character.pre_cutoff_memory_summary or "").strip()
            else:
                memories = character.session_character_memories

            if max_memory_length > 0:
                memories = memories[-max_memory_length:]

            if pre_cutoff_summary or memories:
                result.append(pack.memories_header)
                if pre_cutoff_summary:
                    result.append(
                        pack.pre_cutoff_memory_summary_header_template.format(
                            cutoff_index=cutoff_index
                        )
                    )
                    result.append(pre_cutoff_summary)
                    result.append(
                        pack.pre_cutoff_memory_summary_end_template.format(
                            cutoff_index=cutoff_index
                        )
                    )
                result.extend(self.format_memory(memory) for memory in memories)

        result.append(f"{pack.character_status_label}: {character.status}")

        if opinion_to_ids is not None:
            to_ids_set = set(opinion_to_ids)
            opinion_to_result = [pack.opinions_to_others_header]
            for opinion in character.opinions_to_others:
                if opinion.to_character_id in to_ids_set:
                    opinion_to_result.append(self.format_opinion_to_someone(opinion))

            if len(opinion_to_result) < len(to_ids_set) + 1:
                raise InvalidOperationError(
                    f"Character {character.name!r} (id={character.id}) is missing one or more "
                    "opinions required to build its prompt."
                )

            result += opinion_to_result

        if opinion_from_ids is not None:
            from_ids_set = set(opinion_from_ids)
            opinion_from_result = [pack.opinions_from_others_header]
            for opinion in character.opinions_from_others:
                if opinion.from_character_id in from_ids_set:
                    opinion_from_result.append(self.format_opinion_from_someone(opinion))

            if len(opinion_from_result) < len(from_ids_set) + 1:
                raise InvalidOperationError(
                    f"Character {character.name!r} (id={character.id}) is missing one or more "
                    "incoming opinions required to build its prompt."
                )

            result += opinion_from_result

        return "\n".join(result)

    def format_dialogue(self, dialogue: SessionDialogue) -> str:
        """Render a persisted narration or dialogue entry."""
        pack = self.prompt_pack
        if dialogue.kind == DialogueType.Narration:
            return pack.narration_entry_template.format(content=dialogue.content)

        assert dialogue.speaker is not None
        name_id = self.format_name_id(dialogue.speaker.name, dialogue.speaker.id)
        return pack.dialogue_entry_template.format(
            name_id=name_id,
            content=dialogue.content,
        )

    def format_story_content_item(self, item: StoryContentItem) -> str:
        """Render an unpersisted streamed narration or dialogue output item."""
        pack = self.prompt_pack
        if isinstance(item, DialogueOutput):
            name_id = self.format_name_id(item.speaker_name, item.speaker_id)
            return pack.dialogue_entry_template.format(
                name_id=name_id,
                content=item.content,
            )
        if isinstance(item, NarrationOutput):
            return pack.narration_entry_template.format(content=item.content)
        raise InvalidOperationError(
            f"Unsupported story content type: {type(item).__name__}"
        )

    def format_turn(self, turn: SessionTurn, *, include_user_input: bool = False) -> str:
        """Render one persisted story turn and its ordered dialogue items."""
        pack = self.prompt_pack
        result = [pack.turn_header_template.format(turn_index=turn.turn_index)]

        if include_user_input:
            result.append(turn.user_input)

        for dialogue in turn.session_dialogues:
            result.append(self.format_dialogue(dialogue))

        return "\n".join(result)

    def format_turn_summary(self, turn: SessionTurn) -> str:
        """Render a single older turn as a dry objective event summary.

        Falls back to the full turn dialogue if ``event_summary`` is empty
        (for example, turns persisted prior to event summaries).
        """
        summary = (turn.event_summary or "").strip()
        if not summary:
            return self.format_turn(turn, include_user_input=False)
        return self.prompt_pack.turn_summary_entry_template.format(
            turn_index=turn.turn_index,
            event_summary=summary,
        )

    def format_story_history(
        self,
        turns: list[SessionTurn],
        *,
        recent_full_turns: int | None = RECENT_FULL_TURNS_COUNT,
        cutoff_index: int = 0,
        pre_cutoff_summary: str | None = None,
    ) -> str:
        """Render persisted story turns with optional pre-cutoff and older-turn summaries.

        When ``cutoff_index > 0``, turns with ``turn_index < cutoff_index`` are
        omitted and replaced by ``pre_cutoff_summary`` (when non-empty). When
        ``cutoff_index == 0``, ``pre_cutoff_summary`` is ignored and all turns
        are included.

        Among the remaining post-cutoff turns, when ``recent_full_turns`` is
        ``None``, every turn is rendered verbatim. Otherwise, the most recent
        ``recent_full_turns`` turns are rendered verbatim while earlier
        post-cutoff turns are rendered as dry objective ``event_summary``
        entries.
        """
        pack = self.prompt_pack
        parts: list[str] = []

        if cutoff_index > 0:
            active_turns = [
                turn for turn in turns if turn.turn_index >= cutoff_index
            ]
            summary_text = (pre_cutoff_summary or "").strip()
            if summary_text:
                summary_header = (
                    pack.pre_cutoff_story_summary_header_template.format(
                        cutoff_index=cutoff_index
                    )
                )
                parts.append(f"{summary_header}\n{summary_text}")
        else:
            active_turns = turns

        if not active_turns:
            return "\n\n".join(parts)

        if recent_full_turns is None:
            older_turns: list[SessionTurn] = []
            recent_turns = active_turns
        elif recent_full_turns <= 0:
            older_turns = active_turns
            recent_turns = []
        elif len(active_turns) <= recent_full_turns:
            older_turns = []
            recent_turns = active_turns
        else:
            older_turns = active_turns[:-recent_full_turns]
            recent_turns = active_turns[-recent_full_turns:]

        if not older_turns:
            parts.append(
                "\n\n".join(
                    self.format_turn(turn, include_user_input=False)
                    for turn in recent_turns
                )
            )
            return "\n\n".join(parts)

        older_entries = [self.format_turn_summary(turn) for turn in older_turns]
        parts.append(
            f"{pack.earlier_events_summary_header}\n" + "\n".join(older_entries)
        )

        if recent_turns:
            recent_entries = "\n\n".join(
                self.format_turn(turn, include_user_input=False)
                for turn in recent_turns
            )
            parts.append(f"{pack.recent_turns_header}\n{recent_entries}")

        return "\n\n".join(parts)

    def build_story_prompt(
        self,
        session_narrative: SessionNarrative,
        user_input: str,
    ) -> tuple[list[int], str]:
        """Build the story-generation prompt and return ``(allowed_ids, prompt)``."""
        pack = self.prompt_pack
        character_ids = [
            character.id for character in session_narrative.session_characters
        ]
        character_text = "\n\n".join(
            self.format_character(
                character,
                opinion_to_ids=[
                    character_id
                    for character_id in character_ids
                    if character_id != character.id
                ],
                enable_history=False,
            )
            for character in session_narrative.session_characters
        )
        history_text = self.format_story_history(
            session_narrative.session_turns,
            recent_full_turns=None,
            cutoff_index=session_narrative.story_cutoff_index,
            pre_cutoff_summary=session_narrative.pre_cutoff_story_summary,
        )
        allowed_id_pair = "|".join(
            self.format_character_name_id_pairs(session_narrative)
        )

        output_instructions = pack.story_output_instructions_template.format(
            max_turn_event_summary_length=pack.max_turn_event_summary_length,
            max_world_situation_length=pack.max_world_situation_length,
        )

        sections = [
            pack.story_intro,
            self.format_narrative(session_narrative),
        ]
        user_note_section = self.format_user_note(session_narrative)
        if user_note_section is not None:
            sections.append(user_note_section)
        sections.extend(
            [
                f"{pack.story_characters_header}\n{character_text}",
                f"{pack.story_history_header}\n{history_text or pack.no_previous_story}",
                f"{pack.story_user_input_header}\n{user_input}",
                output_instructions,
                f"{pack.allowed_ids_label}: {allowed_id_pair}",
            ]
        )
        return character_ids, "\n\n".join(sections)

    def build_character_update_prompt(
        self,
        character: SessionCharacter,
        story_result: StoryCreationResponse,
    ) -> tuple[list[int], str]:
        """Build a perspective-isolated character-update prompt.

        Sections shared across all characters in the same turn (instructions,
        world state, optional user note, story history, current turn, and
        output rules) are placed first so future batched character updates can
        maximize shared-prefix KV-cache reuse. Character-specific data
        (profile, status, opinions, memories, and allowed target IDs) follows
        at the end.
        """
        pack = self.prompt_pack
        story = character.session_narrative
        other_character_ids = [
            other.id
            for other in story.session_characters
            if other.id != character.id
        ]

        turns = story.session_turns
        history_parts: list[str] = []
        prior_history = self.format_story_history(
            turns,
            cutoff_index=story.story_cutoff_index,
            pre_cutoff_summary=story.pre_cutoff_story_summary,
        )
        if prior_history:
            history_parts.append(prior_history)
        current_turn_lines = list()
        for content in story_result.contents:
            current_turn_lines.append(self.format_story_content_item(content))

        history_parts.append(
            f"{pack.character_update_current_turn_header}\n"
            + "\n".join(current_turn_lines)
        )
        history_text = "\n\n".join(history_parts) or pack.no_previous_story

        rules_and_instructions = (
            pack.character_update_rules_and_output_instructions_template.format(
                max_character_status_length=pack.max_character_status_length,
                max_memory_length=pack.max_memory_length,
                max_opinion_length=pack.max_opinion_length,
            )
        )

        character_text = self.format_character(
            character,
            opinion_to_ids=other_character_ids,
            opinion_from_ids=None,
            enable_history=True,
        )
        allowed_id_pair = "|".join(
            self.format_character_name_id_pairs(story, exclude_ids=[character.id])
        )

        sections = [
            # Shared across all characters updated in this turn
            pack.character_update_intro,
            self.format_narrative(story),
        ]
        user_note_section = self.format_user_note(story)
        if user_note_section is not None:
            sections.append(user_note_section)
        sections.extend(
            [
                f"{pack.character_update_history_header}\n{history_text}",
                rules_and_instructions,
                # Character-specific data
                f"{pack.character_update_target_header}\n{character_text}",
                f"{pack.allowed_ids_label}: {allowed_id_pair}",
            ]
        )
        return other_character_ids, "\n\n".join(sections)

    def build_validation_retry_feedback(self, error_summary: str) -> str:
        """Render localized schema-validation feedback appended on retries."""
        return self.prompt_pack.validation_retry_feedback_template.format(
            error_summary=error_summary
        )

    @staticmethod
    def calculate_context_safety_margin(n_ctx: int) -> int:
        """Compute safety margin tokens for chat framing, schema overhead, and retries."""
        if isinstance(n_ctx, bool) or not isinstance(n_ctx, int) or n_ctx <= 0:
            raise ValueError("n_ctx must be a positive integer.")
        return max(
            CONTEXT_SAFETY_MARGIN_MIN_TOKENS,
            int(n_ctx * CONTEXT_SAFETY_MARGIN_RATIO),
        )

    def _build_max_length_summary_placeholder(self, max_length: int) -> str:
        """Build a localized summary placeholder of exactly ``max_length`` characters."""
        if max_length <= 0:
            return ""
        normalized = next(
            (
                cleaned
                for candidate in (
                    self.prompt_pack.summary_placeholder_sample,
                    self.prompt_pack.story_intro,
                    self.prompt_pack.character_update_intro,
                )
                if candidate and (cleaned := " ".join(candidate.split()))
            ),
            "Summary.",
        )
        unit = f"{normalized} "
        repeats = (max_length // len(unit)) + 2
        text = (unit * repeats)[:max_length]
        if text[-1].isspace():
            text = text[:-1] + normalized[-1]
        if text[0].isspace():
            text = normalized[0] + text[1:]
        return text

    @staticmethod
    def _validate_compaction_budget_args(
        *,
        target_context_ratio: float,
        n_ctx: int,
        max_output_tokens: int,
        projected_delta_tokens: int,
        min_verbatim_count: int,
    ) -> None:
        """Validate shared numeric arguments for context projection and cutoff search."""
        if isinstance(n_ctx, bool) or not isinstance(n_ctx, int) or n_ctx <= 0:
            raise ValueError("n_ctx must be a positive integer.")
        if (
            isinstance(target_context_ratio, bool)
            or not isinstance(target_context_ratio, (int, float))
            or not (0.0 < float(target_context_ratio) <= 1.0)
        ):
            raise ValueError("target_context_ratio must be in the range (0.0, 1.0].")
        if (
            isinstance(max_output_tokens, bool)
            or not isinstance(max_output_tokens, int)
            or max_output_tokens < 0
        ):
            raise ValueError("max_output_tokens must be a non-negative integer.")
        if (
            isinstance(projected_delta_tokens, bool)
            or not isinstance(projected_delta_tokens, int)
            or projected_delta_tokens < 0
        ):
            raise ValueError("projected_delta_tokens must be a non-negative integer.")
        if (
            isinstance(min_verbatim_count, bool)
            or not isinstance(min_verbatim_count, int)
            or min_verbatim_count < 0
        ):
            raise ValueError("min_verbatim_count must be a non-negative integer.")

    def count_story_prompt_tokens(
        self,
        session_narrative: SessionNarrative,
        token_counter: TokenCounter,
        *,
        user_input: str = "",
        story_cutoff_index: int | None = None,
        pre_cutoff_story_summary: str | None | object = _UNSET,
    ) -> int:
        """Count the token length of the assembled story-generation prompt."""
        narrative_view: object = session_narrative
        if story_cutoff_index is not None or pre_cutoff_story_summary is not _UNSET:
            overrides: dict[str, object] = {}
            if story_cutoff_index is not None:
                if story_cutoff_index < 0:
                    raise ValueError("story_cutoff_index must be non-negative.")
                overrides["story_cutoff_index"] = story_cutoff_index
            if pre_cutoff_story_summary is not _UNSET:
                overrides["pre_cutoff_story_summary"] = pre_cutoff_story_summary
            narrative_view = _AttributeOverrideProxy(session_narrative, **overrides)

        _, prompt = self.build_story_prompt(
            narrative_view,  # type: ignore[arg-type]
            user_input,
        )
        return token_counter(prompt)

    def count_character_update_prompt_tokens(
        self,
        character: SessionCharacter,
        token_counter: TokenCounter,
        *,
        story_result: StoryCreationResponse | None = None,
        story_cutoff_index: int | None = None,
        pre_cutoff_story_summary: str | None | object = _UNSET,
        memory_cutoff_index: int | None = None,
        pre_cutoff_memory_summary: str | None | object = _UNSET,
    ) -> int:
        """Count the token length of the assembled character-update prompt."""
        character_overrides: dict[str, object] = {}
        if story_cutoff_index is not None or pre_cutoff_story_summary is not _UNSET:
            story_overrides: dict[str, object] = {}
            if story_cutoff_index is not None:
                if story_cutoff_index < 0:
                    raise ValueError("story_cutoff_index must be non-negative.")
                story_overrides["story_cutoff_index"] = story_cutoff_index
            if pre_cutoff_story_summary is not _UNSET:
                story_overrides["pre_cutoff_story_summary"] = pre_cutoff_story_summary
            character_overrides["session_narrative"] = _AttributeOverrideProxy(
                character.session_narrative,
                **story_overrides,
            )

        if memory_cutoff_index is not None:
            if memory_cutoff_index < 0:
                raise ValueError("memory_cutoff_index must be non-negative.")
            character_overrides["memory_cutoff_index"] = memory_cutoff_index
        if pre_cutoff_memory_summary is not _UNSET:
            character_overrides["pre_cutoff_memory_summary"] = pre_cutoff_memory_summary

        character_view: object = (
            _AttributeOverrideProxy(character, **character_overrides)
            if character_overrides
            else character
        )
        effective_story_result = (
            story_result
            if story_result is not None
            else StoryCreationResponse.model_construct(
                contents=[],
                event_summary="",
                new_world_situation="",
                involved_character_ids=[],
            )
        )
        _, prompt = self.build_character_update_prompt(
            character_view,  # type: ignore[arg-type]
            effective_story_result,
        )
        return token_counter(prompt)

    def estimate_story_projected_tokens(
        self,
        session_narrative: SessionNarrative,
        token_counter: TokenCounter,
        *,
        n_ctx: int = N_CTX,
        max_output_tokens: int = MAX_TOKENS,
        projected_user_input_tokens: int = PROJECTED_STORY_USER_INPUT_TOKENS,
        user_input: str = "",
        story_cutoff_index: int | None = None,
        pre_cutoff_story_summary: str | None | object = _UNSET,
    ) -> int:
        """Estimate next-turn story context usage including output, input delta, and safety margin.

        By default ``user_input`` is empty and ``projected_user_input_tokens`` accounts
        for the upcoming turn's user input. Callers supplying an actual ``user_input``
        may pass ``projected_user_input_tokens=0``.
        """
        self._validate_compaction_budget_args(
            target_context_ratio=1.0,
            n_ctx=n_ctx,
            max_output_tokens=max_output_tokens,
            projected_delta_tokens=projected_user_input_tokens,
            min_verbatim_count=0,
        )
        prompt_tokens = self.count_story_prompt_tokens(
            session_narrative,
            token_counter,
            user_input=user_input,
            story_cutoff_index=story_cutoff_index,
            pre_cutoff_story_summary=pre_cutoff_story_summary,
        )
        return (
            prompt_tokens
            + max_output_tokens
            + projected_user_input_tokens
            + self.calculate_context_safety_margin(n_ctx)
        )

    def estimate_character_update_projected_tokens(
        self,
        character: SessionCharacter,
        token_counter: TokenCounter,
        *,
        n_ctx: int = N_CTX,
        max_output_tokens: int = CHARACTER_UPDATE_MAX_TOKENS_CAP,
        projected_next_turn_tokens: int = PROJECTED_CHARACTER_NEXT_TURN_TOKENS,
        story_result: StoryCreationResponse | None = None,
        story_cutoff_index: int | None = None,
        pre_cutoff_story_summary: str | None | object = _UNSET,
        memory_cutoff_index: int | None = None,
        pre_cutoff_memory_summary: str | None | object = _UNSET,
    ) -> int:
        """Estimate next-turn character-update context usage including output, turn delta, and margin.

        By default ``story_result`` is ``None`` and ``projected_next_turn_tokens`` accounts
        for the upcoming generated turn contents. Callers supplying an actual
        ``story_result`` may pass ``projected_next_turn_tokens=0``.
        """
        self._validate_compaction_budget_args(
            target_context_ratio=1.0,
            n_ctx=n_ctx,
            max_output_tokens=max_output_tokens,
            projected_delta_tokens=projected_next_turn_tokens,
            min_verbatim_count=0,
        )
        prompt_tokens = self.count_character_update_prompt_tokens(
            character,
            token_counter,
            story_result=story_result,
            story_cutoff_index=story_cutoff_index,
            pre_cutoff_story_summary=pre_cutoff_story_summary,
            memory_cutoff_index=memory_cutoff_index,
            pre_cutoff_memory_summary=pre_cutoff_memory_summary,
        )
        return (
            prompt_tokens
            + max_output_tokens
            + projected_next_turn_tokens
            + self.calculate_context_safety_margin(n_ctx)
        )

    def find_target_story_cutoff_index(
        self,
        session_narrative: SessionNarrative,
        token_counter: TokenCounter,
        target_context_ratio: float = SUMMARY_TARGET_CONTEXT_RATIO,
        n_ctx: int = N_CTX,
        *,
        max_output_tokens: int = MAX_TOKENS,
        projected_user_input_tokens: int = PROJECTED_STORY_USER_INPUT_TOKENS,
        min_verbatim_turns: int = STORY_MIN_VERBATIM_TURNS,
    ) -> int:
        """Find the smallest ``story_cutoff_index`` that brings projected tokens to ``target_context_ratio``.

        Starts from the narrative's current ``story_cutoff_index``. If the current
        projected token usage is already at or below ``int(n_ctx * target_context_ratio)``,
        the current ``story_cutoff_index`` is returned unchanged. Otherwise, the cutoff
        is incremented by 1 while assuming ``pre_cutoff_story_summary`` fills the active
        ``PromptPack.max_story_summary_length`` until the target budget is reached or the
        ``min_verbatim_turns`` floor is hit.
        """
        self._validate_compaction_budget_args(
            target_context_ratio=target_context_ratio,
            n_ctx=n_ctx,
            max_output_tokens=max_output_tokens,
            projected_delta_tokens=projected_user_input_tokens,
            min_verbatim_count=min_verbatim_turns,
        )
        target_tokens = int(n_ctx * target_context_ratio)
        current_cutoff = session_narrative.story_cutoff_index

        if (
            self.estimate_story_projected_tokens(
                session_narrative,
                token_counter,
                n_ctx=n_ctx,
                max_output_tokens=max_output_tokens,
                projected_user_input_tokens=projected_user_input_tokens,
            )
            <= target_tokens
        ):
            return current_cutoff

        ordered_turns = sorted(
            session_narrative.session_turns,
            key=lambda turn: turn.turn_index,
        )
        if not ordered_turns:
            return current_cutoff

        if min_verbatim_turns == 0:
            floor_cutoff = ordered_turns[-1].turn_index + 1
        elif len(ordered_turns) <= min_verbatim_turns:
            return current_cutoff
        else:
            floor_cutoff = ordered_turns[-min_verbatim_turns].turn_index

        max_cutoff = max(current_cutoff, floor_cutoff)
        if max_cutoff <= current_cutoff:
            return current_cutoff

        max_summary_placeholder = self._build_max_length_summary_placeholder(
            self.prompt_pack.max_story_summary_length
        )
        for candidate_cutoff in range(current_cutoff + 1, max_cutoff + 1):
            projected_tokens = self.estimate_story_projected_tokens(
                session_narrative,
                token_counter,
                n_ctx=n_ctx,
                max_output_tokens=max_output_tokens,
                projected_user_input_tokens=projected_user_input_tokens,
                story_cutoff_index=candidate_cutoff,
                pre_cutoff_story_summary=max_summary_placeholder,
            )
            if projected_tokens <= target_tokens:
                return candidate_cutoff

        return max_cutoff

    def find_target_character_memory_cutoff_index(
        self,
        character: SessionCharacter,
        token_counter: TokenCounter,
        target_context_ratio: float = SUMMARY_TARGET_CONTEXT_RATIO,
        n_ctx: int = N_CTX,
        *,
        story_result: StoryCreationResponse | None = None,
        story_cutoff_index: int | None = None,
        pre_cutoff_story_summary: str | None | object = _UNSET,
        max_output_tokens: int = CHARACTER_UPDATE_MAX_TOKENS_CAP,
        projected_next_turn_tokens: int = PROJECTED_CHARACTER_NEXT_TURN_TOKENS,
        min_verbatim_memories: int = CHARACTER_MIN_VERBATIM_MEMORIES,
    ) -> int:
        """Find the smallest ``memory_cutoff_index`` that brings projected tokens to ``target_context_ratio``.

        Starts from the character's current ``memory_cutoff_index``. If the current
        projected token usage is already at or below ``int(n_ctx * target_context_ratio)``,
        the current ``memory_cutoff_index`` is returned unchanged. Otherwise, the cutoff
        is incremented by 1 while assuming ``pre_cutoff_memory_summary`` fills the active
        ``PromptPack.max_memory_summary_length`` until the target budget is reached or the
        ``min_verbatim_memories`` floor is hit.
        """
        self._validate_compaction_budget_args(
            target_context_ratio=target_context_ratio,
            n_ctx=n_ctx,
            max_output_tokens=max_output_tokens,
            projected_delta_tokens=projected_next_turn_tokens,
            min_verbatim_count=min_verbatim_memories,
        )
        target_tokens = int(n_ctx * target_context_ratio)
        current_cutoff = character.memory_cutoff_index

        if (
            self.estimate_character_update_projected_tokens(
                character,
                token_counter,
                n_ctx=n_ctx,
                max_output_tokens=max_output_tokens,
                projected_next_turn_tokens=projected_next_turn_tokens,
                story_result=story_result,
                story_cutoff_index=story_cutoff_index,
                pre_cutoff_story_summary=pre_cutoff_story_summary,
            )
            <= target_tokens
        ):
            return current_cutoff

        ordered_memories = sorted(
            character.session_character_memories,
            key=lambda memory: memory.session_turn.turn_index,
        )
        if not ordered_memories:
            return current_cutoff

        if min_verbatim_memories == 0:
            floor_cutoff = ordered_memories[-1].session_turn.turn_index + 1
        elif len(ordered_memories) <= min_verbatim_memories:
            return current_cutoff
        else:
            floor_cutoff = ordered_memories[-min_verbatim_memories].session_turn.turn_index

        max_cutoff = max(current_cutoff, floor_cutoff)
        if max_cutoff <= current_cutoff:
            return current_cutoff

        max_summary_placeholder = self._build_max_length_summary_placeholder(
            self.prompt_pack.max_memory_summary_length
        )
        for candidate_cutoff in range(current_cutoff + 1, max_cutoff + 1):
            projected_tokens = self.estimate_character_update_projected_tokens(
                character,
                token_counter,
                n_ctx=n_ctx,
                max_output_tokens=max_output_tokens,
                projected_next_turn_tokens=projected_next_turn_tokens,
                story_result=story_result,
                story_cutoff_index=story_cutoff_index,
                pre_cutoff_story_summary=pre_cutoff_story_summary,
                memory_cutoff_index=candidate_cutoff,
                pre_cutoff_memory_summary=max_summary_placeholder,
            )
            if projected_tokens <= target_tokens:
                return candidate_cutoff

        return max_cutoff
