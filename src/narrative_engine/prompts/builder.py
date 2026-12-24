"""Prompt assembly built from immutable prompt input DTOs and a PromptPack."""

from collections.abc import Callable, Sequence
from dataclasses import replace
from enum import Enum
from typing import Literal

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
from narrative_engine.domain.schemas.llm_io import (
    DialogueOutput,
    LLMDialogueOutput,
    LLMStoryContentItem,
    NarrationOutput,
    StoryContentItem,
    StoryCreationResponse,
)
from narrative_engine.exceptions import InvalidOperationError
from narrative_engine.prompts.base import PromptPack
from narrative_engine.prompts.inputs import (
    BackgroundTransitionCandidateInput,
    CharacterBackgroundTransitionPromptInput,
    CharacterIdentityInput,
    CharacterMemoryInput,
    CharacterMemorySummaryInput,
    CharacterOpinionInput,
    CharacterPromptInput,
    CharacterUpdatePromptInput,
    DialogueInput,
    NarrativeBackgroundTransitionPromptInput,
    NarrativeContextInput,
    StoryPromptInput,
    StorySummaryInput,
    TurnInput,
    TurnMemoryPairInput,
)

# Tokenizer callback that returns the token count for a prompt string.
TokenCounter = Callable[[str], int]


# Sentinel distinguishing omitted summary overrides (keep DTO value) from explicit None (clear summary).
class _UnsetType(Enum):
    UNSET = "UNSET"


_UNSET: Literal[_UnsetType.UNSET] = _UnsetType.UNSET


class PromptBuilder:
    """Assemble localized prompts and compute context-budget token metrics."""

    def __init__(self, prompt_pack: PromptPack):
        """Initialize the builder with a localized prompt pack.

        Args:
            prompt_pack: Immutable bundle of localized templates, labels, and
                output length limits referenced by all formatting and prompt-assembly methods.
        """
        self.prompt_pack = prompt_pack

    @staticmethod
    def format_name_id(name: str, character_id: int) -> str:
        """Format a character name and identifier consistently across prompts.

        Args:
            name: Character display name shown in prompts.
            character_id: Unique character identifier used to build ``name(id:N)``.

        Returns:
            Formatted ``"name(id:N)"`` identifier string.
        """
        return f"{name}(id:{character_id})"

    @classmethod
    def format_character_name_id_pairs(
        cls,
        characters: Sequence[CharacterIdentityInput | CharacterPromptInput],
        *,
        exclude_ids: Sequence[int] | None = None,
    ) -> list[str]:
        """Format all character ``name(id:N)`` pairs for a character sequence.

        Args:
            characters: Sequence of character inputs to format as ``name(id:N)``.
            exclude_ids: Optional character IDs to omit from the output; when ``None``,
                all characters are included. Typically used to exclude the target
                character from ``allowed_ids`` in character-update prompts.

        Returns:
            List of formatted ``"name(id:N)"`` strings.
        """
        excluded = set(exclude_ids or ())
        return [
            cls.format_name_id(character.name, character.id)
            for character in characters
            if character.id not in excluded
        ]

    def format_narrative(self, narrative: NarrativeContextInput) -> str:
        """Render the world title, world setting, current situation, and optional current backdrop.

        Args:
            narrative: Narrative context snapshot containing ``title``,
                ``world_description``, ``situation``, and optional ``current_backdrop``.

        Returns:
            Rendered world header, description, situation, and optional backdrop lines.
        """
        pack = self.prompt_pack
        lines = [
            pack.world_header_template.format(title=narrative.title),
            f"{pack.world_description_label}: {narrative.world_description}",
            f"{pack.world_situation_label}: {narrative.situation}",
        ]
        if narrative.current_backdrop:
            lines.append(f"{pack.world_backdrop_label}: {narrative.current_backdrop}")
        return "\n".join(lines)

    def format_user_note(self, narrative: NarrativeContextInput) -> str | None:
        """Render the optional user-authored note when non-empty.

        Args:
            narrative: Narrative context snapshot carrying an optional ``user_note``.

        Returns:
            Rendered user-note section, or ``None`` if ``user_note`` is empty or whitespace-only.
        """
        note = narrative.user_note
        if not note or not note.strip():
            return None
        return f"{self.prompt_pack.user_note_header}\n{note.strip()}"

    def format_opinion_to_someone(self, opinion: CharacterOpinionInput) -> str:
        """Render an outgoing opinion from a character toward another character.

        Args:
            opinion: Directed opinion held by the current character toward another
                character (``character_id``, ``character_name``, ``opinion``).

        Returns:
            Localized outgoing opinion line.
        """
        name_id = self.format_name_id(opinion.character_name, opinion.character_id)
        return self.prompt_pack.opinion_to_someone_template.format(
            name_id=name_id,
            opinion=opinion.opinion,
        )

    def format_opinion_from_someone(self, opinion: CharacterOpinionInput) -> str:
        """Render an incoming opinion from another character toward this character.

        Args:
            opinion: Directed opinion held by another character (``character_id``,
                ``character_name``) toward the current character.

        Returns:
            Localized incoming opinion line.
        """
        name_id = self.format_name_id(opinion.character_name, opinion.character_id)
        return self.prompt_pack.opinion_from_someone_template.format(
            name_id=name_id,
            opinion=opinion.opinion,
        )

    def format_memory(self, memory: CharacterMemoryInput) -> str:
        """Render a single turn memory entry for a character.

        Args:
            memory: Single character memory entry anchored to ``turn_index``.

        Returns:
            Localized turn-memory entry line.
        """
        return self.prompt_pack.memory_entry_template.format(
            turn_index=memory.turn_index,
            memory=memory.memory,
        )

    def format_character_memory_turn_pair(self, pair: TurnMemoryPairInput) -> str:
        """Render a turn's objective ``event_summary`` paired with the character's memory.

        Args:
            pair: Turn-aligned pair of objective ``event_summary`` (falling back to
                formatted ``dialogues`` or a localized placeholder when empty) and
                the character's subjective ``memory``.

        Returns:
            Rendered turn-memory pair block for compaction prompts.
        """
        event_summary = (pair.event_summary or "").strip()
        if not event_summary:
            if pair.dialogues:
                event_summary = "\n".join(
                    self.format_dialogue(dialogue) for dialogue in pair.dialogues
                )
            else:
                event_summary = self.prompt_pack.memory_summary_no_event_summary
        return self.prompt_pack.memory_summary_turn_pair_template.format(
            turn_index=pair.turn_index,
            event_summary=event_summary,
            memory=pair.memory,
        )

    def format_character(
        self,
        character: CharacterPromptInput,
        *,
        opinion_to_ids: list[int] | None = None,
        opinion_from_ids: list[int] | None = None,
        enable_history: bool = False,
        max_memory_count: int = -1,
        include_allowed_emotions: bool = False,
    ) -> str:
        """Render one character's profile, status, opinions, and optional memories.

        Args:
            character: Character snapshot containing profile, status, memories,
                opinions, and pre-cutoff memory summary metadata.
            opinion_to_ids: Target character IDs whose outgoing opinions must be
                rendered. When ``None``, the outgoing opinions section is omitted;
                raises ``InvalidOperationError`` if any requested ID is missing.
            opinion_from_ids: Source character IDs whose incoming opinions must be
                rendered. When ``None``, the incoming opinions section is omitted;
                raises ``InvalidOperationError`` if any requested ID is missing.
            enable_history: Whether to include the character's memory section
                (``pre_cutoff_memory_summary`` and post-cutoff turn memories).
            max_memory_count: Maximum number of most-recent post-cutoff memories to
                include. ``0`` suppresses the entire memory section, positive values
                keep only the last ``N`` entries, and negative values (default ``-1``)
                include all post-cutoff memories.
            include_allowed_emotions: Whether to append the character's allowed emotion
                marker list (or localized none-configured placeholder). Defaults to ``False``.

        Returns:
            Rendered multi-line character profile block.

        Raises:
            InvalidOperationError: If any requested outgoing or incoming opinion ID is missing.
        """
        pack = self.prompt_pack
        name_id = self.format_name_id(character.name, character.id)
        result = [
            pack.character_header_template.format(name_id=name_id),
            f"{pack.character_background_label}: {character.background_description}",
        ]

        if enable_history and max_memory_count != 0:
            cutoff_index = character.memory_cutoff_index
            pre_cutoff_summary = ""
            ordered_memories = sorted(
                character.memories,
                key=lambda memory: memory.turn_index,
            )
            if cutoff_index > 0:
                memories = [
                    memory
                    for memory in ordered_memories
                    if memory.turn_index >= cutoff_index
                ]
                pre_cutoff_summary = (character.pre_cutoff_memory_summary or "").strip()
            else:
                memories = ordered_memories

            if max_memory_count > 0:
                memories = memories[-max_memory_count:]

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
        if character.current_emotion:
            result.append(f"{pack.character_emotion_label}: {character.current_emotion}")
        if include_allowed_emotions:
            allowed_emotions_text = (
                "|".join(character.available_emotions)
                if character.available_emotions
                else pack.no_allowed_markers_label
            )
            result.append(
                f"{pack.character_allowed_emotions_label}: {allowed_emotions_text}"
            )

        if opinion_to_ids is not None:
            to_ids_set = set(opinion_to_ids)
            opinion_to_result = [pack.opinions_to_others_header]
            for opinion in character.opinions_to_others:
                if opinion.character_id in to_ids_set:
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
                if opinion.character_id in from_ids_set:
                    opinion_from_result.append(self.format_opinion_from_someone(opinion))

            if len(opinion_from_result) < len(from_ids_set) + 1:
                raise InvalidOperationError(
                    f"Character {character.name!r} (id={character.id}) is missing one or more "
                    "incoming opinions required to build its prompt."
                )

            result += opinion_from_result

        return "\n".join(result)

    def format_dialogue(self, dialogue: DialogueInput) -> str:
        """Render a persisted narration or dialogue entry.

        Args:
            dialogue: Persisted narration (``Narration``) or spoken dialogue
                (``Dialogue``) entry. Spoken dialogue requires both ``speaker_id``
                and ``speaker_name``.

        Returns:
            Formatted narration or dialogue line.

        Raises:
            InvalidOperationError: If a ``Dialogue`` entry is missing ``speaker_id`` or ``speaker_name``.
        """
        pack = self.prompt_pack
        if dialogue.kind == "Narration":
            return pack.narration_entry_template.format(content=dialogue.content)

        if dialogue.speaker_id is None or dialogue.speaker_name is None:
            raise InvalidOperationError(
                "Dialogue entry requires both speaker_id and speaker_name."
            )
        name_id = self.format_name_id(dialogue.speaker_name, dialogue.speaker_id)
        return pack.dialogue_entry_template.format(
            name_id=name_id,
            content=dialogue.content,
        )

    def format_story_content_item(self, item: StoryContentItem | LLMStoryContentItem) -> str:
        """Render an unpersisted streamed narration or dialogue output item.

        Args:
            item: Unpersisted LLM story output item (``DialogueOutput``,
                ``LLMDialogueOutput``, or ``NarrationOutput``).

        Returns:
            Formatted narration or dialogue line.

        Raises:
            InvalidOperationError: If ``item`` is not a supported story content type.
        """
        pack = self.prompt_pack
        if isinstance(item, LLMDialogueOutput):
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

    def format_turn(self, turn: TurnInput, *, include_user_input: bool = False) -> str:
        """Render one persisted story turn and its ordered dialogue items.

        Args:
            turn: Persisted turn snapshot containing ``turn_index``, ``user_input``,
                and ordered ``dialogues``.
            include_user_input: Whether to include the turn's raw ``user_input``
                directly beneath the turn header. Defaults to ``False``.

        Returns:
            Rendered turn header and dialogue block.
        """
        pack = self.prompt_pack
        result = [pack.turn_header_template.format(turn_index=turn.turn_index)]

        if include_user_input:
            result.append(turn.user_input)

        for dialogue in turn.dialogues:
            result.append(self.format_dialogue(dialogue))

        return "\n".join(result)

    def format_turn_summary(self, turn: TurnInput) -> str:
        """Render a turn as an objective ``event_summary``, falling back to full turn text if empty.

        Args:
            turn: Persisted turn snapshot to render concisely via ``event_summary``.
                Falls back to ``format_turn(turn, include_user_input=False)`` when
                ``event_summary`` is blank.

        Returns:
            Rendered turn summary line or full turn fallback block.
        """
        summary = (turn.event_summary or "").strip()
        if not summary:
            return self.format_turn(turn, include_user_input=False)
        return self.prompt_pack.turn_summary_entry_template.format(
            turn_index=turn.turn_index,
            event_summary=summary,
        )

    def format_story_summary_turn(self, turn: TurnInput) -> str:
        """Render a persisted turn for story compaction, preserving Dialogue and Narration verbatim.

        Args:
            turn: Persisted turn snapshot containing ``turn_index``, ordered
                ``dialogues`` (preferred verbatim representation), and an optional
                ``event_summary`` used only as fallback when ``dialogues`` is empty.

        Returns:
            Rendered turn block for story compaction prompts.
        """
        if turn.dialogues:
            return self.format_turn(turn, include_user_input=False)
        fallback = (
            (turn.event_summary or "").strip()
            or self.prompt_pack.story_summary_no_turn_content
        )
        return "\n".join(
            [
                self.prompt_pack.turn_header_template.format(
                    turn_index=turn.turn_index
                ),
                fallback,
            ]
        )

    def format_story_history(
        self,
        turns: Sequence[TurnInput],
        *,
        recent_full_turns: int | None = RECENT_FULL_TURNS_COUNT,
        cutoff_index: int = 0,
        pre_cutoff_summary: str | None = None,
    ) -> str:
        """Render story turns with optional pre-cutoff and older-turn summaries.

        If ``cutoff_index > 0``, turns before it are replaced by ``pre_cutoff_summary``
        (when non-empty). For remaining turns, ``recent_full_turns=None`` renders all
        verbatim; otherwise only the most recent ``recent_full_turns`` stay verbatim
        and earlier ones use ``event_summary``.

        Args:
            turns: Sequence of story turns to render; sorted internally by ascending
                ``turn_index``.
            recent_full_turns: Number of most-recent post-cutoff turns kept verbatim.
                ``None`` renders all active turns verbatim, ``<= 0`` summarizes all
                active turns via ``event_summary``, and positive values keep the last
                ``N`` turns verbatim while summarizing earlier active turns.
            cutoff_index: Compaction boundary turn index. When greater than ``0``,
                turns with ``turn_index < cutoff_index`` are omitted in favor of
                ``pre_cutoff_summary`` and only turns at or after the cutoff remain active.
            pre_cutoff_summary: Cumulative summary replacing pre-cutoff turns when
                ``cutoff_index > 0``. Omitted if ``None`` or whitespace-only.

        Returns:
            Rendered story history text combining optional pre-cutoff summary,
            summarized earlier turns, and verbatim recent turns.
        """
        pack = self.prompt_pack
        parts: list[str] = []
        ordered_turns = sorted(turns, key=lambda turn: turn.turn_index)

        if cutoff_index > 0:
            active_turns = [
                turn for turn in ordered_turns if turn.turn_index >= cutoff_index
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
            active_turns = ordered_turns

        if not active_turns:
            return "\n\n".join(parts)

        if recent_full_turns is None:
            older_turns: list[TurnInput] = []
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
        story_input: StoryPromptInput,
        user_input: str,
    ) -> tuple[list[int], str]:
        """Build the story-generation prompt and return ``(allowed_ids, prompt)``.

        Args:
            story_input: Complete story prompt snapshot containing narrative context
                (world setting, situation, user note, turns, cutoff summary) and all
                participating characters.
            user_input: User's action or direction text driving the next story turn.

        Returns:
            Tuple of ``(allowed_ids, prompt)``.
        """
        pack = self.prompt_pack
        narrative = story_input.narrative
        characters = story_input.characters
        character_ids = [character.id for character in characters]
        character_text = "\n\n".join(
            self.format_character(
                character,
                opinion_to_ids=[
                    character_id
                    for character_id in character_ids
                    if character_id != character.id
                ],
                enable_history=False,
                include_allowed_emotions=True,
            )
            for character in characters
        )
        history_text = self.format_story_history(
            narrative.turns,
            recent_full_turns=None,
            cutoff_index=narrative.story_cutoff_index,
            pre_cutoff_summary=narrative.pre_cutoff_story_summary,
        )
        allowed_id_pair = "|".join(
            self.format_character_name_id_pairs(characters)
        )
        allowed_backdrops_text = (
            "|".join(narrative.available_backdrops)
            if narrative.available_backdrops
            else pack.no_allowed_markers_label
        )

        output_instructions = pack.story_output_instructions_template.format(
            max_turn_event_summary_length=pack.max_turn_event_summary_length,
            max_world_situation_length=pack.max_world_situation_length,
        )

        sections = [
            pack.story_intro,
            self.format_narrative(narrative),
        ]
        user_note_section = self.format_user_note(narrative)
        if user_note_section is not None:
            sections.append(user_note_section)
        sections.extend(
            [
                f"{pack.story_characters_header}\n{character_text}",
                f"{pack.story_history_header}\n{history_text or pack.no_previous_story}",
                f"{pack.story_user_input_header}\n{user_input}",
                output_instructions,
                f"{pack.allowed_ids_label}: {allowed_id_pair}",
                f"{pack.allowed_backdrops_label}: {allowed_backdrops_text}",
            ]
        )
        return character_ids, "\n\n".join(sections)

    def build_character_update_prompt(
        self,
        update_input: CharacterUpdatePromptInput,
        story_result: StoryCreationResponse,
    ) -> tuple[list[int], str]:
        """Build a perspective-isolated character-update prompt and return ``(allowed_target_ids, prompt)``.

        Places turn-wide shared context first (for KV-cache prefix reuse) and
        character-specific data (profile, memories, status, opinions, allowed IDs) last.

        Args:
            update_input: Character-update snapshot containing narrative context, the
                target character (with memories, status, and opinions), and identities
                of other participating characters.
            story_result: Newly generated story output for the current turn
                (``contents``). Appended after prior history as the current-turn
                section to inform status, memory, and opinion updates.

        Returns:
            Tuple of ``(allowed_target_ids, prompt)``.
        """
        pack = self.prompt_pack
        narrative = update_input.narrative
        character = update_input.character
        other_character_ids = [
            other.id
            for other in update_input.other_characters
            if other.id != character.id
        ]

        history_parts: list[str] = []
        prior_history = self.format_story_history(
            narrative.turns,
            cutoff_index=narrative.story_cutoff_index,
            pre_cutoff_summary=narrative.pre_cutoff_story_summary,
        )
        if prior_history:
            history_parts.append(prior_history)
        current_turn_lines = [
            self.format_story_content_item(content)
            for content in story_result.contents
        ]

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
            self.format_character_name_id_pairs(
                update_input.other_characters,
                exclude_ids=[character.id],
            )
        )

        sections = [
            # Shared across all characters updated in this turn
            pack.character_update_intro,
            self.format_narrative(narrative),
        ]
        user_note_section = self.format_user_note(narrative)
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

    def _build_background_transition_shared_sections(
        self,
        narrative: NarrativeContextInput,
        story_result: StoryCreationResponse,
    ) -> list[str]:
        """Build the shared prefix sections reused by narrative and character transition prompts.

        Args:
            narrative: Current narrative context snapshot.
            story_result: Newly generated story output for the current turn.

        Returns:
            Ordered list of shared prompt section strings.
        """
        pack = self.prompt_pack
        history_parts: list[str] = []
        prior_history = self.format_story_history(
            narrative.turns,
            cutoff_index=narrative.story_cutoff_index,
            pre_cutoff_summary=narrative.pre_cutoff_story_summary,
        )
        if prior_history:
            history_parts.append(prior_history)

        current_turn_lines = [
            self.format_story_content_item(content)
            for content in story_result.contents
        ]
        current_turn_block = [pack.background_transition_current_turn_header]
        if current_turn_lines:
            current_turn_block.append("\n".join(current_turn_lines))
        current_turn_block.append(
            f"{pack.background_transition_turn_event_summary_label}: {story_result.event_summary}"
        )
        current_turn_block.append(
            f"{pack.background_transition_new_world_situation_label}: {story_result.new_world_situation}"
        )
        history_parts.append("\n".join(current_turn_block))
        history_text = "\n\n".join(history_parts) or pack.no_previous_story

        sections = [
            pack.background_transition_intro,
            self.format_narrative(narrative),
        ]
        user_note_section = self.format_user_note(narrative)
        if user_note_section is not None:
            sections.append(user_note_section)
        sections.append(f"{pack.background_transition_history_header}\n{history_text}")
        return sections

    def _format_background_transition_candidates(
        self,
        candidates: Sequence[BackgroundTransitionCandidateInput],
    ) -> tuple[dict[int, str], str, str]:
        """Format transition candidates (name, ID, and condition only) and return allowed target map.

        Args:
            candidates: Non-empty sequence of outgoing :class:`BackgroundTransitionCandidateInput` items.

        Returns:
            Tuple of ``(allowed_targets, candidates_section, allowed_targets_line)``.

        Raises:
            InvalidOperationError: If ``candidates`` is empty or contains duplicate target IDs.
        """
        if not candidates:
            raise InvalidOperationError(
                "At least one background transition candidate is required to build a transition prompt."
            )

        pack = self.prompt_pack
        allowed_targets: dict[int, str] = {}
        candidate_lines: list[str] = []
        allowed_pairs: list[str] = []

        for candidate in candidates:
            if candidate.target_background_id in allowed_targets:
                raise InvalidOperationError(
                    f"Duplicate transition candidate target_background_id={candidate.target_background_id}."
                )
            allowed_targets[candidate.target_background_id] = candidate.target_background_name
            name_id = self.format_name_id(
                candidate.target_background_name,
                candidate.target_background_id,
            )
            allowed_pairs.append(name_id)
            candidate_lines.append(
                pack.background_transition_candidate_template.format(
                    target_name_id=name_id,
                    condition=candidate.condition,
                )
            )

        candidates_section = (
            f"{pack.background_transition_candidates_header}\n"
            + "\n".join(candidate_lines)
        )
        allowed_targets_line = (
            f"{pack.background_transition_allowed_targets_label}: {'|'.join(allowed_pairs)}"
        )
        return allowed_targets, candidates_section, allowed_targets_line

    def build_narrative_background_transition_prompt(
        self,
        transition_input: NarrativeBackgroundTransitionPromptInput,
        story_result: StoryCreationResponse,
    ) -> tuple[dict[int, str], str]:
        """Build a narrative background transition prompt and return ``(allowed_targets, prompt)``.

        Shares the exact top-level world/history/latest-turn prefix with character transition
        prompts for KV prefix cache reuse, and exposes only candidate ``id``, ``name``, and
        ``condition`` (omitting target background descriptions).

        Args:
            transition_input: Narrative background transition snapshot with outgoing candidates.
            story_result: Newly generated story output for the current turn.

        Returns:
            Tuple of ``(allowed_targets, prompt)``, where ``allowed_targets`` maps
            permitted target background IDs to their names.
        """
        pack = self.prompt_pack
        allowed_targets, candidates_section, allowed_targets_line = (
            self._format_background_transition_candidates(transition_input.candidates)
        )

        sections = self._build_background_transition_shared_sections(
            transition_input.narrative,
            story_result,
        )
        sections.extend(
            [
                "\n".join(
                    [
                        pack.narrative_transition_target_header,
                        f"{pack.background_transition_current_name_label}: {transition_input.current_background_name}",
                    ]
                ),
                candidates_section,
                pack.background_transition_output_instructions,
                allowed_targets_line,
            ]
        )
        return allowed_targets, "\n\n".join(sections)

    def build_character_background_transition_prompt(
        self,
        transition_input: CharacterBackgroundTransitionPromptInput,
        story_result: StoryCreationResponse,
    ) -> tuple[dict[int, str], str]:
        """Build a character background transition prompt and return ``(allowed_targets, prompt)``.

        Shares the exact top-level world/history/latest-turn prefix with narrative and sibling
        character transition prompts for KV prefix cache reuse, then appends the target
        character's post-update state and outgoing transition candidates (``id``, ``name``,
        ``condition`` only).

        Args:
            transition_input: Character background transition snapshot with post-update character
                state and outgoing candidates.
            story_result: Newly generated story output for the current turn.

        Returns:
            Tuple of ``(allowed_targets, prompt)``, where ``allowed_targets`` maps
            permitted target background IDs to their names.
        """
        pack = self.prompt_pack
        character = transition_input.character
        allowed_targets, candidates_section, allowed_targets_line = (
            self._format_background_transition_candidates(transition_input.candidates)
        )

        opinion_to_ids = (
            [opinion.character_id for opinion in character.opinions_to_others]
            if character.opinions_to_others
            else None
        )
        character_text = self.format_character(
            character,
            opinion_to_ids=opinion_to_ids,
            opinion_from_ids=None,
            enable_history=True,
        )

        sections = self._build_background_transition_shared_sections(
            transition_input.narrative,
            story_result,
        )
        sections.extend(
            [
                "\n".join(
                    [
                        pack.character_transition_target_header,
                        f"{pack.background_transition_current_name_label}: {transition_input.current_background_name}",
                        character_text,
                    ]
                ),
                pack.character_transition_perspective_rule,
                candidates_section,
                pack.background_transition_output_instructions,
                allowed_targets_line,
            ]
        )
        return allowed_targets, "\n\n".join(sections)

    def build_story_summary_prompt(
        self,
        summary_input: StorySummaryInput,
        target_turn_index: int,
        token_counter: TokenCounter,
        n_ctx: int = N_CTX,
        *,
        max_output_tokens: int = MAX_TOKENS,
    ) -> str:
        """Build a story compaction prompt summarizing narrative progression up through ``target_turn_index``.

        By default, includes all chronological turns from the oldest persisted turn
        through ``target_turn_index`` with Dialogue and Narration preserved verbatim.
        If the assembled prompt exceeds the available context budget derived from
        ``n_ctx``, trims the oldest turns, incorporates the narrative's existing
        ``pre_cutoff_story_summary`` with ``story_cutoff_index`` (when valid for
        ``target_turn_index``), and packs as many recent turns backward from
        ``target_turn_index`` as fit.

        Args:
            summary_input: Story compaction snapshot with narrative identity, world
                description, existing cutoff metadata (``story_cutoff_index``,
                ``pre_cutoff_story_summary``), and persisted turns.
            target_turn_index: Inclusive upper bound turn index (non-negative int) to
                summarize; only ``turns`` with ``turn_index <= target_turn_index``
                are considered.
            token_counter: Tokenizer callback used to measure assembled prompt tokens
                for budget checks and binary search over recent turns.
            n_ctx: Total model context window size in tokens, used to derive
                ``max_prompt_tokens = n_ctx - max_output_tokens - safety_margin``.
            max_output_tokens: Output tokens reserved for the generated summary,
                subtracted from the available prompt token budget.

        Returns:
            Assembled story compaction prompt string fitting within the context budget.

        Raises:
            ValueError: If numeric arguments are invalid.
            InvalidOperationError: If there are no turns/summary up through
                ``target_turn_index``, or if even the minimal prompt cannot fit
                within the available token budget.
        """
        if (
            isinstance(target_turn_index, bool)
            or not isinstance(target_turn_index, int)
            or target_turn_index < 0
        ):
            raise ValueError("target_turn_index must be a non-negative integer.")

        self._validate_compaction_budget_args(
            target_context_ratio=1.0,
            n_ctx=n_ctx,
            max_output_tokens=max_output_tokens,
            projected_delta_tokens=0,
            min_verbatim_count=0,
        )

        pack = self.prompt_pack
        safety_margin = self.calculate_context_safety_margin(n_ctx)
        max_prompt_tokens = n_ctx - max_output_tokens - safety_margin

        ordered_turns = sorted(
            (
                turn
                for turn in summary_input.turns
                if turn.turn_index <= target_turn_index
            ),
            key=lambda turn: turn.turn_index,
        )
        formatted_turns = [
            self.format_story_summary_turn(turn)
            for turn in ordered_turns
        ]

        cutoff_index = summary_input.story_cutoff_index
        existing_summary = (summary_input.pre_cutoff_story_summary or "").strip()
        use_existing_summary = (
            0 < cutoff_index <= target_turn_index + 1
            and bool(existing_summary)
        )

        intro_section = pack.story_summary_intro_template.format(
            target_turn_index=target_turn_index,
        )
        world_profile = "\n".join(
            [
                pack.world_header_template.format(title=summary_input.title),
                f"{pack.world_description_label}: {summary_input.world_description}",
            ]
        )
        world_section = f"{pack.story_summary_world_header}\n{world_profile}"
        output_instructions_section = (
            pack.story_summary_output_instructions_template.format(
                target_turn_index=target_turn_index,
                max_story_summary_length=pack.max_story_summary_length,
            )
        )

        existing_summary_section: str | None = None
        if use_existing_summary:
            last_summarized_turn_index = cutoff_index - 1
            existing_header = (
                pack.story_summary_existing_summary_header_template.format(
                    cutoff_index=cutoff_index,
                    last_summarized_turn_index=last_summarized_turn_index,
                )
            )
            existing_guidance = (
                pack.story_summary_existing_summary_guidance_template.format(
                    cutoff_index=cutoff_index,
                    last_summarized_turn_index=last_summarized_turn_index,
                )
            )
            existing_summary_section = (
                f"{existing_header}\n{existing_guidance}\n\n{existing_summary}"
            )

        def _render(
            *,
            include_existing_summary: bool,
            selected_turn_texts: list[str],
        ) -> str:
            """Assemble candidate story-summary prompt sections.

            Args:
                include_existing_summary: Whether to include the existing
                    ``pre_cutoff_story_summary`` section in the prompt.
                selected_turn_texts: Pre-formatted turn blocks to embed
                    in the prompt body.

            Returns:
                Joined candidate story summary prompt string.
            """
            sections = [intro_section, world_section]
            if include_existing_summary and existing_summary_section is not None:
                sections.append(existing_summary_section)
            if selected_turn_texts:
                sections.append(
                    f"{pack.story_summary_turns_header}\n"
                    + "\n\n".join(selected_turn_texts)
                )
            sections.append(output_instructions_section)
            return "\n\n".join(sections)

        if not formatted_turns:
            if not use_existing_summary:
                raise InvalidOperationError(
                    f"Narrative {summary_input.title!r} "
                    f"(id={summary_input.narrative_id}) has no turns "
                    f"up to turn {target_turn_index} to summarize."
                )
            summary_only_prompt = _render(
                include_existing_summary=True,
                selected_turn_texts=[],
            )
            if token_counter(summary_only_prompt) > max_prompt_tokens:
                raise InvalidOperationError(
                    f"Cannot fit story summary prompt for "
                    f"{summary_input.title!r} (id={summary_input.narrative_id}) "
                    f"within the available token budget "
                    f"({max_prompt_tokens} prompt tokens from n_ctx={n_ctx})."
                )
            return summary_only_prompt

        full_prompt = _render(
            include_existing_summary=False,
            selected_turn_texts=formatted_turns,
        )
        if token_counter(full_prompt) <= max_prompt_tokens:
            return full_prompt

        if use_existing_summary:
            zero_turn_prompt = _render(
                include_existing_summary=True,
                selected_turn_texts=[],
            )
            if token_counter(zero_turn_prompt) > max_prompt_tokens:
                raise InvalidOperationError(
                    f"Cannot fit story summary prompt for "
                    f"{summary_input.title!r} (id={summary_input.narrative_id}) "
                    f"within the available token budget "
                    f"({max_prompt_tokens} prompt tokens from n_ctx={n_ctx})."
                )
            best_prompt: str | None = zero_turn_prompt
        else:
            best_prompt = None

        low = 1
        high = len(formatted_turns)
        while low <= high:
            mid = (low + high) // 2
            candidate = _render(
                include_existing_summary=use_existing_summary,
                selected_turn_texts=formatted_turns[-mid:],
            )
            if token_counter(candidate) <= max_prompt_tokens:
                best_prompt = candidate
                low = mid + 1
            else:
                high = mid - 1

        if best_prompt is None:
            raise InvalidOperationError(
                f"Cannot fit story summary prompt for "
                f"{summary_input.title!r} (id={summary_input.narrative_id}) "
                f"within the available token budget "
                f"({max_prompt_tokens} prompt tokens from n_ctx={n_ctx})."
            )

        return best_prompt

    def build_character_memory_summary_prompt(
        self,
        summary_input: CharacterMemorySummaryInput,
        target_turn_index: int,
        token_counter: TokenCounter,
        n_ctx: int = N_CTX,
        *,
        max_output_tokens: int = CHARACTER_UPDATE_MAX_TOKENS_CAP,
    ) -> str:
        """Build a character memory compaction prompt summarizing history up through ``target_turn_index``.

        By default, includes all chronological ``(event_summary, memory)`` pairs
        from the character's oldest memory through ``target_turn_index``. If the
        assembled prompt exceeds the available context budget derived from
        ``n_ctx``, falls back to incorporating the character's existing
        ``pre_cutoff_memory_summary`` (when valid for ``target_turn_index``) and
        packs as many recent turns backward from ``target_turn_index`` as fit.

        Args:
            summary_input: Character memory compaction snapshot with character
                identity, background, existing cutoff metadata
                (``memory_cutoff_index``, ``pre_cutoff_memory_summary``), and
                per-turn ``(event_summary, memory)`` pairs.
            target_turn_index: Inclusive upper bound turn index (non-negative int) to
                summarize; only ``turn_pairs`` with ``turn_index <= target_turn_index``
                are considered.
            token_counter: Tokenizer callback used to measure assembled prompt tokens
                for budget checks and binary search over recent turn pairs.
            n_ctx: Total model context window size in tokens, used to derive
                ``max_prompt_tokens = n_ctx - max_output_tokens - safety_margin``.
            max_output_tokens: Output tokens reserved for the generated summary,
                subtracted from the available prompt token budget.

        Returns:
            Assembled character memory compaction prompt string fitting within the context budget.

        Raises:
            ValueError: If numeric arguments are invalid.
            InvalidOperationError: If there are no memories/summary up through
                ``target_turn_index``, or if even the minimal prompt cannot fit
                within the available token budget.
        """
        if (
            isinstance(target_turn_index, bool)
            or not isinstance(target_turn_index, int)
            or target_turn_index < 0
        ):
            raise ValueError("target_turn_index must be a non-negative integer.")

        self._validate_compaction_budget_args(
            target_context_ratio=1.0,
            n_ctx=n_ctx,
            max_output_tokens=max_output_tokens,
            projected_delta_tokens=0,
            min_verbatim_count=0,
        )

        pack = self.prompt_pack
        safety_margin = self.calculate_context_safety_margin(n_ctx)
        max_prompt_tokens = n_ctx - max_output_tokens - safety_margin

        ordered_pairs = sorted(
            (
                pair
                for pair in summary_input.turn_pairs
                if pair.turn_index <= target_turn_index
            ),
            key=lambda pair: pair.turn_index,
        )
        formatted_pairs = [
            self.format_character_memory_turn_pair(pair)
            for pair in ordered_pairs
        ]

        cutoff_index = summary_input.memory_cutoff_index
        existing_summary = (summary_input.pre_cutoff_memory_summary or "").strip()
        use_existing_summary = (
                0 < cutoff_index <= target_turn_index + 1
                and bool(existing_summary)
        )

        intro_section = pack.memory_summary_intro_template.format(
            target_turn_index=target_turn_index,
        )
        name_id = self.format_name_id(
            summary_input.character_name,
            summary_input.character_id,
        )
        character_profile = "\n".join(
            [
                pack.character_header_template.format(name_id=name_id),
                f"{pack.character_background_label}: {summary_input.background_description}",
            ]
        )
        character_section = f"{pack.memory_summary_character_header}\n{character_profile}"
        output_instructions_section = (
            pack.memory_summary_output_instructions_template.format(
                target_turn_index=target_turn_index,
                max_memory_summary_length=pack.max_memory_summary_length,
            )
        )

        existing_summary_section: str | None = None
        if use_existing_summary:
            last_summarized_turn_index = cutoff_index - 1
            existing_header = (
                pack.memory_summary_existing_summary_header_template.format(
                    cutoff_index=cutoff_index,
                    last_summarized_turn_index=last_summarized_turn_index,
                )
            )
            existing_guidance = (
                pack.memory_summary_existing_summary_guidance_template.format(
                    cutoff_index=cutoff_index,
                    last_summarized_turn_index=last_summarized_turn_index,
                )
            )
            existing_summary_section = (
                f"{existing_header}\n{existing_guidance}\n\n{existing_summary}"
            )

        def _render(
            *,
            include_existing_summary: bool,
            selected_pair_texts: list[str],
        ) -> str:
            """Assemble candidate memory-summary prompt sections.

            Args:
                include_existing_summary: Whether to include the existing
                    ``pre_cutoff_memory_summary`` section in the prompt.
                selected_pair_texts: Pre-formatted turn/memory pair blocks to embed
                    in the prompt body.

            Returns:
                Joined candidate character memory summary prompt string.
            """
            sections = [intro_section, character_section]
            if include_existing_summary and existing_summary_section is not None:
                sections.append(existing_summary_section)
            if selected_pair_texts:
                sections.append(
                    f"{pack.memory_summary_turn_pairs_header}\n"
                    + "\n\n".join(selected_pair_texts)
                )
            sections.append(output_instructions_section)
            return "\n\n".join(sections)

        if not formatted_pairs:
            if not use_existing_summary:
                raise InvalidOperationError(
                    f"Character {summary_input.character_name!r} "
                    f"(id={summary_input.character_id}) has no memories "
                    f"up to turn {target_turn_index} to summarize."
                )
            summary_only_prompt = _render(
                include_existing_summary=True,
                selected_pair_texts=[],
            )
            if token_counter(summary_only_prompt) > max_prompt_tokens:
                raise InvalidOperationError(
                    f"Cannot fit character memory summary prompt for "
                    f"{summary_input.character_name!r} (id={summary_input.character_id}) "
                    f"within the available token budget "
                    f"({max_prompt_tokens} prompt tokens from n_ctx={n_ctx})."
                )
            return summary_only_prompt

        full_prompt = _render(
            include_existing_summary=False,
            selected_pair_texts=formatted_pairs,
        )
        if token_counter(full_prompt) <= max_prompt_tokens:
            return full_prompt

        if use_existing_summary:
            zero_pair_prompt = _render(
                include_existing_summary=True,
                selected_pair_texts=[],
            )
            if token_counter(zero_pair_prompt) > max_prompt_tokens:
                raise InvalidOperationError(
                    f"Cannot fit character memory summary prompt for "
                    f"{summary_input.character_name!r} (id={summary_input.character_id}) "
                    f"within the available token budget "
                    f"({max_prompt_tokens} prompt tokens from n_ctx={n_ctx})."
                )
            best_prompt: str | None = zero_pair_prompt
        else:
            best_prompt = None

        low = 1
        high = len(formatted_pairs)
        while low <= high:
            mid = (low + high) // 2
            candidate = _render(
                include_existing_summary=use_existing_summary,
                selected_pair_texts=formatted_pairs[-mid:],
            )
            if token_counter(candidate) <= max_prompt_tokens:
                best_prompt = candidate
                low = mid + 1
            else:
                high = mid - 1

        if best_prompt is None:
            raise InvalidOperationError(
                f"Cannot fit character memory summary prompt for "
                f"{summary_input.character_name!r} (id={summary_input.character_id}) "
                f"within the available token budget "
                f"({max_prompt_tokens} prompt tokens from n_ctx={n_ctx})."
            )

        return best_prompt

    def build_validation_retry_feedback(self, error_summary: str) -> str:
        """Render localized schema-validation feedback appended on retries.

        Args:
            error_summary: Concise description of the schema or validation failure
                injected into the retry feedback template.

        Returns:
            Localized validation retry feedback string.
        """
        return self.prompt_pack.validation_retry_feedback_template.format(
            error_summary=error_summary
        )

    @staticmethod
    def calculate_context_safety_margin(n_ctx: int) -> int:
        """Compute safety margin tokens for chat framing, schema overhead, and retries.

        Args:
            n_ctx: Total model context window size (positive integer) used to compute
                ``max(CONTEXT_SAFETY_MARGIN_MIN_TOKENS, int(n_ctx * CONTEXT_SAFETY_MARGIN_RATIO))``.

        Returns:
            Reserved safety-margin token count.

        Raises:
            ValueError: If ``n_ctx`` is not a positive integer.
        """
        if isinstance(n_ctx, bool) or not isinstance(n_ctx, int) or n_ctx <= 0:
            raise ValueError("n_ctx must be a positive integer.")
        return max(
            CONTEXT_SAFETY_MARGIN_MIN_TOKENS,
            int(n_ctx * CONTEXT_SAFETY_MARGIN_RATIO),
        )

    def _build_max_length_summary_placeholder(self, max_length: int) -> str:
        """Build a localized summary placeholder of exactly ``max_length`` characters.

        Args:
            max_length: Exact character length of the synthetic summary placeholder
                used during cutoff search to conservatively estimate worst-case
                summary token size.

        Returns:
            Localized placeholder string of length ``max_length`` (or ``""`` when ``<= 0``).
        """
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
        """Validate shared numeric arguments for context projection and cutoff search.

        Args:
            target_context_ratio: Desired post-compaction fraction of ``n_ctx``
                in the range ``(0.0, 1.0]``.
            n_ctx: Total model context window size (positive integer).
            max_output_tokens: Output tokens reserved for the LLM response
                (non-negative integer).
            projected_delta_tokens: Expected token growth from the next turn's
                input or story content (non-negative integer).
            min_verbatim_count: Minimum number of recent turns or memories preserved
                verbatim during cutoff search (non-negative integer).

        Raises:
            ValueError: If any numeric budget argument is out of range or boolean.
        """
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
        story_input: StoryPromptInput,
        token_counter: TokenCounter,
        *,
        user_input: str = "",
        story_cutoff_index: int | None = None,
        pre_cutoff_story_summary: str | None | _UnsetType = _UNSET,
    ) -> int:
        """Count the token length of the assembled story-generation prompt.

        Args:
            story_input: Story prompt input snapshot to measure.
            token_counter: Tokenizer callback returning the token count of the
                assembled prompt string.
            user_input: User input text to include in the measured prompt; defaults
                to an empty string.
            story_cutoff_index: Optional non-negative override for
                ``story_input.narrative.story_cutoff_index`` during simulation.
                When ``None``, keeps the snapshot's existing value.
            pre_cutoff_story_summary: Optional override for
                ``story_input.narrative.pre_cutoff_story_summary``. Defaults to
                ``_UNSET`` (keep existing value); pass ``None`` or a string to override.

        Returns:
            Token count returned by ``token_counter``.

        Raises:
            ValueError: If ``story_cutoff_index`` is negative or boolean.
        """
        effective_input = story_input
        if story_cutoff_index is not None or not isinstance(
            pre_cutoff_story_summary, _UnsetType
        ):
            if story_cutoff_index is not None and (
                isinstance(story_cutoff_index, bool) or story_cutoff_index < 0
            ):
                raise ValueError("story_cutoff_index must be non-negative.")
            narrative = story_input.narrative
            effective_narrative = replace(
                narrative,
                story_cutoff_index=(
                    narrative.story_cutoff_index
                    if story_cutoff_index is None
                    else story_cutoff_index
                ),
                pre_cutoff_story_summary=(
                    narrative.pre_cutoff_story_summary
                    if isinstance(pre_cutoff_story_summary, _UnsetType)
                    else pre_cutoff_story_summary
                ),
            )
            effective_input = replace(story_input, narrative=effective_narrative)

        _, prompt = self.build_story_prompt(effective_input, user_input)
        return token_counter(prompt)

    def count_character_update_prompt_tokens(
        self,
        update_input: CharacterUpdatePromptInput,
        token_counter: TokenCounter,
        *,
        story_result: StoryCreationResponse | None = None,
        story_cutoff_index: int | None = None,
        pre_cutoff_story_summary: str | None | _UnsetType = _UNSET,
        memory_cutoff_index: int | None = None,
        pre_cutoff_memory_summary: str | None | _UnsetType = _UNSET,
    ) -> int:
        """Count the token length of the assembled character-update prompt.

        Args:
            update_input: Character-update prompt input snapshot to measure.
            token_counter: Tokenizer callback returning the token count of the
                assembled prompt string.
            story_result: Current-turn story result. When ``None``, constructs an
                empty ``StoryCreationResponse`` (e.g., for post-turn next-turn estimates).
            story_cutoff_index: Optional non-negative override for
                ``update_input.narrative.story_cutoff_index``. Keeps existing value if ``None``.
            pre_cutoff_story_summary: Optional override for
                ``update_input.narrative.pre_cutoff_story_summary``. Defaults to
                ``_UNSET`` (keep existing); pass ``None`` or a string to override.
            memory_cutoff_index: Optional non-negative override for
                ``update_input.character.memory_cutoff_index``. Keeps existing value if ``None``.
            pre_cutoff_memory_summary: Optional override for
                ``update_input.character.pre_cutoff_memory_summary``. Defaults to
                ``_UNSET`` (keep existing); pass ``None`` or a string to override.

        Returns:
            Token count returned by ``token_counter``.

        Raises:
            ValueError: If ``story_cutoff_index`` or ``memory_cutoff_index`` is negative or boolean.
        """
        effective_narrative = update_input.narrative
        if story_cutoff_index is not None or not isinstance(
            pre_cutoff_story_summary, _UnsetType
        ):
            if story_cutoff_index is not None and (
                isinstance(story_cutoff_index, bool) or story_cutoff_index < 0
            ):
                raise ValueError("story_cutoff_index must be non-negative.")
            effective_narrative = replace(
                effective_narrative,
                story_cutoff_index=(
                    effective_narrative.story_cutoff_index
                    if story_cutoff_index is None
                    else story_cutoff_index
                ),
                pre_cutoff_story_summary=(
                    effective_narrative.pre_cutoff_story_summary
                    if isinstance(pre_cutoff_story_summary, _UnsetType)
                    else pre_cutoff_story_summary
                ),
            )

        effective_character = update_input.character
        if memory_cutoff_index is not None or not isinstance(
            pre_cutoff_memory_summary, _UnsetType
        ):
            if memory_cutoff_index is not None and (
                isinstance(memory_cutoff_index, bool) or memory_cutoff_index < 0
            ):
                raise ValueError("memory_cutoff_index must be non-negative.")
            effective_character = replace(
                effective_character,
                memory_cutoff_index=(
                    effective_character.memory_cutoff_index
                    if memory_cutoff_index is None
                    else memory_cutoff_index
                ),
                pre_cutoff_memory_summary=(
                    effective_character.pre_cutoff_memory_summary
                    if isinstance(pre_cutoff_memory_summary, _UnsetType)
                    else pre_cutoff_memory_summary
                ),
            )

        effective_input = (
            replace(
                update_input,
                narrative=effective_narrative,
                character=effective_character,
            )
            if (
                effective_narrative is not update_input.narrative
                or effective_character is not update_input.character
            )
            else update_input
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
            effective_input,
            effective_story_result,
        )
        return token_counter(prompt)

    def estimate_story_projected_tokens(
        self,
        story_input: StoryPromptInput,
        token_counter: TokenCounter,
        *,
        n_ctx: int = N_CTX,
        max_output_tokens: int = MAX_TOKENS,
        projected_user_input_tokens: int = PROJECTED_STORY_USER_INPUT_TOKENS,
        user_input: str = "",
        story_cutoff_index: int | None = None,
        pre_cutoff_story_summary: str | None | _UnsetType = _UNSET,
    ) -> int:
        """Estimate next-turn story context tokens (prompt + output + input delta + safety margin).

        Pass ``projected_user_input_tokens=0`` when supplying an actual ``user_input``.

        Args:
            story_input: Story prompt snapshot to project next-turn context usage for.
            token_counter: Tokenizer callback used to measure the assembled prompt.
            n_ctx: Total model context window size, used for argument validation and
                safety-margin calculation.
            max_output_tokens: Output tokens reserved for the next story generation.
            projected_user_input_tokens: Estimated token allowance for the upcoming
                user input; set to ``0`` when passing a real ``user_input`` to avoid
                double counting.
            user_input: Optional actual user input text to include in the prompt count.
            story_cutoff_index: Optional simulated story cutoff index override.
                Keeps the snapshot's existing cutoff when ``None``.
            pre_cutoff_story_summary: Optional simulated pre-cutoff story summary
                override. Defaults to ``_UNSET`` (keep existing).

        Returns:
            Total projected next-turn story token usage.
        """
        self._validate_compaction_budget_args(
            target_context_ratio=1.0,
            n_ctx=n_ctx,
            max_output_tokens=max_output_tokens,
            projected_delta_tokens=projected_user_input_tokens,
            min_verbatim_count=0,
        )
        prompt_tokens = self.count_story_prompt_tokens(
            story_input,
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
        update_input: CharacterUpdatePromptInput,
        token_counter: TokenCounter,
        *,
        n_ctx: int = N_CTX,
        max_output_tokens: int = CHARACTER_UPDATE_MAX_TOKENS_CAP,
        projected_next_turn_tokens: int = PROJECTED_CHARACTER_NEXT_TURN_TOKENS,
        story_result: StoryCreationResponse | None = None,
        story_cutoff_index: int | None = None,
        pre_cutoff_story_summary: str | None | _UnsetType = _UNSET,
        memory_cutoff_index: int | None = None,
        pre_cutoff_memory_summary: str | None | _UnsetType = _UNSET,
    ) -> int:
        """Estimate next-turn character-update tokens (prompt + output + turn delta + safety margin).

        Pass ``projected_next_turn_tokens=0`` when supplying an actual ``story_result``.

        Args:
            update_input: Character-update snapshot to project next-turn context usage for.
            token_counter: Tokenizer callback used to measure the assembled prompt.
            n_ctx: Total model context window size, used for argument validation and
                safety-margin calculation.
            max_output_tokens: Output tokens reserved for the character-update response.
            projected_next_turn_tokens: Estimated token allowance for the newly
                generated story content in the next turn; set to ``0`` when passing
                an actual ``story_result`` to avoid double counting.
            story_result: Optional actual current-turn story output. When ``None``,
                an empty result is assumed and ``projected_next_turn_tokens`` covers
                the expected turn delta.
            story_cutoff_index: Optional simulated story cutoff index override.
                Keeps the existing value when ``None``.
            pre_cutoff_story_summary: Optional simulated pre-cutoff story summary
                override. Defaults to ``_UNSET`` (keep existing).
            memory_cutoff_index: Optional simulated character memory cutoff index
                override. Keeps the existing value when ``None``.
            pre_cutoff_memory_summary: Optional simulated pre-cutoff character memory
                summary override. Defaults to ``_UNSET`` (keep existing).

        Returns:
            Total projected next-turn character-update token usage.
        """
        self._validate_compaction_budget_args(
            target_context_ratio=1.0,
            n_ctx=n_ctx,
            max_output_tokens=max_output_tokens,
            projected_delta_tokens=projected_next_turn_tokens,
            min_verbatim_count=0,
        )
        prompt_tokens = self.count_character_update_prompt_tokens(
            update_input,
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
        story_input: StoryPromptInput,
        token_counter: TokenCounter,
        target_context_ratio: float = SUMMARY_TARGET_CONTEXT_RATIO,
        n_ctx: int = N_CTX,
        *,
        max_output_tokens: int = MAX_TOKENS,
        projected_user_input_tokens: int = PROJECTED_STORY_USER_INPUT_TOKENS,
        min_verbatim_turns: int = STORY_MIN_VERBATIM_TURNS,
    ) -> int:
        """Return the smallest ``story_cutoff_index`` fitting within ``int(n_ctx * target_context_ratio)``.

        Advances from the current cutoff while assuming a max-length pre-cutoff
        summary, stopping at ``min_verbatim_turns`` if the target cannot be met.

        Args:
            story_input: Story prompt input snapshot to search for a target cutoff.
            token_counter: Tokenizer callback used to evaluate projected tokens at
                each candidate cutoff.
            target_context_ratio: Desired post-compaction fraction of ``n_ctx`` in
                ``(0.0, 1.0]``, defining the token target ``int(n_ctx * ratio)``.
            n_ctx: Total model context window size, used to compute the token target
                and safety margin.
            max_output_tokens: Story response output tokens included in the projection.
            projected_user_input_tokens: Expected next-turn user input tokens included
                in the projection.
            min_verbatim_turns: Minimum number of most-recent turns that must remain
                uncompacted even if the target ratio cannot be reached. ``0`` allows
                compacting all turns.

        Returns:
            Smallest ``story_cutoff_index`` achieving the target context ratio, or the
            highest cutoff permitted by ``min_verbatim_turns``.
        """
        self._validate_compaction_budget_args(
            target_context_ratio=target_context_ratio,
            n_ctx=n_ctx,
            max_output_tokens=max_output_tokens,
            projected_delta_tokens=projected_user_input_tokens,
            min_verbatim_count=min_verbatim_turns,
        )
        target_tokens = int(n_ctx * target_context_ratio)
        current_cutoff = story_input.narrative.story_cutoff_index

        if (
            self.estimate_story_projected_tokens(
                story_input,
                token_counter,
                n_ctx=n_ctx,
                max_output_tokens=max_output_tokens,
                projected_user_input_tokens=projected_user_input_tokens,
            )
            <= target_tokens
        ):
            return current_cutoff

        ordered_turns = sorted(
            story_input.narrative.turns,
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
                story_input,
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
        update_input: CharacterUpdatePromptInput,
        token_counter: TokenCounter,
        target_context_ratio: float = SUMMARY_TARGET_CONTEXT_RATIO,
        n_ctx: int = N_CTX,
        *,
        story_result: StoryCreationResponse | None = None,
        story_cutoff_index: int | None = None,
        pre_cutoff_story_summary: str | None | _UnsetType = _UNSET,
        max_output_tokens: int = CHARACTER_UPDATE_MAX_TOKENS_CAP,
        projected_next_turn_tokens: int = PROJECTED_CHARACTER_NEXT_TURN_TOKENS,
        min_verbatim_memories: int = CHARACTER_MIN_VERBATIM_MEMORIES,
    ) -> int:
        """Return the smallest ``memory_cutoff_index`` fitting within ``int(n_ctx * target_context_ratio)``.

        Advances from the current cutoff while assuming a max-length pre-cutoff
        summary, stopping at ``min_verbatim_memories`` if the target cannot be met.

        Args:
            update_input: Character-update snapshot to search for a target memory cutoff.
            token_counter: Tokenizer callback used to evaluate projected tokens at
                each candidate memory cutoff.
            target_context_ratio: Desired post-compaction fraction of ``n_ctx`` in
                ``(0.0, 1.0]``, defining the token target ``int(n_ctx * ratio)``.
            n_ctx: Total model context window size, used to compute the token target
                and safety margin.
            story_result: Optional actual current-turn story output. Assumes an empty
                result when ``None``.
            story_cutoff_index: Optional simulated story cutoff index override when
                evaluating memory compaction alongside a pending or newly applied
                story compaction. Keeps existing value when ``None``.
            pre_cutoff_story_summary: Optional simulated story summary paired with
                ``story_cutoff_index``. Defaults to ``_UNSET`` (keep existing).
            max_output_tokens: Character-update response output tokens included in
                the projection.
            projected_next_turn_tokens: Expected next-turn story tokens included in
                the projection.
            min_verbatim_memories: Minimum number of most-recent memories that must
                remain uncompacted even if the target ratio cannot be reached. ``0``
                allows compacting all memories.

        Returns:
            Smallest ``memory_cutoff_index`` achieving the target context ratio, or the
            highest cutoff permitted by ``min_verbatim_memories``.
        """
        self._validate_compaction_budget_args(
            target_context_ratio=target_context_ratio,
            n_ctx=n_ctx,
            max_output_tokens=max_output_tokens,
            projected_delta_tokens=projected_next_turn_tokens,
            min_verbatim_count=min_verbatim_memories,
        )
        target_tokens = int(n_ctx * target_context_ratio)
        current_cutoff = update_input.character.memory_cutoff_index

        if (
            self.estimate_character_update_projected_tokens(
                update_input,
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
            update_input.character.memories,
            key=lambda memory: memory.turn_index,
        )
        if not ordered_memories:
            return current_cutoff

        if min_verbatim_memories == 0:
            floor_cutoff = ordered_memories[-1].turn_index + 1
        elif len(ordered_memories) <= min_verbatim_memories:
            return current_cutoff
        else:
            floor_cutoff = ordered_memories[-min_verbatim_memories].turn_index

        max_cutoff = max(current_cutoff, floor_cutoff)
        if max_cutoff <= current_cutoff:
            return current_cutoff

        max_summary_placeholder = self._build_max_length_summary_placeholder(
            self.prompt_pack.max_memory_summary_length
        )
        for candidate_cutoff in range(current_cutoff + 1, max_cutoff + 1):
            projected_tokens = self.estimate_character_update_projected_tokens(
                update_input,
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
