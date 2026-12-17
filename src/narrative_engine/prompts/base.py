"""Core PromptPack definition for localized prompt templates."""

from dataclasses import dataclass

from narrative_engine.config import (
    MAX_CHARACTER_STATUS_LENGTH,
    MAX_MEMORY_LENGTH,
    MAX_MEMORY_SUMMARY_BLOCK_LENGTH,
    MAX_OPINION_LENGTH,
    MAX_STORY_SUMMARY_BLOCK_LENGTH,
    MAX_TURN_EVENT_SUMMARY_LENGTH,
    MAX_WORLD_SITUATION_LENGTH,
)


@dataclass(frozen=True, slots=True)
class PromptPack:
    """Immutable bundle of localized prompt templates, labels, and length limits."""

    language: str

    # World / narrative formatting
    world_header_template: str
    world_description_label: str
    world_situation_label: str
    user_note_header: str

    # Character formatting
    character_header_template: str
    character_background_label: str
    character_status_label: str
    opinions_to_others_header: str
    opinions_from_others_header: str
    opinion_to_someone_template: str
    opinion_from_someone_template: str
    memories_header: str
    pre_cutoff_memory_summary_header_template: str
    pre_cutoff_memory_summary_end_template: str
    memory_entry_template: str

    # Story turn / dialogue formatting
    turn_header_template: str
    turn_summary_entry_template: str
    pre_cutoff_story_summary_header_template: str
    earlier_events_summary_header: str
    recent_turns_header: str
    narration_entry_template: str
    dialogue_entry_template: str
    no_previous_story: str

    # Story creation prompt
    story_intro: str
    story_characters_header: str
    story_history_header: str
    story_user_input_header: str
    story_output_instructions_template: str

    # Character update prompt (ordered: shared context first, character-specific data last)
    character_update_intro: str
    character_update_history_header: str
    character_update_current_turn_header: str
    character_update_rules_and_output_instructions_template: str
    character_update_target_header: str

    # Story summary prompt (context compaction)
    story_summary_intro_template: str
    story_summary_world_header: str
    story_summary_existing_summary_header_template: str
    story_summary_existing_summary_guidance_template: str
    story_summary_turns_header: str
    story_summary_no_turn_content: str
    story_summary_output_instructions_template: str

    # Character memory summary prompt (context compaction)
    memory_summary_intro_template: str
    memory_summary_character_header: str
    memory_summary_existing_summary_header_template: str
    memory_summary_existing_summary_guidance_template: str
    memory_summary_turn_pairs_header: str
    memory_summary_turn_pair_template: str
    memory_summary_no_event_summary: str
    memory_summary_output_instructions_template: str

    # Shared labels & retry feedback
    allowed_ids_label: str
    validation_retry_feedback_template: str

    # Per-language LLM output character limits (must not exceed global DB hard bounds)
    max_world_situation_length: int = MAX_WORLD_SITUATION_LENGTH
    max_character_status_length: int = MAX_CHARACTER_STATUS_LENGTH
    max_opinion_length: int = MAX_OPINION_LENGTH
    max_turn_event_summary_length: int = MAX_TURN_EVENT_SUMMARY_LENGTH
    max_memory_length: int = MAX_MEMORY_LENGTH
    max_story_summary_length: int = MAX_STORY_SUMMARY_BLOCK_LENGTH
    max_memory_summary_length: int = MAX_MEMORY_SUMMARY_BLOCK_LENGTH

    # Optional localized prose sample used to estimate max-length summary tokens.
    # When omitted, PromptBuilder falls back to `story_intro` / `character_update_intro`.
    summary_placeholder_sample: str | None = None

    # Visual marker labels (backdrop & character emotion/expression tags)
    world_backdrop_label: str = "Current Backdrop Marker"
    allowed_backdrops_label: str = "Allowed Backdrop Markers"
    character_emotion_label: str = "Current Emotion Marker"
    character_allowed_emotions_label: str = "Allowed Emotion Markers"
    no_allowed_markers_label: str = "(None - return null)"
