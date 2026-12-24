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

    # Dynamic background transition evaluation prompts (shared prefix first, target last)
    background_transition_intro: str = (
        "Evaluate whether any listed background transition condition has been strictly satisfied "
        "based on the world context, story progression, and latest turn below.\n"
        "Default rule: On most turns no background transition occurs, and returning action='stay' "
        "is the normal, expected outcome. Because a background transition represents a major state "
        "shift, always choose action='stay' unless a candidate's condition is unmistakably proven.\n"
        "Strict verification rules:\n"
        "- Treat intentions, plans, ongoing attempts, near-misses, foreshadowing, or mere mentions "
        "of related keywords, places, or characters as NOT satisfied (choose 'stay').\n"
        "- If a condition contains multiple requirements (e.g., A and B), EVERY requirement must "
        "already be completed and confirmed.\n"
        "- Base your decision strictly on concrete, confirmed events and updated state in the "
        "provided context—never speculate or anticipate future turns.\n"
        "Evaluation steps:\n"
        "1. Break each candidate's condition into its essential concrete requirements.\n"
        "2. Check each requirement against the confirmed events (especially the latest turn) and updated state.\n"
        "3. If no candidate has all requirements clearly fulfilled, choose action='stay'.\n"
        "4. If multiple candidates are clearly fulfilled, choose the single candidate most directly "
        "triggered by the decisive event of this turn."
    )
    background_transition_history_header: str = "===Story So Far==="
    background_transition_current_turn_header: str = "===Latest Turn==="
    background_transition_turn_event_summary_label: str = "Turn Event Summary"
    background_transition_new_world_situation_label: str = "Updated World Situation"
    narrative_transition_target_header: str = "===Evaluation Target: World Background==="
    character_transition_target_header: str = "===Evaluation Target: Character Background==="
    background_transition_current_name_label: str = "Current Background Name"
    character_transition_perspective_rule: str = (
        "Character perspective rule: For conditions involving what this character knows, believes, "
        "feels, or decides, rely strictly on this character's memories, updated status, and updated "
        "opinions—do not assume they know secrets or events they could not witness."
    )
    background_transition_candidates_header: str = "===Transition Candidates==="
    background_transition_candidate_template: str = (
        "- Target: {target_name_id}\n"
        "  Condition: {condition}"
    )
    background_transition_allowed_targets_label: str = "Allowed Transition Targets"
    background_transition_output_instructions: str = (
        "Write the output as a JSON object with a single `decision` field:\n"
        '- If no candidate condition is unmistakably satisfied (default): {"decision": {"action": "stay"}}\n'
        '- If a candidate condition is unmistakably satisfied: '
        '{"decision": {"action": "transition", "target_background_name": name, "target_background_id": ID}}\n'
        "When choosing 'transition', copy `target_background_name` and `target_background_id` verbatim "
        "from the Allowed Transition Targets list."
    )
