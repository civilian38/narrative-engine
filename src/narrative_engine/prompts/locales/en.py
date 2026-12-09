"""English built-in prompt pack."""

from narrative_engine.prompts.base import PromptPack

EN_PROMPT_PACK = PromptPack(
    language="en",
    # World / narrative formatting
    world_header_template="===World [{title}]===",
    world_description_label="World Setting",
    world_situation_label="Current Situation",
    user_note_header="===User Note===",
    # Character formatting
    character_header_template="===Character {name_id}===",
    character_background_label="Background",
    character_status_label="Current Status",
    opinions_to_others_header="===Opinions Toward Other Characters===",
    opinions_from_others_header="===Other Characters' Opinions Toward This Character===",
    opinion_to_someone_template="Opinion of {name_id}: {opinion}",
    opinion_from_someone_template="Opinion from {name_id}: {opinion}",
    memories_header="===Memories So Far===",
    memory_entry_template="Turn {turn_index}: {memory}",
    # Story turn / dialogue formatting
    turn_header_template="==Turn {turn_index}==",
    narration_entry_template="[{content}]",
    dialogue_entry_template="[{name_id}] {content}",
    no_previous_story="(No previous story)",
    # Story creation prompt
    story_intro=(
        "Continue the story based on the world setting, current world situation, "
        "character profiles, character memories, and previous events below.\n"
        "Treat each element's current state as key guidance for this turn: "
        "the world's Current Situation summarizes the active circumstances after the previous turn, "
        "each character's Current Status strongly directs how that character behaves in this turn "
        "(including their current mood, speech tone, and upcoming behavioral pattern or intentions), "
        "and each character's Memories So Far capture how they subjectively remember past turns.\n"
        "If a User Note is provided, follow its instructions and guidelines."
    ),
    story_characters_header="===Characters' Current States===",
    story_history_header="===Previous Story===",
    story_user_input_header="===User Input===",
    story_output_instructions_template=(
        "Write the output as a JSON object with:\n"
        "- `contents`: an ordered array of story items.\n"
        '  - Dialogue format: {{"kind": "Dialogue", "speaker_name": name, "speaker_id": ID, "content": text}}\n'
        '  - Narration format: {{"kind": "Narration", "content": text}}\n'
        "  - Use the exact speaker name and ID from the allowed ID list for Dialogue. "
        "Write non-dialogue prose and speech from anyone not in the allowed ID list as Narration.\n"
        "- `new_world_situation`: a string (at most {max_world_situation_length} characters) summarizing "
        "the updated state of the world after this turn to be referenced when generating the next story turn.\n"
        "- `involved_character_ids`: an array of unique allowed IDs for characters involved in this turn.\n"
        "Write all story content and `new_world_situation` in English."
    ),
    # Character update prompt (shared context first, target character last for batch prefix sharing)
    character_update_intro=(
        "Based on the world setting and story progression below, update the designated character's "
        "state from their own perspective and record how they remember the latest turn.\n"
        "If a User Note is provided, follow its instructions and guidelines when updating the character."
    ),
    character_update_history_header="===Story So Far===",
    character_update_current_turn_header="===Update the character's state based on this turn===",
    character_update_rules_and_output_instructions_template=(
        "Perspective rule: Use only information this character could directly observe or know. "
        "Other characters' private statuses and opinions about this character are intentionally omitted—"
        "do not guess or add hidden information.\n"
        "Write the output as a JSON object with:\n"
        "- `new_status`: a string (at most {max_character_status_length} characters) describing this "
        "character's state after this turn to be referenced when generating the next story turn. "
        "This field strongly directs how the character will act next, so clearly specify their current "
        "mood, speech tone, and upcoming behavioral pattern or intentions.\n"
        "- `new_memory`: a non-empty string (at most {max_memory_length} characters) recording how this "
        "character subjectively remembers the events of this turn.\n"
        "- `opinion_alter`: an object containing `alter_data`, an array of only the opinions that changed. "
        'Each item must have the format {{"target_character_name": name, "target_character_id": ID, '
        '"new_opinion": opinion}} where `new_opinion` is a non-empty string of at most '
        "{max_opinion_length} characters. Use an empty array if no opinions changed.\n"
        "Write `new_status`, `new_memory`, and `new_opinion` in English."
    ),
    character_update_target_header="===Target Character to Update===",
    # Shared labels & retry feedback
    allowed_ids_label="Allowed IDs",
    validation_retry_feedback_template=(
        "=====\n"
        "The previous JSON response failed schema validation.\n"
        "Validation errors: {error_summary}\n"
        "Correct the errors and regenerate the complete response.\n"
        "Return a JSON object only."
    ),
)
