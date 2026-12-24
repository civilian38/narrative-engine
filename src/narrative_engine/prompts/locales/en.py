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
    character_header_template="==Character {name_id}==",
    character_background_label="Background",
    character_status_label="Current Status",
    opinions_to_others_header="===Opinions Toward Other Characters===",
    opinions_from_others_header="===Other Characters' Opinions Toward This Character===",
    opinion_to_someone_template="Opinion of {name_id}: {opinion}",
    opinion_from_someone_template="Opinion from {name_id}: {opinion}",
    memories_header="===Memories That Shaped Current State===",
    pre_cutoff_memory_summary_header_template="==Earlier Memories Summary (Before Turn {cutoff_index})==",
    pre_cutoff_memory_summary_end_template="==After Turn {cutoff_index}==",
    memory_entry_template="Turn {turn_index}: {memory}",
    # Story turn / dialogue formatting
    turn_header_template="=Turn {turn_index}=",
    turn_summary_entry_template="Turn {turn_index}: {event_summary}",
    pre_cutoff_story_summary_header_template="==Earlier Story Summary (Before Turn {cutoff_index})==",
    earlier_events_summary_header="==Earlier Events Summary==",
    recent_turns_header="==Recent Story==",
    narration_entry_template="[{content}]",
    dialogue_entry_template="[{name_id}] {content}",
    no_previous_story="(No previous story)",
    # Story creation prompt
    story_intro=(
        "Continue the story based on the world setting, current world situation, "
        "each character's current state, and previous events below.\n"
        "The world's Current Situation summarizes the active circumstances after the previous turn.\n"
        "Each character's Current Status and Opinions Toward Other Characters already represent "
        "the present inner state and behavioral direction shaped by their accumulated experiences. "
        "Follow each character's current status closely to drive their mood, speech tone, and "
        "actions in this turn.\n"
        "Each character knows only what they directly witnessed or were told; portray them as "
        "unaware of conversations or secrets from scenes they did not attend.\n"
        "If a User Note is provided, follow its instructions and guidelines."
    ),
    story_characters_header="===Characters' Current States===",
    story_history_header="===Previous Story===",
    story_user_input_header="===User Input===",
    story_output_instructions_template=(
        "Write the output as a JSON object with these fields in order:\n"
        "- `backdrop`: a short visual scene-backdrop marker tag (e.g., a background image identifier "
        "used to render the scene—NOT prose or a descriptive sentence). Select one marker verbatim "
        "from the Allowed Backdrop Markers list without inventing, translating, or modifying it. "
        "If no Allowed Backdrop Markers are configured, return `null`.\n"
        "- `contents`: an ordered array of story items.\n"
        '  - Dialogue format: {{"kind": "Dialogue", "speaker_name": name, "speaker_id": ID, "emotion": marker_or_null, "content": text}}\n'
        '  - Narration format: {{"kind": "Narration", "content": text}}\n'
        "  - Use the exact speaker name and ID from the allowed ID list for Dialogue. "
        "Write non-dialogue prose and speech from anyone not in the allowed ID list as Narration.\n"
        "  - `emotion` is a short visual expression/emotion marker tag for the speaking character "
        "(e.g., a portrait/sprite tag—NOT a descriptive sentence). Select one marker verbatim from "
        "that speaker's Allowed Emotion Markers list without inventing, translating, or modifying it. "
        "If that speaker has no Allowed Emotion Markers configured, return `null`.\n"
        "- `event_summary`: a non-empty string (at most {max_turn_event_summary_length} characters) "
        "concisely recording only the objective events of this turn in a dry, factual tone. "
        "Omit literary prose, emotional commentary, and speculation about inner thoughts; state only "
        "who did what, where, and what concrete facts were revealed.\n"
        "- `new_world_situation`: a string (at most {max_world_situation_length} characters) summarizing "
        "the updated state of the world after this turn to be referenced when generating the next story turn.\n"
        "- `involved_character_ids`: an array of unique allowed IDs for characters involved in this turn.\n"
        "Write all story content, `event_summary`, and `new_world_situation` in English "
        "(keep `backdrop` and `emotion` markers verbatim from their allowed lists)."
    ),
    # Character update prompt (shared context first, target character last for batch prefix sharing)
    character_update_intro=(
        "Based on the world setting and story progression below, process the latest turn strictly "
        "from the designated character's own perspective.\n"
        "This character's Memories That Shaped Current State are not mere background notes—they are "
        "the accumulated subjective experiences that formed who they are right now. Interpret the "
        "latest turn through those existing memories and their personality to form a new memory, "
        "then derive any changed opinions and their updated status as a consequence.\n"
        "If a User Note is provided, follow its instructions and guidelines when updating the character."
    ),
    character_update_history_header="===Story So Far===",
    character_update_current_turn_header="===Update the character's state based on this turn===",
    character_update_rules_and_output_instructions_template=(
        "Perspective rule: Use only information this character could directly observe or know. "
        "Even if earlier event summaries or scenes mention events this character did not witness, "
        "treat them as unknown to this character. Other characters' private statuses and opinions "
        "about this character are intentionally omitted—do not guess or add hidden information.\n"
        "Write the output as a JSON object with these fields in order:\n"
        "- `new_memory`: a non-empty string (at most {max_memory_length} characters) recording how "
        "this character subjectively experienced and interpreted this turn. Do not merely repeat dry "
        "objective facts; focus on their emotional reaction, personal interpretation, suspicions, "
        "realizations, and internal shift in light of their prior memories.\n"
        "- `opinion_alter`: an object containing `alter_data`, an array of only the opinions that "
        "changed as a result of this turn and new memory. "
        'Each item must have the format {{"target_character_name": name, "target_character_id": ID, '
        '"new_opinion": opinion}} where `new_opinion` is a non-empty string of at most '
        "{max_opinion_length} characters. Use an empty array if no opinions changed.\n"
        "- `new_status`: a string (at most {max_character_status_length} characters) describing this "
        "character's state after this turn as the direct consequence of their accumulated memories, "
        "`new_memory`, and updated opinions. Story generation relies solely on this status and "
        "opinions to portray the character, so clearly and strongly direct their current mood, "
        "speech tone, active focus or key clues on their mind, and upcoming behavioral pattern or intentions.\n"
        "Write `new_memory`, `new_opinion`, and `new_status` in English."
    ),
    character_update_target_header="===Target Character to Update===",
    # Story summary prompt (context compaction)
    story_summary_intro_template=(
        "Consolidate the story progression within this world up through "
        "Turn {target_turn_index} into a single compressed story summary.\n"
        "This summary manages prompt context size while preserving narrative continuity "
        "and the evolving state of the world for future turns."
    ),
    story_summary_world_header="===Target World===",
    story_summary_existing_summary_header_template=(
        "===Existing Earlier Story Summary (Before Turn {cutoff_index} / Through Turn {last_summarized_turn_index})==="
    ),
    story_summary_existing_summary_guidance_template=(
        "The summary below covers the earlier story through Turn {last_summarized_turn_index} "
        "(before Turn {cutoff_index}). Carry forward the world shifts, key narrative threads, "
        "and unresolved clues or foreshadowing captured here, and integrate them chronologically "
        "with the turn-by-turn story records below. If any turn records overlap with this earlier "
        "range, prioritize the detailed turn records without duplicating events."
    ),
    story_summary_turns_header="===Turn-by-Turn Story Records===",
    story_summary_no_turn_content="(No story content)",
    story_summary_output_instructions_template=(
        "Summarization guidelines:\n"
        "- Do not merely list dry facts or isolated events. Focus on the causal narrative arc: "
        "how specific events, decisions, and turning points reshaped the world's circumstances "
        "(power dynamics, locations and environment, factions, character relationships, conflicts, "
        "and revealed truths) as the story progressed.\n"
        "- Preserve potential foreshadowing, plot hooks, clues, secrets, unresolved conflicts, "
        "promises, key objects, and lasting consequences that may matter in future turns.\n"
        "- Ground the summary strictly in the provided world setting and story records; do not "
        "invent unseen events or unconfirmed facts.\n"
        "- Write the consolidated story summary through Turn {target_turn_index} in English "
        "as a non-empty string of at most {max_story_summary_length} characters."
    ),
    # Character memory summary prompt (context compaction)
    memory_summary_intro_template=(
        "Consolidate the designated character's past events and subjective memories up through "
        "Turn {target_turn_index} into a single compressed memory summary.\n"
        "This summary manages prompt context size while preserving the character's continuity "
        "and psychological arc for future turns."
    ),
    memory_summary_character_header="===Target Character===",
    memory_summary_existing_summary_header_template=(
        "===Existing Earlier Memory Summary (Before Turn {cutoff_index} / Through Turn {last_summarized_turn_index})==="
    ),
    memory_summary_existing_summary_guidance_template=(
        "The summary below covers this character's earlier memories through Turn {last_summarized_turn_index} "
        "(before Turn {cutoff_index}). Carry forward the inner changes and unresolved clues or foreshadowing "
        "captured here, and integrate them chronologically with the turn-by-turn records below. "
        "If any turn records overlap with this earlier range, prioritize the detailed turn records "
        "without duplicating events."
    ),
    memory_summary_turn_pairs_header="===Turn-by-Turn Event Summaries and Character Memories===",
    memory_summary_turn_pair_template=(
        "=Turn {turn_index}=\n"
        "Event Summary: {event_summary}\n"
        "Character Memory: {memory}"
    ),
    memory_summary_no_event_summary="(No event summary)",
    memory_summary_output_instructions_template=(
        "Summarization guidelines:\n"
        "- Do not merely list events chronologically. Focus on how specific past events caused "
        "this character's inner state (emotions, beliefs, trust or suspicion toward others, "
        "motivations, and attitudes) to evolve over time.\n"
        "- Preserve potential foreshadowing, plot hooks, clues, secrets, unresolved questions, "
        "promises, key objects, and suspicious details that may matter in future turns.\n"
        "- Reflect only what this character directly observed, experienced, or knew; do not "
        "inject outside facts or other characters' private thoughts.\n"
        "- Write the consolidated memory summary through Turn {target_turn_index} in English "
        "as a non-empty string of at most {max_memory_summary_length} characters."
    ),
    # Shared labels & retry feedback
    allowed_ids_label="Allowed IDs",
    validation_retry_feedback_template=(
        "=====\n"
        "The previous JSON response failed schema validation.\n"
        "Validation errors: {error_summary}\n"
        "Correct the errors and regenerate the complete response.\n"
        "Return a JSON object only."
    ),
    # Per-language LLM output character limits
    max_world_situation_length=1000,
    max_character_status_length=500,
    max_opinion_length=300,
    max_turn_event_summary_length=400,
    max_memory_length=500,
    max_story_summary_length=1200,
    max_memory_summary_length=900,
    summary_placeholder_sample=(
        "Summary note: event details, character actions, clues, dialogue, location, outcome."
    ),
    world_backdrop_label="Current Backdrop Marker",
    allowed_backdrops_label="Allowed Backdrop Markers",
    character_emotion_label="Current Emotion Marker",
    character_allowed_emotions_label="Allowed Emotion Markers",
    no_allowed_markers_label="(None - return null)",
    # Dynamic background transition evaluation prompts (shared prefix first, target last)
    background_transition_intro=(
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
    ),
    background_transition_history_header="===Story So Far===",
    background_transition_current_turn_header="===Latest Turn===",
    background_transition_turn_event_summary_label="Turn Event Summary",
    background_transition_new_world_situation_label="Updated World Situation",
    narrative_transition_target_header="===Evaluation Target: World Background===",
    character_transition_target_header="===Evaluation Target: Character Background===",
    background_transition_current_name_label="Current Background Name",
    character_transition_perspective_rule=(
        "Character perspective rule: For conditions involving what this character knows, believes, "
        "feels, or decides, rely strictly on this character's memories, updated status, and updated "
        "opinions—do not assume they know secrets or events they could not witness."
    ),
    background_transition_candidates_header="===Transition Candidates===",
    background_transition_candidate_template=(
        "- Target: {target_name_id}\n"
        "  Condition: {condition}"
    ),
    background_transition_allowed_targets_label="Allowed Transition Targets",
    background_transition_output_instructions=(
        "Write the output as a JSON object with a single `decision` field:\n"
        '- If no candidate condition is unmistakably satisfied (default): {"decision": {"action": "stay"}}\n'
        '- If a candidate condition is unmistakably satisfied: '
        '{"decision": {"action": "transition", "target_background_name": name, "target_background_id": ID}}\n'
        "When choosing 'transition', copy `target_background_name` and `target_background_id` verbatim "
        "from the Allowed Transition Targets list."
    ),
)
