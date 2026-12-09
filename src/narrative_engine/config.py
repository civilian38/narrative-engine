from pathlib import Path

DEBUG_MODE = False
MODEL_DIR = Path(__file__).resolve().parents[1] / "LLMs"
MODEL_STATE_PATH = MODEL_DIR.parent / ".narrative_engine_model.json"
N_CTX = 32768
MAX_TOKENS = 4096

DEFAULT_LANGUAGE = "en"

# Global DB / CRUD hard upper bounds (aligned with English defaults).
# Per-language LLM output length limits are configured on each PromptPack
# (e.g. EN_PROMPT_PACK, KO_PROMPT_PACK) and must not exceed these hard bounds.
MAX_OPINION_LENGTH = 300
MAX_MEMORY_LENGTH = 500
MAX_TURN_EVENT_SUMMARY_LENGTH = 400
MAX_CHARACTER_STATUS_LENGTH = 500
MAX_WORLD_SITUATION_LENGTH = 1000
RECENT_FULL_TURNS_COUNT = 2

# ==============================================================================
# Planned Context Management & Block Summarization Constants (Not Yet Implemented)
# ==============================================================================

# Per-block character upper bounds for future LLM block summarization of turns
# and character memories older than the verbatim cutoff (DB hard caps;
# Korean defaults planned at 700 chars for story blocks and 500 chars for memory blocks).
MAX_STORY_SUMMARY_BLOCK_LENGTH = 1200
MAX_MEMORY_SUMMARY_BLOCK_LENGTH = 900

# Trigger / target context ratios relative to N_CTX for post-turn proactive compaction:
# When projected_tokens = (base_prompt + projected_next_delta + retry_margin + output_reserve)
# reaches SUMMARY_TRIGGER_CONTEXT_RATIO of N_CTX after a turn commits, older turns/memories
# are summarized in blocks until projected usage drops to SUMMARY_TARGET_CONTEXT_RATIO (hysteresis).
SUMMARY_TRIGGER_CONTEXT_RATIO = 0.85
SUMMARY_TARGET_CONTEXT_RATIO = 0.60

# Maximum share of usable_input_budget reserved for accumulated story summary blocks;
# exceeding this cap will trigger hierarchical merging of the oldest story summary blocks.
STORY_SUMMARY_MAX_BUDGET_RATIO = 0.25

# Standalone character-memory section budget ratios relative to usable_input_budget:
# Proactively summarizes older character memories when the memory section alone reaches
# MEMORY_SECTION_TRIGGER_RATIO, compressing it down to MEMORY_SECTION_TARGET_RATIO,
# while capping accumulated memory summary blocks at MEMORY_SUMMARY_MAX_BUDGET_RATIO.
MEMORY_SECTION_TRIGGER_RATIO = 0.30
MEMORY_SECTION_TARGET_RATIO = 0.20
MEMORY_SUMMARY_MAX_BUDGET_RATIO = 0.15

# Minimum verbatim history / memory floors preserved regardless of N_CTX compaction.
STORY_MIN_VERBATIM_TURNS = 2
CHARACTER_MIN_VERBATIM_MEMORIES = 3

# Recommended output token cap for character-update calls (shorter structured payload
# than full story turns) to preserve input budget on smaller N_CTX setups.
CHARACTER_UPDATE_MAX_TOKENS_CAP = 1536

# Safety margin for chat-template framing, JSON schema overhead, and up to 3 retry
# feedback blocks: safety_margin = max(CONTEXT_SAFETY_MARGIN_MIN_TOKENS, int(n_ctx * ratio)).
CONTEXT_SAFETY_MARGIN_MIN_TOKENS = 512
CONTEXT_SAFETY_MARGIN_RATIO = 0.03

# Projected token deltas added during post-turn proactive compaction checks to account
# for the next user_input (story creation) and next generated turn contents (character update).
PROJECTED_STORY_USER_INPUT_TOKENS = 512
PROJECTED_CHARACTER_NEXT_TURN_TOKENS = 1536
