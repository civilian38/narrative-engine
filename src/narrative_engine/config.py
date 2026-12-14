from pathlib import Path

DEBUG_MODE = False
MODEL_DIR = Path(__file__).resolve().parents[1] / "LLMs"
MODEL_STATE_PATH = MODEL_DIR.parent / ".narrative_engine_model.json"
N_CTX = 32768
MAX_TOKENS = 4096
MAX_CONCURRENCY = 4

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
# Context Compaction & Budget Constants
# ==============================================================================

# Global DB hard caps for pre-cutoff summary text (KO PromptPack defaults: 700 / 500).
MAX_STORY_SUMMARY_BLOCK_LENGTH = 1200
MAX_MEMORY_SUMMARY_BLOCK_LENGTH = 900

# Trigger / target context ratios relative to N_CTX for hysteresis compaction
# (SUMMARY_TARGET_CONTEXT_RATIO is used by PromptBuilder cutoff search;
# automatic post-turn triggering at SUMMARY_TRIGGER_CONTEXT_RATIO is planned).
SUMMARY_TRIGGER_CONTEXT_RATIO = 0.85
SUMMARY_TARGET_CONTEXT_RATIO = 0.60

# Planned budget ratios for hierarchical summary merging and standalone memory-section compaction.
STORY_SUMMARY_MAX_BUDGET_RATIO = 0.25
MEMORY_SECTION_TRIGGER_RATIO = 0.30
MEMORY_SECTION_TARGET_RATIO = 0.20
MEMORY_SUMMARY_MAX_BUDGET_RATIO = 0.15

# Minimum verbatim history / memory floors preserved during cutoff search.
STORY_MIN_VERBATIM_TURNS = 2
CHARACTER_MIN_VERBATIM_MEMORIES = 3

# Default output token cap for character-update context budgeting.
CHARACTER_UPDATE_MAX_TOKENS_CAP = 1536

# Safety margin for chat framing, JSON schema overhead, and retries:
# max(CONTEXT_SAFETY_MARGIN_MIN_TOKENS, int(n_ctx * CONTEXT_SAFETY_MARGIN_RATIO)).
CONTEXT_SAFETY_MARGIN_MIN_TOKENS = 512
CONTEXT_SAFETY_MARGIN_RATIO = 0.03

# Projected next-turn token deltas used in post-turn context estimation.
PROJECTED_STORY_USER_INPUT_TOKENS = 512
PROJECTED_CHARACTER_NEXT_TURN_TOKENS = 1536
