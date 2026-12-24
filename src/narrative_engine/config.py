"""Default paths, context-budget constants, and text length bounds for Narrative Engine."""

import os
from pathlib import Path

DEBUG_MODE = False
DEFAULT_CACHE_DIR = Path.home() / ".narrative_engine"
MODEL_DIR = DEFAULT_CACHE_DIR / "models"
MODEL_STATE_PATH = DEFAULT_CACHE_DIR / ".narrative_engine_model.json"
DEFAULT_BIN_DIR = DEFAULT_CACHE_DIR / "bin"


def get_default_cache_dir() -> Path:
    """Return the default cache root directory, honoring ``NARRATIVE_ENGINE_CACHE_DIR``.

    Returns:
        Expanded cache root :class:`~pathlib.Path`.
    """
    env_dir = os.environ.get("NARRATIVE_ENGINE_CACHE_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return DEFAULT_CACHE_DIR


def get_default_model_dir() -> Path:
    """Return the default GGUF model cache directory, honoring environment overrides.

    Checks ``NARRATIVE_ENGINE_MODEL_DIR`` first, then ``NARRATIVE_ENGINE_CACHE_DIR``,
    and falls back to ``MODEL_DIR``.

    Returns:
        Expanded GGUF model cache :class:`~pathlib.Path`.
    """
    env_dir = os.environ.get("NARRATIVE_ENGINE_MODEL_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    env_cache = os.environ.get("NARRATIVE_ENGINE_CACHE_DIR")
    if env_cache:
        return Path(env_cache).expanduser() / "models"
    return MODEL_DIR


def get_default_bin_dir() -> Path:
    """Return the default ``llama-server`` cache directory, honoring environment overrides.

    Checks ``NARRATIVE_ENGINE_BIN_DIR`` first, then ``NARRATIVE_ENGINE_CACHE_DIR``,
    and falls back to ``DEFAULT_BIN_DIR``.

    Returns:
        Expanded binary cache :class:`~pathlib.Path`.
    """
    env_dir = os.environ.get("NARRATIVE_ENGINE_BIN_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    env_cache = os.environ.get("NARRATIVE_ENGINE_CACHE_DIR")
    if env_cache:
        return Path(env_cache).expanduser() / "bin"
    return DEFAULT_BIN_DIR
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
MAX_WORLD_BACKGROUND_LENGTH = 1000
MAX_BACKGROUND_NAME_LENGTH = 100
MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH = 500
MAX_CHARACTER_BACKGROUND_LENGTH = 1000
MAX_CHARACTER_STATUS_LENGTH = 500
MAX_WORLD_SITUATION_LENGTH = 1000
# Short visual marker tag limits (e.g. scene backdrop / character expression asset tags, <=30 chars).
MAX_BACKDROP_LENGTH = 30
MAX_EMOTION_LENGTH = 30
RECENT_FULL_TURNS_COUNT = 2

# ==============================================================================
# Context Compaction & Budget Constants
# ==============================================================================

# Global DB hard caps for pre-cutoff summary text (KO PromptPack defaults: 700 / 500).
MAX_STORY_SUMMARY_BLOCK_LENGTH = 1200
MAX_MEMORY_SUMMARY_BLOCK_LENGTH = 900

# Trigger / target context ratios relative to N_CTX for hysteresis compaction.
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

# Dynamic background transition evaluation parameters.
BACKGROUND_TRANSITION_OUTPUT_TOKENS = 128
BACKGROUND_TRANSITION_THINKING_BUDGET_CAP = MAX_TOKENS
BACKGROUND_TRANSITION_TEMPERATURE = 0.0

# Safety margin for chat framing, JSON schema overhead, and retries:
# max(CONTEXT_SAFETY_MARGIN_MIN_TOKENS, int(n_ctx * CONTEXT_SAFETY_MARGIN_RATIO)).
CONTEXT_SAFETY_MARGIN_MIN_TOKENS = 512
CONTEXT_SAFETY_MARGIN_RATIO = 0.03

# Projected next-turn token deltas used in post-turn context estimation.
PROJECTED_STORY_USER_INPUT_TOKENS = 512
PROJECTED_CHARACTER_NEXT_TURN_TOKENS = 1536
