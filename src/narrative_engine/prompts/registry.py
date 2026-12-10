"""Registry and resolution utilities for built-in and custom prompt packs."""

from narrative_engine.config import (
    DEFAULT_LANGUAGE,
    MAX_CHARACTER_STATUS_LENGTH,
    MAX_MEMORY_LENGTH,
    MAX_MEMORY_SUMMARY_BLOCK_LENGTH,
    MAX_OPINION_LENGTH,
    MAX_STORY_SUMMARY_BLOCK_LENGTH,
    MAX_TURN_EVENT_SUMMARY_LENGTH,
    MAX_WORLD_SITUATION_LENGTH,
)
from narrative_engine.exceptions import ConfigurationError
from narrative_engine.prompts.base import PromptPack
from narrative_engine.prompts.locales.en import EN_PROMPT_PACK
from narrative_engine.prompts.locales.ko import KO_PROMPT_PACK

BUILTIN_PROMPT_PACKS: dict[str, PromptPack] = {
    "en": EN_PROMPT_PACK,
    "ko": KO_PROMPT_PACK,
}

_PROMPT_PACK_LENGTH_HARD_BOUNDS: tuple[tuple[str, int], ...] = (
    ("max_world_situation_length", MAX_WORLD_SITUATION_LENGTH),
    ("max_character_status_length", MAX_CHARACTER_STATUS_LENGTH),
    ("max_opinion_length", MAX_OPINION_LENGTH),
    ("max_turn_event_summary_length", MAX_TURN_EVENT_SUMMARY_LENGTH),
    ("max_memory_length", MAX_MEMORY_LENGTH),
    ("max_story_summary_length", MAX_STORY_SUMMARY_BLOCK_LENGTH),
    ("max_memory_summary_length", MAX_MEMORY_SUMMARY_BLOCK_LENGTH),
)


def validate_prompt_pack(prompt_pack: PromptPack) -> PromptPack:
    """Validate that a :class:`PromptPack` respects global DB length hard bounds."""
    for field_name, hard_max in _PROMPT_PACK_LENGTH_HARD_BOUNDS:
        value = getattr(prompt_pack, field_name)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigurationError(
                f"PromptPack.{field_name} must be an integer; received {type(value).__name__}."
            )
        if value < 1 or value > hard_max:
            raise ConfigurationError(
                f"PromptPack.{field_name} must be between 1 and {hard_max}; received {value}."
            )
    return prompt_pack


def list_supported_languages() -> tuple[str, ...]:
    """Return the sorted tuple of built-in supported language codes."""
    return tuple(sorted(BUILTIN_PROMPT_PACKS.keys()))


def normalize_language_code(language: str) -> str:
    """Normalize a user-provided language tag to lowercase hyphen-separated form."""
    if not isinstance(language, str) or not language.strip():
        raise ConfigurationError("Language code must be a non-empty string.")
    return language.strip().lower().replace("_", "-")


def get_prompt_pack(language: str) -> PromptPack:
    """Look up a built-in :class:`PromptPack` by language code.

    Supports exact codes (e.g. ``"en"``, ``"ko"``) as well as regional tags
    sharing a supported primary language subtag (e.g. ``"en-US"``, ``"ko-KR"``).

    Raises:
        ConfigurationError: If ``language`` is empty or not supported.
    """
    normalized = normalize_language_code(language)
    if normalized in BUILTIN_PROMPT_PACKS:
        return BUILTIN_PROMPT_PACKS[normalized]

    primary = normalized.split("-", maxsplit=1)[0]
    if primary in BUILTIN_PROMPT_PACKS:
        return BUILTIN_PROMPT_PACKS[primary]

    supported = ", ".join(list_supported_languages())
    raise ConfigurationError(
        f"Unsupported language {language!r}. Supported built-in languages: {supported}. "
        "Pass a custom PromptPack via `prompt_pack` to use another language."
    )


def resolve_prompt_pack(
    *,
    language: str | None = None,
    prompt_pack: PromptPack | None = None,
) -> PromptPack:
    """Resolve the active :class:`PromptPack` from ``prompt_pack`` or ``language``.

    When ``prompt_pack`` is provided, it takes precedence over ``language``.
    When both are omitted, :data:`narrative_engine.config.DEFAULT_LANGUAGE` is used.

    Raises:
        ConfigurationError: If ``prompt_pack`` is not a :class:`PromptPack`
            instance, violates global DB length hard bounds, or if ``language``
            is unsupported.
    """
    if prompt_pack is not None:
        if not isinstance(prompt_pack, PromptPack):
            raise ConfigurationError(
                f"prompt_pack must be a PromptPack instance; received {type(prompt_pack).__name__}."
            )
        return validate_prompt_pack(prompt_pack)

    target_language = DEFAULT_LANGUAGE if language is None else language
    return validate_prompt_pack(get_prompt_pack(target_language))
