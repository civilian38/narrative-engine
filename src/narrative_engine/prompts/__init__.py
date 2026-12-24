"""Localized prompt packs, pure input DTOs, and prompt-assembly utilities."""

from narrative_engine.prompts.base import PromptPack
from narrative_engine.prompts.builder import PromptBuilder, TokenCounter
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
    DialogueKind,
    NarrativeBackgroundTransitionPromptInput,
    NarrativeContextInput,
    StoryPromptInput,
    StorySummaryInput,
    TurnInput,
    TurnMemoryPairInput,
)
from narrative_engine.prompts.locales import EN_PROMPT_PACK, KO_PROMPT_PACK
from narrative_engine.prompts.registry import (
    BUILTIN_PROMPT_PACKS,
    get_prompt_pack,
    list_supported_languages,
    normalize_language_code,
    resolve_prompt_pack,
)

__all__ = [
    "BUILTIN_PROMPT_PACKS",
    "BackgroundTransitionCandidateInput",
    "CharacterBackgroundTransitionPromptInput",
    "CharacterIdentityInput",
    "CharacterMemoryInput",
    "CharacterMemorySummaryInput",
    "CharacterOpinionInput",
    "CharacterPromptInput",
    "CharacterUpdatePromptInput",
    "DialogueInput",
    "DialogueKind",
    "EN_PROMPT_PACK",
    "KO_PROMPT_PACK",
    "NarrativeBackgroundTransitionPromptInput",
    "NarrativeContextInput",
    "PromptBuilder",
    "PromptPack",
    "StoryPromptInput",
    "StorySummaryInput",
    "TokenCounter",
    "TurnInput",
    "TurnMemoryPairInput",
    "get_prompt_pack",
    "list_supported_languages",
    "normalize_language_code",
    "resolve_prompt_pack",
]
