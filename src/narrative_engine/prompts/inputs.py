"""Pure, immutable input DTOs for PromptBuilder, decoupled from SQLAlchemy ORM models."""

from dataclasses import dataclass
from typing import Literal

DialogueKind = Literal["Dialogue", "Narration"]


@dataclass(frozen=True, slots=True)
class CharacterIdentityInput:
    """Minimal character identity used for allowed-ID lists."""

    id: int
    name: str


@dataclass(frozen=True, slots=True)
class CharacterOpinionInput:
    """Directed opinion referencing another character by ID and name."""

    character_id: int
    character_name: str
    opinion: str


@dataclass(frozen=True, slots=True)
class CharacterMemoryInput:
    """A single character memory entry anchored to a turn index."""

    turn_index: int
    memory: str


@dataclass(frozen=True, slots=True)
class DialogueInput:
    """One narration or spoken dialogue entry within a story turn."""

    kind: DialogueKind
    content: str
    speaker_id: int | None = None
    speaker_name: str | None = None
    emotion: str | None = None


@dataclass(frozen=True, slots=True)
class TurnInput:
    """One persisted story turn with its objective summary and dialogues."""

    turn_index: int
    event_summary: str = ""
    dialogues: tuple[DialogueInput, ...] = ()
    user_input: str = ""
    backdrop: str | None = None


@dataclass(frozen=True, slots=True)
class NarrativeContextInput:
    """World setting, current situation, user note, and story history snapshot."""

    title: str
    world_description: str
    situation: str
    user_note: str | None = None
    background_id: int | None = None
    background_name: str | None = None
    available_backdrops: tuple[str, ...] = ()
    current_backdrop: str | None = None
    story_cutoff_index: int = 0
    pre_cutoff_story_summary: str | None = None
    turns: tuple[TurnInput, ...] = ()


@dataclass(frozen=True, slots=True)
class CharacterPromptInput:
    """Character snapshot for profile rendering, story prompts, and updates."""

    id: int
    name: str
    background_description: str
    status: str
    background_id: int | None = None
    background_name: str | None = None
    available_emotions: tuple[str, ...] = ()
    current_emotion: str | None = None
    memory_cutoff_index: int = 0
    pre_cutoff_memory_summary: str | None = None
    memories: tuple[CharacterMemoryInput, ...] = ()
    opinions_to_others: tuple[CharacterOpinionInput, ...] = ()
    opinions_from_others: tuple[CharacterOpinionInput, ...] = ()


@dataclass(frozen=True, slots=True)
class StoryPromptInput:
    """Complete input snapshot for building and budgeting a story prompt."""

    narrative: NarrativeContextInput
    characters: tuple[CharacterPromptInput, ...]


@dataclass(frozen=True, slots=True)
class CharacterUpdatePromptInput:
    """Complete input snapshot for building and budgeting a character-update prompt."""

    narrative: NarrativeContextInput
    character: CharacterPromptInput
    other_characters: tuple[CharacterIdentityInput, ...]


@dataclass(frozen=True, slots=True)
class TurnMemoryPairInput:
    """One turn's objective event summary paired with a character's memory."""

    turn_index: int
    event_summary: str
    memory: str
    dialogues: tuple[DialogueInput, ...] = ()


@dataclass(frozen=True, slots=True)
class CharacterMemorySummaryInput:
    """Complete input snapshot for building a character memory compaction prompt."""

    character_id: int
    character_name: str
    background_description: str
    memory_cutoff_index: int = 0
    pre_cutoff_memory_summary: str | None = None
    turn_pairs: tuple[TurnMemoryPairInput, ...] = ()


@dataclass(frozen=True, slots=True)
class StorySummaryInput:
    """Complete input snapshot for building a story compaction summary prompt."""

    narrative_id: int
    title: str
    world_description: str
    story_cutoff_index: int = 0
    pre_cutoff_story_summary: str | None = None
    turns: tuple[TurnInput, ...] = ()


@dataclass(frozen=True, slots=True)
class BackgroundTransitionCandidateInput:
    """One outgoing background transition candidate (excluding target background prose)."""

    target_background_id: int
    target_background_name: str
    condition: str


@dataclass(frozen=True, slots=True)
class NarrativeBackgroundTransitionPromptInput:
    """Complete snapshot for evaluating outgoing narrative background transitions."""

    narrative: NarrativeContextInput
    current_background_name: str
    candidates: tuple[BackgroundTransitionCandidateInput, ...]


@dataclass(frozen=True, slots=True)
class CharacterBackgroundTransitionPromptInput:
    """Complete snapshot for evaluating outgoing character background transitions."""

    narrative: NarrativeContextInput
    character: CharacterPromptInput
    other_characters: tuple[CharacterIdentityInput, ...]
    current_background_name: str
    candidates: tuple[BackgroundTransitionCandidateInput, ...]
