"""Pydantic CRUD and LLM I/O schemas for Narrative Engine."""

from narrative_engine.domain.schemas.llm_io import (
    BackdropOutput,
    CharacterMemorySummaryResponse,
    CharacterUpdateResponse,
    DialogueOutput,
    LMSStatus,
    NarrationOutput,
    OpinionAlter,
    OpinionAlterList,
    StoryContentItem,
    StoryCreationResponse,
    StorySummaryResponse,
    StreamQueueItem,
    StreamQueueItemType,
)
from narrative_engine.domain.schemas.session_character import (
    SessionCharacterList,
    SessionCharacterRetrieve,
)
from narrative_engine.domain.schemas.session_character_background import (
    SessionCharacterBackgroundList,
    SessionCharacterBackgroundRetrieve,
    SessionCharacterBackgroundTransitionList,
    SessionCharacterBackgroundTransitionRetrieve,
)
from narrative_engine.domain.schemas.session_character_memory import (
    SessionCharacterMemoryList,
    SessionCharacterMemoryRetrieve,
)
from narrative_engine.domain.schemas.session_character_opinion import (
    SessionCharacterOpinionList,
    SessionCharacterOpinionRetrieve,
)
from narrative_engine.domain.schemas.session_dialogue import (
    SessionDialogueList,
    SessionDialogueRetrieve,
)
from narrative_engine.domain.schemas.session_narrative import (
    SessionNarrativeList,
    SessionNarrativeRetrieve,
)
from narrative_engine.domain.schemas.session_narrative_background import (
    SessionNarrativeBackgroundList,
    SessionNarrativeBackgroundRetrieve,
    SessionNarrativeBackgroundTransitionList,
    SessionNarrativeBackgroundTransitionRetrieve,
)
from narrative_engine.domain.schemas.session_turn import (
    SessionTurnList,
    SessionTurnRetrieve,
)
from narrative_engine.domain.schemas.template_character import (
    TemplateCharacterList,
    TemplateCharacterRetrieve,
)
from narrative_engine.domain.schemas.template_character_background import (
    TemplateCharacterBackgroundGraphBuilder,
    TemplateCharacterBackgroundGraphResult,
    TemplateCharacterBackgroundGraphSpec,
    TemplateCharacterBackgroundList,
    TemplateCharacterBackgroundNodeSpec,
    TemplateCharacterBackgroundRetrieve,
    TemplateCharacterBackgroundTransitionList,
    TemplateCharacterBackgroundTransitionRetrieve,
    TemplateCharacterBackgroundTransitionSpec,
)
from narrative_engine.domain.schemas.template_narrative import (
    TemplateNarrativeList,
    TemplateNarrativeRetrieve,
)
from narrative_engine.domain.schemas.template_narrative_background import (
    TemplateNarrativeBackgroundGraphBuilder,
    TemplateNarrativeBackgroundGraphResult,
    TemplateNarrativeBackgroundGraphSpec,
    TemplateNarrativeBackgroundList,
    TemplateNarrativeBackgroundNodeSpec,
    TemplateNarrativeBackgroundRetrieve,
    TemplateNarrativeBackgroundTransitionList,
    TemplateNarrativeBackgroundTransitionRetrieve,
    TemplateNarrativeBackgroundTransitionSpec,
)

__all__ = [
    "BackdropOutput",
    "CharacterMemorySummaryResponse",
    "CharacterUpdateResponse",
    "DialogueOutput",
    "LMSStatus",
    "NarrationOutput",
    "OpinionAlter",
    "OpinionAlterList",
    "SessionCharacterBackgroundList",
    "SessionCharacterBackgroundRetrieve",
    "SessionCharacterBackgroundTransitionList",
    "SessionCharacterBackgroundTransitionRetrieve",
    "SessionCharacterList",
    "SessionCharacterMemoryList",
    "SessionCharacterMemoryRetrieve",
    "SessionCharacterOpinionList",
    "SessionCharacterOpinionRetrieve",
    "SessionCharacterRetrieve",
    "SessionDialogueList",
    "SessionDialogueRetrieve",
    "SessionNarrativeBackgroundList",
    "SessionNarrativeBackgroundRetrieve",
    "SessionNarrativeBackgroundTransitionList",
    "SessionNarrativeBackgroundTransitionRetrieve",
    "SessionNarrativeList",
    "SessionNarrativeRetrieve",
    "SessionTurnList",
    "SessionTurnRetrieve",
    "StoryContentItem",
    "StoryCreationResponse",
    "StorySummaryResponse",
    "StreamQueueItem",
    "StreamQueueItemType",
    "TemplateCharacterBackgroundGraphBuilder",
    "TemplateCharacterBackgroundGraphResult",
    "TemplateCharacterBackgroundGraphSpec",
    "TemplateCharacterBackgroundList",
    "TemplateCharacterBackgroundNodeSpec",
    "TemplateCharacterBackgroundRetrieve",
    "TemplateCharacterBackgroundTransitionList",
    "TemplateCharacterBackgroundTransitionRetrieve",
    "TemplateCharacterBackgroundTransitionSpec",
    "TemplateCharacterList",
    "TemplateCharacterRetrieve",
    "TemplateNarrativeBackgroundGraphBuilder",
    "TemplateNarrativeBackgroundGraphResult",
    "TemplateNarrativeBackgroundGraphSpec",
    "TemplateNarrativeBackgroundList",
    "TemplateNarrativeBackgroundNodeSpec",
    "TemplateNarrativeBackgroundRetrieve",
    "TemplateNarrativeBackgroundTransitionList",
    "TemplateNarrativeBackgroundTransitionRetrieve",
    "TemplateNarrativeBackgroundTransitionSpec",
    "TemplateNarrativeList",
    "TemplateNarrativeRetrieve",
]
