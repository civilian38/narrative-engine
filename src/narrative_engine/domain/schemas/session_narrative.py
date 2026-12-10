from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from narrative_engine.config import (
    MAX_STORY_SUMMARY_BLOCK_LENGTH,
    MAX_WORLD_SITUATION_LENGTH,
)
from .session_character import SessionCharacterList


class SessionNarrativeBase(BaseModel):
    title: str = Field(min_length=1, max_length=100)
    world_description: str
    situation: str = Field(max_length=MAX_WORLD_SITUATION_LENGTH)
    user_note: str | None = None


class SessionNarrativeCreate(SessionNarrativeBase):
    template_narrative_id: int | None


class SessionNarrativeUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
    )
    world_description: str | None = None
    situation: str | None = Field(
        default=None,
        max_length=MAX_WORLD_SITUATION_LENGTH,
    )
    user_note: str | None = None

    @field_validator(
        "title",
        "world_description",
        "situation",
    )
    @classmethod
    def reject_none(cls, value):
        if value is None:
            raise ValueError("Fields in a session narrative update cannot be null.")
        return value


class SessionNarrativeStoryCompactionUpdate(BaseModel):
    """Payload for atomically updating story compaction state.

    Warning:
        Both ``story_cutoff_index`` and ``pre_cutoff_story_summary`` directly
        shape the compressed history sent to the LLM, so neither is editable
        through :class:`SessionNarrativeUpdate`. In particular, arbitrarily
        modifying ``story_cutoff_index`` outside the compaction workflow can
        desynchronize the summary from remaining verbatim turns and degrade LLM
        response quality.
    """

    model_config = ConfigDict(extra="forbid")

    story_cutoff_index: int = Field(ge=0)
    pre_cutoff_story_summary: str | None = Field(
        default=None,
        max_length=MAX_STORY_SUMMARY_BLOCK_LENGTH,
    )


class SessionNarrativeRetrieve(SessionNarrativeBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
    template_narrative_id: int | None
    story_cutoff_index: int = Field(default=0, ge=0)
    pre_cutoff_story_summary: str | None = Field(
        default=None,
        max_length=MAX_STORY_SUMMARY_BLOCK_LENGTH,
    )

    session_characters: list[SessionCharacterList] = Field(
        default_factory=list
    )


class SessionNarrativeListBase(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str


class SessionNarrativeList(SessionNarrativeListBase):
    template_narrative_id: int | None
