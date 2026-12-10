
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from narrative_engine.config import (
    MAX_CHARACTER_STATUS_LENGTH,
    MAX_MEMORY_SUMMARY_BLOCK_LENGTH,
)
from .session_character_memory import SessionCharacterMemoryCharacterList
from .session_character_opinion import (
    SessionCharacterOpinionToOthers,
    SessionCharacterOpinionFromOthers,
)


class SessionCharacterBase(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    background_description: str
    status: str = Field(max_length=MAX_CHARACTER_STATUS_LENGTH)


class SessionCharacterCreate(SessionCharacterBase):
    session_narrative_id: int


class SessionCharacterUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
    )
    background_description: str | None = None
    status: str | None = Field(
        default=None,
        max_length=MAX_CHARACTER_STATUS_LENGTH,
    )

    @field_validator(
        "name",
        "background_description",
        "status",
    )
    @classmethod
    def reject_none(cls, value):
        if value is None:
            raise ValueError("Fields in a session character update cannot be null.")
        return value


class SessionCharacterMemoryCompactionUpdate(BaseModel):
    """Payload for atomically updating character memory compaction state.

    Warning:
        Both ``memory_cutoff_index`` and ``pre_cutoff_memory_summary`` directly
        shape the compressed memories sent to the LLM, so neither is editable
        through :class:`SessionCharacterUpdate`. In particular, arbitrarily
        modifying ``memory_cutoff_index`` outside the compaction workflow can
        desynchronize the summary from remaining verbatim memories and degrade
        LLM response quality.
    """

    model_config = ConfigDict(extra="forbid")

    memory_cutoff_index: int = Field(ge=0)
    pre_cutoff_memory_summary: str | None = Field(
        default=None,
        max_length=MAX_MEMORY_SUMMARY_BLOCK_LENGTH,
    )


class SessionCharacterRetrieve(SessionCharacterBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_narrative_id: int
    memory_cutoff_index: int = Field(default=0, ge=0)
    pre_cutoff_memory_summary: str | None = Field(
        default=None,
        max_length=MAX_MEMORY_SUMMARY_BLOCK_LENGTH,
    )

    character_memories: list[SessionCharacterMemoryCharacterList] = Field(
        default_factory=list
    )

    opinions_to_others: list[SessionCharacterOpinionToOthers] = Field(
        default_factory=list
    )

    opinions_from_others: list[SessionCharacterOpinionFromOthers] = Field(
        default_factory=list
    )


class SessionCharacterList(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    background_description: str
    status: str
