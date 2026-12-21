
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from narrative_engine.config import (
    MAX_CHARACTER_STATUS_LENGTH,
    MAX_EMOTION_LENGTH,
    MAX_MEMORY_SUMMARY_BLOCK_LENGTH,
)
from .session_character_background import SessionCharacterBackgroundList
from .session_character_memory import SessionCharacterMemoryCharacterList
from .session_character_opinion import (
    SessionCharacterOpinionToOthers,
    SessionCharacterOpinionFromOthers,
)


def _normalize_emotion_list(values: list[str]) -> list[str]:
    normalized: list[str] = []
    for item in values:
        stripped = item.strip()
        if not stripped:
            raise ValueError("Emotion markers must not be empty or blank.")
        if len(stripped) > MAX_EMOTION_LENGTH:
            raise ValueError(
                f"Emotion marker must be at most {MAX_EMOTION_LENGTH} characters; "
                f"received {len(stripped)}."
            )
        normalized.append(stripped)
    return list(dict.fromkeys(normalized))


def _normalize_optional_emotion(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    if len(stripped) > MAX_EMOTION_LENGTH:
        raise ValueError(
            f"Emotion marker must be at most {MAX_EMOTION_LENGTH} characters; "
            f"received {len(stripped)}."
        )
    return stripped


class SessionCharacterBase(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    status: str = Field(max_length=MAX_CHARACTER_STATUS_LENGTH)
    available_emotions: list[str] = Field(default_factory=list)
    current_emotion: str | None = Field(default=None, max_length=MAX_EMOTION_LENGTH)

    @field_validator("available_emotions")
    @classmethod
    def validate_available_emotions(cls, value: list[str]) -> list[str]:
        return _normalize_emotion_list(value)

    @field_validator("current_emotion", mode="before")
    @classmethod
    def validate_current_emotion(cls, value: str | None) -> str | None:
        if isinstance(value, str):
            return _normalize_optional_emotion(value)
        return value


class SessionCharacterCreate(SessionCharacterBase):
    session_narrative_id: int


class SessionCharacterUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
    )
    status: str | None = Field(
        default=None,
        max_length=MAX_CHARACTER_STATUS_LENGTH,
    )
    available_emotions: list[str] | None = None
    current_emotion: str | None = Field(default=None, max_length=MAX_EMOTION_LENGTH)

    @field_validator(
        "name",
        "status",
        "available_emotions",
    )
    @classmethod
    def reject_none(cls, value):
        """Reject explicit ``None`` values for non-nullable update fields.

        Args:
            value: Field value supplied to the partial update payload.
        """
        if value is None:
            raise ValueError("Fields in a session character update cannot be null.")
        return value

    @field_validator("available_emotions")
    @classmethod
    def validate_available_emotions(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        return _normalize_emotion_list(value)

    @field_validator("current_emotion", mode="before")
    @classmethod
    def validate_current_emotion(cls, value: str | None) -> str | None:
        if isinstance(value, str):
            return _normalize_optional_emotion(value)
        return value


class SessionCharacterMemoryCompactionUpdate(BaseModel):
    """Atomic update payload for ``memory_cutoff_index`` and ``pre_cutoff_memory_summary``.

    Kept separate from :class:`SessionCharacterUpdate` to avoid accidental
    misalignment between the summary and remaining verbatim memories.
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
    background_id: int
    background: SessionCharacterBackgroundList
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
    background_id: int
    background: SessionCharacterBackgroundList
    status: str
    available_emotions: list[str] = Field(default_factory=list)
    current_emotion: str | None = None
