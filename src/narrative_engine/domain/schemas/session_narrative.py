"""Pydantic CRUD and compaction schemas for playable session narratives."""

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from narrative_engine.config import (
    MAX_BACKDROP_LENGTH,
    MAX_STORY_SUMMARY_BLOCK_LENGTH,
    MAX_WORLD_SITUATION_LENGTH,
)
from .session_character import SessionCharacterList
from .session_narrative_background import SessionNarrativeBackgroundList


def _normalize_optional_backdrop(value: str | None) -> str | None:
    """Trim and validate an optional scene backdrop marker string.

    Args:
        value: Raw backdrop marker string or ``None``.

    Returns:
        Trimmed backdrop marker string, or ``None`` if empty or ``None``.

    Raises:
        ValueError: If the trimmed marker exceeds ``MAX_BACKDROP_LENGTH``.
    """
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    if len(stripped) > MAX_BACKDROP_LENGTH:
        raise ValueError(
            f"Backdrop marker must be at most {MAX_BACKDROP_LENGTH} characters; "
            f"received {len(stripped)}."
        )
    return stripped


class SessionNarrativeBase(BaseModel):
    title: str = Field(min_length=1, max_length=100)
    situation: str = Field(max_length=MAX_WORLD_SITUATION_LENGTH)
    user_note: str | None = None
    current_backdrop: str | None = Field(default=None, max_length=MAX_BACKDROP_LENGTH)

    @field_validator("current_backdrop", mode="before")
    @classmethod
    def validate_current_backdrop(cls, value: str | None) -> str | None:
        """Trim and validate ``current_backdrop`` when given as a string.

        Args:
            value: Raw backdrop marker string or ``None``.

        Returns:
            Normalized backdrop marker string or ``None``.
        """
        if isinstance(value, str):
            return _normalize_optional_backdrop(value)
        return value


class SessionNarrativeCreate(SessionNarrativeBase):
    template_narrative_id: int | None


class SessionNarrativeUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
    )
    situation: str | None = Field(
        default=None,
        max_length=MAX_WORLD_SITUATION_LENGTH,
    )
    user_note: str | None = None
    current_backdrop: str | None = Field(default=None, max_length=MAX_BACKDROP_LENGTH)

    @field_validator(
        "title",
        "situation",
    )
    @classmethod
    def reject_none(cls, value):
        """Reject explicit ``None`` values for non-nullable update fields.

        Args:
            value: Field value supplied to the partial update payload.

        Returns:
            The validated non-null value.
        """
        if value is None:
            raise ValueError("Fields in a session narrative update cannot be null.")
        return value

    @field_validator("current_backdrop", mode="before")
    @classmethod
    def validate_current_backdrop(cls, value: str | None) -> str | None:
        """Trim and validate ``current_backdrop`` when given as a string.

        Args:
            value: Raw backdrop marker string or ``None``.

        Returns:
            Normalized backdrop marker string or ``None``.
        """
        if isinstance(value, str):
            return _normalize_optional_backdrop(value)
        return value


class SessionNarrativeStoryCompactionUpdate(BaseModel):
    """Atomic update payload for ``story_cutoff_index`` and ``pre_cutoff_story_summary``.

    Kept separate from :class:`SessionNarrativeUpdate` to avoid accidental
    misalignment between the summary and remaining verbatim turns.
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
    background_id: int
    background: SessionNarrativeBackgroundList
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
