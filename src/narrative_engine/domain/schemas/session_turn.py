"""Pydantic CRUD schemas for story turns within a session narrative."""

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from narrative_engine.config import (
    MAX_BACKDROP_LENGTH,
    MAX_TURN_EVENT_SUMMARY_LENGTH,
)
from .session_dialogue import SessionDialogueList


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


class SessionTurnBase(BaseModel):
    turn_index: int = Field(ge=0)
    user_input: str
    event_summary: str = Field(
        default="",
        max_length=MAX_TURN_EVENT_SUMMARY_LENGTH,
    )
    backdrop: str | None = Field(default=None, max_length=MAX_BACKDROP_LENGTH)

    @field_validator("backdrop", mode="before")
    @classmethod
    def validate_backdrop(cls, value: str | None) -> str | None:
        """Trim and validate ``backdrop`` when given as a string.

        Args:
            value: Raw backdrop marker string or ``None``.

        Returns:
            Normalized backdrop marker string or ``None``.
        """
        if isinstance(value, str):
            return _normalize_optional_backdrop(value)
        return value


class SessionTurnCreate(SessionTurnBase):
    session_narrative_id: int
    background_id: int = Field(gt=0)


class SessionTurnUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_input: str | None = None
    event_summary: str | None = Field(
        default=None,
        max_length=MAX_TURN_EVENT_SUMMARY_LENGTH,
    )
    backdrop: str | None = Field(default=None, max_length=MAX_BACKDROP_LENGTH)

    @field_validator("user_input", "event_summary")
    @classmethod
    def reject_none(cls, value, info):
        """Reject explicit ``None`` values for non-nullable turn update fields.

        Args:
            value: Field value supplied to the partial update payload.
            info: Pydantic validation info providing ``field_name``.

        Returns:
            The validated non-null value.
        """
        if value is None:
            raise ValueError(f"{info.field_name} cannot be null.")
        return value

    @field_validator("backdrop", mode="before")
    @classmethod
    def validate_backdrop(cls, value: str | None) -> str | None:
        """Trim and validate ``backdrop`` when given as a string.

        Args:
            value: Raw backdrop marker string or ``None``.

        Returns:
            Normalized backdrop marker string or ``None``.
        """
        if isinstance(value, str):
            return _normalize_optional_backdrop(value)
        return value


class SessionTurnRetrieve(SessionTurnBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_narrative_id: int
    background_id: int
    background_name: str

    session_dialogues: list[SessionDialogueList] = Field(
        default_factory=list
    )


class SessionTurnList(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    turn_index: int
    user_input: str
    event_summary: str
    backdrop: str | None = None
    background_id: int
    background_name: str
