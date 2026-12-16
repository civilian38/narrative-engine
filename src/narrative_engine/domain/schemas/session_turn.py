from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from narrative_engine.config import MAX_TURN_EVENT_SUMMARY_LENGTH
from .session_dialogue import SessionDialogueList


class SessionTurnBase(BaseModel):
    turn_index: int = Field(ge=0)
    user_input: str
    event_summary: str = Field(
        default="",
        max_length=MAX_TURN_EVENT_SUMMARY_LENGTH,
    )


class SessionTurnCreate(SessionTurnBase):
    session_narrative_id: int


class SessionTurnUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_input: str | None = None
    event_summary: str | None = Field(
        default=None,
        max_length=MAX_TURN_EVENT_SUMMARY_LENGTH,
    )

    @field_validator("user_input", "event_summary")
    @classmethod
    def reject_none(cls, value, info):
        """Reject explicit ``None`` values for non-nullable turn update fields.

        Args:
            value: Field value supplied to the partial update payload.
            info: Pydantic validation info providing ``field_name``.
        """
        if value is None:
            raise ValueError(f"{info.field_name} cannot be null.")
        return value


class SessionTurnRetrieve(SessionTurnBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_narrative_id: int

    session_dialogues: list[SessionDialogueList] = Field(
        default_factory=list
    )


class SessionTurnList(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    turn_index: int
    user_input: str
    event_summary: str
