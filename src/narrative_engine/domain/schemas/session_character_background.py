"""Pydantic read-only snapshot schemas for session character backgrounds and transitions."""

from pydantic import BaseModel, ConfigDict, Field


class SessionCharacterBackgroundTransitionList(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_character_id: int
    from_background_id: int
    to_background_id: int
    condition: str


class SessionCharacterBackgroundTransitionRetrieve(SessionCharacterBackgroundTransitionList):
    pass


class SessionCharacterBackgroundList(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_character_id: int
    name: str
    background: str
    available_emotions: list[str] = Field(default_factory=list)


class SessionCharacterBackgroundRetrieve(SessionCharacterBackgroundList):
    outgoing_transitions: list[SessionCharacterBackgroundTransitionList] = Field(
        default_factory=list
    )
    incoming_transitions: list[SessionCharacterBackgroundTransitionList] = Field(
        default_factory=list
    )
