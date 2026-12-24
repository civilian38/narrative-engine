"""Pydantic read-only snapshot schemas for session narrative backgrounds and transitions."""

from pydantic import BaseModel, ConfigDict, Field


class SessionNarrativeBackgroundTransitionList(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_narrative_id: int
    from_background_id: int
    to_background_id: int
    condition: str


class SessionNarrativeBackgroundTransitionRetrieve(SessionNarrativeBackgroundTransitionList):
    pass


class SessionNarrativeBackgroundList(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_narrative_id: int
    name: str
    background: str
    available_backdrops: list[str] = Field(default_factory=list)


class SessionNarrativeBackgroundRetrieve(SessionNarrativeBackgroundList):
    outgoing_transitions: list[SessionNarrativeBackgroundTransitionList] = Field(
        default_factory=list
    )
    incoming_transitions: list[SessionNarrativeBackgroundTransitionList] = Field(
        default_factory=list
    )
