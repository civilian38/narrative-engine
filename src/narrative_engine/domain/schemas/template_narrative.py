from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from narrative_engine.config import (
    MAX_BACKDROP_LENGTH,
    MAX_WORLD_SITUATION_LENGTH,
)
from .template_character import TemplateCharacterList
from .template_narrative_background import TemplateNarrativeBackgroundList
from .session_narrative import SessionNarrativeListBase


def _normalize_backdrop_list(values: list[str]) -> list[str]:
    normalized: list[str] = []
    for item in values:
        stripped = item.strip()
        if not stripped:
            raise ValueError("Backdrop markers must not be empty or blank.")
        if len(stripped) > MAX_BACKDROP_LENGTH:
            raise ValueError(
                f"Backdrop marker must be at most {MAX_BACKDROP_LENGTH} characters; "
                f"received {len(stripped)}."
            )
        normalized.append(stripped)
    return list(dict.fromkeys(normalized))


class TemplateNarrativeBase(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    template_description: str | None = None
    initial_situation: str = Field(max_length=MAX_WORLD_SITUATION_LENGTH)
    available_backdrops: list[str] = Field(default_factory=list)

    @field_validator("available_backdrops")
    @classmethod
    def validate_available_backdrops(cls, value: list[str]) -> list[str]:
        return _normalize_backdrop_list(value)


class TemplateNarrativeCreate(TemplateNarrativeBase):
    pass


class TemplateNarrativeUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
    )
    initial_situation: str | None = Field(
        default=None,
        max_length=MAX_WORLD_SITUATION_LENGTH,
    )
    template_description: str | None = None
    available_backdrops: list[str] | None = None
    initial_background_id: int | None = Field(default=None, gt=0)

    @field_validator(
        "name",
        "initial_situation",
        "available_backdrops",
        "initial_background_id",
    )
    @classmethod
    def reject_none(cls, value):
        """Reject explicit ``None`` values for non-nullable update fields.

        Args:
            value: Field value supplied to the partial update payload.
        """
        if value is None:
            raise ValueError("Fields in a template narrative update cannot be null.")
        return value

    @field_validator("available_backdrops")
    @classmethod
    def validate_available_backdrops(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        return _normalize_backdrop_list(value)


class TemplateNarrativeRetrieve(TemplateNarrativeBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
    initial_background_id: int | None = None
    initial_background: TemplateNarrativeBackgroundList | None = None

    narrative_backgrounds: list[TemplateNarrativeBackgroundList] = Field(
        default_factory=list
    )

    template_characters: list[TemplateCharacterList] = Field(
        default_factory=list
    )

    session_narratives: list[SessionNarrativeListBase] = Field(
        default_factory=list
    )


class TemplateNarrativeList(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    template_description: str | None = None
    initial_background_id: int | None = None
