"""Pydantic CRUD schemas for character templates."""

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from narrative_engine.config import (
    MAX_CHARACTER_STATUS_LENGTH,
)
from .template_character_background import TemplateCharacterBackgroundList


class TemplateCharacterBase(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    initial_status: str = Field(max_length=MAX_CHARACTER_STATUS_LENGTH)


class TemplateCharacterCreate(TemplateCharacterBase):
    template_narrative_id: int


class TemplateCharacterUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
    )
    initial_status: str | None = Field(
        default=None,
        max_length=MAX_CHARACTER_STATUS_LENGTH,
    )
    initial_background_id: int | None = Field(default=None, gt=0)

    @field_validator(
        "name",
        "initial_status",
        "initial_background_id",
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
            raise ValueError("Fields in a template character update cannot be null.")
        return value


class TemplateCharacterRetrieve(TemplateCharacterBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
    template_narrative_id: int
    initial_background_id: int | None = None
    initial_background: TemplateCharacterBackgroundList | None = None
    character_backgrounds: list[TemplateCharacterBackgroundList] = Field(
        default_factory=list
    )


class TemplateCharacterList(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    initial_background_id: int | None = None
    initial_background: TemplateCharacterBackgroundList | None = None
