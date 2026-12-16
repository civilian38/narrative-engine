from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


from narrative_engine.config import MAX_CHARACTER_STATUS_LENGTH


class TemplateCharacterBase(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    background_description: str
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
    background_description: str | None = None
    initial_status: str | None = Field(
        default=None,
        max_length=MAX_CHARACTER_STATUS_LENGTH,
    )

    @field_validator(
        "name",
        "background_description",
        "initial_status",
    )
    @classmethod
    def reject_none(cls, value):
        """Reject explicit ``None`` values for non-nullable update fields.

        Args:
            value: Field value supplied to the partial update payload.
        """
        if value is None:
            raise ValueError("Fields in a template character update cannot be null.")
        return value


class TemplateCharacterRetrieve(TemplateCharacterBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
    template_narrative_id: int


class TemplateCharacterList(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    background_description: str
