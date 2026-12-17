from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


from narrative_engine.config import (
    MAX_CHARACTER_STATUS_LENGTH,
    MAX_EMOTION_LENGTH,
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


class TemplateCharacterBase(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    background_description: str
    initial_status: str = Field(max_length=MAX_CHARACTER_STATUS_LENGTH)
    available_emotions: list[str] = Field(default_factory=list)

    @field_validator("available_emotions")
    @classmethod
    def validate_available_emotions(cls, value: list[str]) -> list[str]:
        return _normalize_emotion_list(value)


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
    available_emotions: list[str] | None = None

    @field_validator(
        "name",
        "background_description",
        "initial_status",
        "available_emotions",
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

    @field_validator("available_emotions")
    @classmethod
    def validate_available_emotions(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        return _normalize_emotion_list(value)


class TemplateCharacterRetrieve(TemplateCharacterBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
    template_narrative_id: int


class TemplateCharacterList(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    background_description: str
    available_emotions: list[str] = Field(default_factory=list)
