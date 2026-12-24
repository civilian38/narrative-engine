"""Pydantic CRUD schemas for directed opinions between session characters."""

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from narrative_engine.config import MAX_OPINION_LENGTH


class SessionCharacterOpinionBase(BaseModel):
    opinion: str = Field(min_length=1, max_length=MAX_OPINION_LENGTH)


class SessionCharacterOpinionCreate(SessionCharacterOpinionBase):
    session_narrative_id: int
    from_character_id: int
    to_character_id: int

    @field_validator("from_character_id", "to_character_id")
    @classmethod
    def validate_character_id(cls, value):
        """Ensure character IDs are strictly positive integers.

        Args:
            value: Character ID value to validate.

        Returns:
            Validated positive integer character ID.
        """
        if value <= 0:
            raise ValueError("Character IDs must be positive integers.")
        return value


class SessionCharacterOpinionUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    opinion: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_OPINION_LENGTH,
    )

    @field_validator("opinion")
    @classmethod
    def reject_none(cls, value):
        """Reject explicit ``None`` values for ``opinion``.

        Args:
            value: Opinion text supplied to the update payload.

        Returns:
            Validated non-null opinion string.
        """
        if value is None:
            raise ValueError("The opinion cannot be null.")
        return value


class SessionCharacterOpinionRetrieve(SessionCharacterOpinionBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_narrative_id: int
    from_character_id: int
    to_character_id: int


class SessionCharacterOpinionList(SessionCharacterOpinionRetrieve):
    pass


class SessionCharacterOpinionToOthers(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    to_character_id: int
    opinion: str


class SessionCharacterOpinionFromOthers(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    from_character_id: int
    opinion: str
