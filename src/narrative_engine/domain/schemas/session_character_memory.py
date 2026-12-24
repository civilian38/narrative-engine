"""Pydantic CRUD schemas for per-turn session character memories."""

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from narrative_engine.config import MAX_MEMORY_LENGTH


class SessionCharacterMemoryBase(BaseModel):
    memory: str = Field(min_length=1, max_length=MAX_MEMORY_LENGTH)


class SessionCharacterMemoryCreate(SessionCharacterMemoryBase):
    session_character_id: int
    session_turn_id: int

    @field_validator("session_character_id", "session_turn_id")
    @classmethod
    def validate_resource_id(cls, value: int) -> int:
        """Ensure referenced character and turn IDs are strictly positive integers.

        Args:
            value: Resource ID value to validate.

        Returns:
            Validated positive integer resource ID.
        """
        if value <= 0:
            raise ValueError("Resource IDs must be positive integers.")
        return value


class SessionCharacterMemoryUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    memory: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_MEMORY_LENGTH,
    )

    @field_validator("memory")
    @classmethod
    def reject_none(cls, value: str | None) -> str:
        """Reject explicit ``None`` values for ``memory``.

        Args:
            value: Memory text supplied to the update payload.

        Returns:
            Validated non-null memory string.
        """
        if value is None:
            raise ValueError("memory cannot be null.")
        return value


class SessionCharacterMemoryRetrieve(SessionCharacterMemoryBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_character_id: int
    session_turn_id: int


class SessionCharacterMemoryList(SessionCharacterMemoryRetrieve):
    pass


class SessionCharacterMemoryCharacterList(SessionCharacterMemoryBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_turn_id: int
