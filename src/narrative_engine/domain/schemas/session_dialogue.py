"""Pydantic CRUD schemas for narration and dialogue entries within story turns."""

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from narrative_engine.config import MAX_EMOTION_LENGTH
from narrative_engine.domain.models import DialogueType


def _normalize_optional_emotion(value: str | None) -> str | None:
    """Trim and validate an optional character emotion marker string.

    Args:
        value: Raw emotion marker string or ``None``.

    Returns:
        Trimmed emotion marker string, or ``None`` if empty or ``None``.

    Raises:
        ValueError: If the trimmed marker exceeds ``MAX_EMOTION_LENGTH``.
    """
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    if len(stripped) > MAX_EMOTION_LENGTH:
        raise ValueError(
            f"Emotion marker must be at most {MAX_EMOTION_LENGTH} characters; "
            f"received {len(stripped)}."
        )
    return stripped


class SessionDialogueBase(BaseModel):
    content: str
    position: int = Field(ge=0)
    kind: DialogueType
    emotion: str | None = Field(default=None, max_length=MAX_EMOTION_LENGTH)

    @field_validator("emotion", mode="before")
    @classmethod
    def validate_emotion(cls, value: str | None) -> str | None:
        """Trim and validate ``emotion`` when given as a string.

        Args:
            value: Raw emotion marker string or ``None``.

        Returns:
            Normalized emotion marker string or ``None``.
        """
        if isinstance(value, str):
            return _normalize_optional_emotion(value)
        return value


class SessionDialogueCreate(SessionDialogueBase):
    session_turn_id: int
    speaker_id: int | None = None
    speaker_background_id: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def validate_speaker(self):
        """Ensure ``Dialogue`` specifies ``speaker_id`` and ``Narration`` leaves speaker, emotion, and ``speaker_background_id`` ``None``.

        Returns:
            The validated :class:`SessionDialogueCreate` instance.
        """
        if self.kind == DialogueType.Dialogue:
            if self.speaker_id is None:
                raise ValueError("A dialogue must have a speaker.")

        elif self.kind == DialogueType.Narration:
            if self.speaker_id is not None:
                raise ValueError("Narration cannot have a speaker.")
            if self.emotion is not None:
                raise ValueError("Narration cannot have an emotion.")
            if self.speaker_background_id is not None:
                raise ValueError("Narration cannot have a speaker_background_id.")

        return self


class SessionDialogueUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str | None = None
    position: int | None = Field(
        default=None,
        ge=0,
    )
    kind: DialogueType | None = None
    speaker_id: int | None = None
    emotion: str | None = Field(default=None, max_length=MAX_EMOTION_LENGTH)

    @field_validator(
        "content",
        "position",
        "kind",
    )
    @classmethod
    def reject_none(cls, value):
        """Reject explicit ``None`` values for non-nullable dialogue update fields.

        Args:
            value: Field value supplied to the partial update payload.

        Returns:
            The validated non-null value.
        """
        if value is None:
            raise ValueError("This field cannot be null.")
        return value

    @field_validator("emotion", mode="before")
    @classmethod
    def validate_emotion(cls, value: str | None) -> str | None:
        """Trim and validate ``emotion`` when given as a string.

        Args:
            value: Raw emotion marker string or ``None``.

        Returns:
            Normalized emotion marker string or ``None``.
        """
        if isinstance(value, str):
            return _normalize_optional_emotion(value)
        return value

    @model_validator(mode="after")
    def validate_speaker(self):
        """Validate ``kind``, ``speaker_id``, and ``emotion`` consistency when updated together.

        Returns:
            The validated :class:`SessionDialogueUpdate` instance.
        """
        if {"kind", "emotion"}.issubset(self.model_fields_set):
            if self.kind == DialogueType.Narration and self.emotion is not None:
                raise ValueError("Narration cannot have an emotion.")

        if not {
            "kind",
            "speaker_id",
        }.issubset(self.model_fields_set):
            return self

        if self.kind == DialogueType.Dialogue:
            if self.speaker_id is None:
                raise ValueError("A dialogue must have a speaker.")

        elif self.kind == DialogueType.Narration:
            if self.speaker_id is not None:
                raise ValueError("Narration cannot have a speaker.")

        return self


class SessionDialogueRetrieve(SessionDialogueBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_turn_id: int
    speaker_id: int | None
    speaker_background_id: int | None = None
    speaker_background_name: str | None = None


class SessionDialogueList(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_turn_id: int
    content: str
    position: int
    kind: DialogueType
    speaker_id: int | None
    speaker_background_id: int | None = None
    speaker_background_name: str | None = None
    emotion: str | None = None
