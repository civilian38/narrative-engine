from typing import Annotated, Literal
from enum import Enum

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
)

from narrative_engine.domain.schemas.session_turn import SessionTurnRetrieve
from narrative_engine.exceptions import InvalidOperationError


def _extract_allowed_ids(info: ValidationInfo) -> set[int]:
    """Extract allowed_ids from the validation context."""
    if not info.context or "allowed_ids" not in info.context:
        raise InvalidOperationError("The validation context must include 'allowed_ids'.")
    return set(info.context["allowed_ids"])


def _validate_single_allowed_id(v: int, info: ValidationInfo) -> int:
    """Validate that a single ID is included in the allowed IDs list."""
    allowed_ids = _extract_allowed_ids(info)
    if v not in allowed_ids:
        field_name = info.field_name or "id"
        raise ValueError(
            f"Invalid {field_name} {v}. Allowed IDs: {sorted(allowed_ids)}."
        )
    return v


# Reusable type with built-in allowed ID validation
AllowedId = Annotated[int, AfterValidator(_validate_single_allowed_id)]


# ==========================================
# 1. Story Creation
# ==========================================

class NarrationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["Narration"]
    content: str = Field(description="서술 내용")


class DialogueOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["Dialogue"]
    speaker_name: str = Field(description="발화한 인물의 이름")
    speaker_id: AllowedId = Field(
        description="발화한 인물의 ID (프롬프트에 명시된 허용 ID만 사용)"
    )
    content: str = Field(description="대사 내용")


StoryContentItem = Annotated[
    NarrationOutput | DialogueOutput,
    Field(discriminator="kind"),
]


class StoryCreationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    contents: list[StoryContentItem] = Field(
        description="순서대로 배열된 서술과 대사. 주의: 허용된 ID값을 가진 인물 외의 대사는 서술(Narration)로 처리할 것"
    )
    new_world_situation: str = Field(description="이번 사건 이후 세계관의 상황")
    involved_character_ids: list[AllowedId] = Field(
        description="이번 이야기에 연관된 인물들의 ID (중복 없이, 프롬프트에 명시된 허용 ID만 사용)"
    )

    @field_validator("involved_character_ids")
    @classmethod
    def deduplicate_ids(cls, ls_v: list[int]) -> list[int]:
        # Remove duplicates while preserving order after validating each AllowedId element
        return list(dict.fromkeys(ls_v))


# ==========================================
# 2. Character Change
# ==========================================

class OpinionAlter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_character_name: str = Field(description="변경 대상 인물의 이름.")
    target_character_id: AllowedId = Field(
        description="변경 대상 인물 ID (프롬프트에 명시된 허용 ID만 사용)"
    )
    new_opinion: str = Field(
        description="대상 인물에 대해 새로 형성된 의견 (공백 포함 150자 이내)"
    )

    @field_validator("new_opinion")
    @classmethod
    def validate_opinion_length(cls, v: str) -> str:
        # Validate length at the application level regardless of API JSON Schema maxLength support
        if len(v) > 150:
            raise ValueError(
                f"new_opinion must be at most 150 characters; received {len(v)}."
            )
        return v


class OpinionAlterList(BaseModel):
    model_config = ConfigDict(extra="forbid")

    alter_data: list[OpinionAlter] = Field(description="변경할 인물 의견 목록")


class CharacterUpdateResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    new_status: str = Field(description="인물의 새 상태")
    new_memory: str = Field(description="이번 사건을 이 인물이 어떻게 기억할지에 대한 텍스트")
    opinion_alter: OpinionAlterList = Field(
        description="다른 인물들에 대한 의견 변경 목록. 의견을 변경할 필요가 있는 인물들에 대해서만 목록을 작성하라."
    )

# ==========================================
# 3. model services
# ==========================================

class StreamQueueItemType(str, Enum):
    """Kinds of events delivered to consumers of the model output stream."""

    content = "content"
    done = "done"
    error_retry = "error_retry"
    error_fail = "error_fail"


class StreamQueueItem(BaseModel):
    """Represent one content, completion, or failure event in the output stream."""

    type: StreamQueueItemType
    content: StoryContentItem | SessionTurnRetrieve | None


class LMSStatus(str, Enum):
    """Represent the current phase of local story generation and persistence."""

    idle = "idle"
    creating_story = "creating_story"
    updating_character = "updating_character"
    updating_db = "updating_db"