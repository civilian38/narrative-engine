from typing import Annotated, Literal
from enum import Enum

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from narrative_engine.config import (
    MAX_CHARACTER_STATUS_LENGTH,
    MAX_MEMORY_LENGTH,
    MAX_MEMORY_SUMMARY_BLOCK_LENGTH,
    MAX_OPINION_LENGTH,
    MAX_STORY_SUMMARY_BLOCK_LENGTH,
    MAX_TURN_EVENT_SUMMARY_LENGTH,
    MAX_WORLD_SITUATION_LENGTH,
)
from narrative_engine.domain.schemas.session_turn import SessionTurnRetrieve
from narrative_engine.exceptions import InvalidOperationError


def _extract_allowed_ids(info: ValidationInfo) -> set[int]:
    """Extract allowed_ids from the validation context."""
    if not info.context:
        raise InvalidOperationError("The validation context must include 'allowed_ids'.")
    if "allowed_ids" in info.context:
        return set(info.context["allowed_ids"])
    if "allowed_character_names" in info.context:
        return set(info.context["allowed_character_names"].keys())
    raise InvalidOperationError("The validation context must include 'allowed_ids'.")


def _extract_allowed_character_names(info: ValidationInfo) -> dict[int, str] | None:
    """Extract an optional {character_id: character_name} map from validation context."""
    if not info.context:
        return None
    mapping = info.context.get("allowed_character_names")
    if mapping is None:
        return None
    return dict(mapping)


def _format_allowed_character_pairs(
    allowed_character_names: dict[int, str],
    allowed_ids: set[int],
) -> str:
    return ", ".join(
        f"{name}(id:{cid})"
        for cid, name in sorted(allowed_character_names.items())
        if cid in allowed_ids
    )


def _validate_character_name_matches_id(
    character_id: int,
    character_name: str,
    info: ValidationInfo,
    *,
    id_field: str,
    name_field: str,
    extra_hint: str = "",
) -> None:
    """Validate that a returned character name matches the DB name for its ID."""
    allowed_character_names = _extract_allowed_character_names(info)
    if allowed_character_names is None:
        return

    allowed_ids = _extract_allowed_ids(info)
    allowed_pairs = _format_allowed_character_pairs(
        allowed_character_names,
        allowed_ids,
    )
    if character_id not in allowed_character_names:
        raise ValueError(
            f"Invalid {id_field} {character_id}. "
            f"Allowed characters: [{allowed_pairs}]."
        )

    expected_name = allowed_character_names[character_id]
    if character_name != expected_name:
        message = (
            f"{name_field} {character_name!r} does not match {id_field} {character_id} "
            f"(expected {expected_name!r}). "
            f"Allowed characters: [{allowed_pairs}]."
        )
        if extra_hint:
            message = f"{message} {extra_hint}"
        raise ValueError(message)


def _validate_single_allowed_id(v: int, info: ValidationInfo) -> int:
    """Validate that a single ID is included in the allowed IDs list."""
    allowed_ids = _extract_allowed_ids(info)
    if v not in allowed_ids:
        field_name = info.field_name or "id"
        raise ValueError(
            f"Invalid {field_name} {v}. Allowed IDs: {sorted(allowed_ids)}."
        )
    return v


def _resolve_max_length(info: ValidationInfo, key: str, default: int) -> int:
    """Resolve an optional per-language max length from validation context."""
    if info.context and key in info.context:
        return int(info.context[key])
    return default


# Reusable type with built-in allowed ID validation
AllowedId = Annotated[int, AfterValidator(_validate_single_allowed_id)]


# ==========================================
# 1. Story Creation
# ==========================================

class NarrationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["Narration"]
    content: str = Field(description="Narration text.")


class DialogueOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["Dialogue"]
    speaker_name: str = Field(description="Speaking character's name.")
    speaker_id: AllowedId = Field(description="Speaking character's ID (allowed IDs only).")
    content: str = Field(description="Spoken dialogue text.")

    @model_validator(mode="after")
    def validate_speaker_name_matches_id(self, info: ValidationInfo) -> "DialogueOutput":
        _validate_character_name_matches_id(
            self.speaker_id,
            self.speaker_name,
            info,
            id_field="speaker_id",
            name_field="speaker_name",
            extra_hint="Use Narration for speakers not in the allowed list.",
        )
        return self


StoryContentItem = Annotated[
    NarrationOutput | DialogueOutput,
    Field(discriminator="kind"),
]


class StoryCreationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    contents: list[StoryContentItem] = Field(
        description="Ordered narration and dialogue items (use Narration for non-allowed speakers)."
    )
    event_summary: str = Field(
        description=(
            "Dry, objective factual summary of events that occurred in this turn "
            f"(1-{MAX_TURN_EVENT_SUMMARY_LENGTH} chars)."
        )
    )
    new_world_situation: str = Field(
        description=f"World state after this turn for the next turn (max {MAX_WORLD_SITUATION_LENGTH} chars)."
    )
    involved_character_ids: list[AllowedId] = Field(
        description="Unique allowed IDs of characters involved in this turn."
    )

    @field_validator("event_summary")
    @classmethod
    def validate_event_summary_length(cls, v: str, info: ValidationInfo) -> str:
        max_length = _resolve_max_length(
            info,
            "max_turn_event_summary_length",
            MAX_TURN_EVENT_SUMMARY_LENGTH,
        )
        if len(v) == 0:
            raise ValueError("event_summary must not be empty.")
        if len(v) > max_length:
            raise ValueError(
                f"event_summary must be at most {max_length} characters; "
                f"received {len(v)}."
            )
        return v

    @field_validator("new_world_situation")
    @classmethod
    def validate_world_situation_length(cls, v: str, info: ValidationInfo) -> str:
        max_length = _resolve_max_length(
            info,
            "max_world_situation_length",
            MAX_WORLD_SITUATION_LENGTH,
        )
        if len(v) > max_length:
            raise ValueError(
                f"new_world_situation must be at most {max_length} characters; "
                f"received {len(v)}."
            )
        return v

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

    target_character_name: str = Field(description="Target character's name.")
    target_character_id: AllowedId = Field(description="Target character's ID (allowed IDs only).")
    new_opinion: str = Field(
        description=f"Updated opinion toward the target character (1-{MAX_OPINION_LENGTH} chars)."
    )

    @model_validator(mode="after")
    def validate_target_character_name_matches_id(
        self,
        info: ValidationInfo,
    ) -> "OpinionAlter":
        _validate_character_name_matches_id(
            self.target_character_id,
            self.target_character_name,
            info,
            id_field="target_character_id",
            name_field="target_character_name",
        )
        return self

    @field_validator("new_opinion")
    @classmethod
    def validate_opinion_length(cls, v: str, info: ValidationInfo) -> str:
        # Validate length at the application level regardless of API JSON Schema maxLength support
        max_length = _resolve_max_length(
            info,
            "max_opinion_length",
            MAX_OPINION_LENGTH,
        )
        if len(v) == 0:
            raise ValueError("new_opinion must not be empty.")
        if len(v) > max_length:
            raise ValueError(
                f"new_opinion must be at most {max_length} characters; received {len(v)}."
            )
        return v


class OpinionAlterList(BaseModel):
    model_config = ConfigDict(extra="forbid")

    alter_data: list[OpinionAlter] = Field(description="Changed opinions toward other characters.")


class CharacterUpdateResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    new_memory: str = Field(
        description=(
            "Character's subjective memory, emotional reaction, and personal interpretation "
            f"of this turn (1-{MAX_MEMORY_LENGTH} chars)."
        )
    )
    opinion_alter: OpinionAlterList = Field(
        description="Only opinions that changed this turn based on this character's memory; empty list if unchanged."
    )
    new_status: str = Field(
        description=(
            "Post-turn state resulting from accumulated memories, directing next-turn mood, tone, "
            f"and behavior (max {MAX_CHARACTER_STATUS_LENGTH} chars)."
        )
    )

    @field_validator("new_memory")
    @classmethod
    def validate_memory_length(cls, v: str, info: ValidationInfo) -> str:
        max_length = _resolve_max_length(
            info,
            "max_memory_length",
            MAX_MEMORY_LENGTH,
        )
        if len(v) == 0:
            raise ValueError("new_memory must not be empty.")
        if len(v) > max_length:
            raise ValueError(
                f"new_memory must be at most {max_length} characters; "
                f"received {len(v)}."
            )
        return v

    @field_validator("new_status")
    @classmethod
    def validate_status_length(cls, v: str, info: ValidationInfo) -> str:
        max_length = _resolve_max_length(
            info,
            "max_character_status_length",
            MAX_CHARACTER_STATUS_LENGTH,
        )
        if len(v) > max_length:
            raise ValueError(
                f"new_status must be at most {max_length} characters; "
                f"received {len(v)}."
            )
        return v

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

# ==========================================
# 4. Summary
# ==========================================

class StorySummaryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    new_summary: str = Field(
        description=(
            "Consolidated story summary preserving causal narrative progression, world shifts, "
            f"and unresolved clues or foreshadowing (1-{MAX_STORY_SUMMARY_BLOCK_LENGTH} chars)."
        )
    )

    @field_validator("new_summary")
    @classmethod
    def validate_story_summary_length(cls, v: str, info: ValidationInfo) -> str:
        max_length = _resolve_max_length(
            info,
            "max_story_summary_length",
            MAX_STORY_SUMMARY_BLOCK_LENGTH,
        )
        if not v.strip():
            raise ValueError("new_summary must not be empty.")
        if len(v) > max_length:
            raise ValueError(
                f"new_summary must be at most {max_length} characters; "
                f"received {len(v)}."
            )
        return v


class CharacterMemorySummaryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    new_summary: str = Field(
        description=(
            "Consolidated character memory summary preserving subjective inner changes, "
            "emotional arc, and unresolved clues or foreshadowing from the character's "
            f"perspective (1-{MAX_MEMORY_SUMMARY_BLOCK_LENGTH} chars)."
        )
    )

    @field_validator("new_summary")
    @classmethod
    def validate_memory_summary_length(cls, v: str, info: ValidationInfo) -> str:
        max_length = _resolve_max_length(
            info,
            "max_memory_summary_length",
            MAX_MEMORY_SUMMARY_BLOCK_LENGTH,
        )
        if not v.strip():
            raise ValueError("new_summary must not be empty.")
        if len(v) > max_length:
            raise ValueError(
                f"new_summary must be at most {max_length} characters; "
                f"received {len(v)}."
            )
        return v