"""Pydantic structured-output schemas, validators, and streaming event types for LLM I/O."""

from typing import Annotated, Any, Literal, Self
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
    """Extract allowed character IDs from the Pydantic validation context.

    Args:
        info: Pydantic validation info containing the runtime ``context`` dict.

    Returns:
        Set of permitted character IDs.

    Raises:
        InvalidOperationError: If neither ``allowed_ids`` nor ``allowed_character_names``
            is provided in ``info.context``.
    """
    if not info.context:
        raise InvalidOperationError("The validation context must include 'allowed_ids'.")
    if "allowed_ids" in info.context:
        return set(info.context["allowed_ids"])
    if "allowed_character_names" in info.context:
        return set(info.context["allowed_character_names"].keys())
    raise InvalidOperationError("The validation context must include 'allowed_ids'.")


def _extract_allowed_character_names(info: ValidationInfo) -> dict[int, str] | None:
    """Extract an optional ``{character_id: character_name}`` map from validation context.

    Args:
        info: Pydantic validation info containing the runtime ``context`` dict.

    Returns:
        Copy of the character ID-to-name mapping, or ``None`` if absent.
    """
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
    """Format allowed ``name(id:N)`` character pairs for validation error messages.

    Args:
        allowed_character_names: Mapping of character IDs to expected DB names.
        allowed_ids: Set of character IDs permitted in the current context.

    Returns:
        Comma-separated ``"name(id:N)"`` string sorted by character ID.
    """
    return ", ".join(
        f"{name}(id:{character_id})"
        for character_id, name in sorted(allowed_character_names.items())
        if character_id in allowed_ids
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
    """Validate that a returned character name matches the DB name for its ID.

    Args:
        character_id: Character ID returned by the model.
        character_name: Character name paired with ``character_id``.
        info: Pydantic validation info carrying ``allowed_character_names``.
        id_field: Field name for ``character_id`` shown in error messages.
        name_field: Field name for ``character_name`` shown in error messages.
        extra_hint: Optional corrective instruction appended on mismatch.

    Raises:
        ValueError: If ``character_id`` is not allowed or ``character_name`` does not
            match the expected DB name.
    """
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


def _validate_single_allowed_id(value: int, info: ValidationInfo) -> int:
    """Validate that a single ID is present in the context's ``allowed_ids``.

    Args:
        value: Character ID value to validate.
        info: Pydantic validation info containing ``allowed_ids``.

    Returns:
        Validated integer ID.

    Raises:
        ValueError: If ``value`` is not in ``allowed_ids``.
    """
    allowed_ids = _extract_allowed_ids(info)
    if value not in allowed_ids:
        field_name = info.field_name or "id"
        raise ValueError(
            f"Invalid {field_name} {value}. Allowed IDs: {sorted(allowed_ids)}."
        )
    return value


def _resolve_max_length(info: ValidationInfo, key: str, default: int) -> int:
    """Resolve an optional per-language max length from validation context.

    Args:
        info: Pydantic validation info carrying optional locale length overrides.
        key: Context dictionary key to look up.
        default: Fallback maximum character length when ``key`` is absent.

    Returns:
        Effective integer maximum character length.
    """
    if info.context and key in info.context:
        return int(info.context[key])
    return default


def _extract_allowed_backdrops(info: ValidationInfo) -> list[str] | None:
    """Extract optional allowed backdrop markers from Pydantic validation context.

    Args:
        info: Pydantic validation info containing the runtime ``context`` dict.

    Returns:
        List of allowed backdrop marker strings, or ``None`` if unconfigured.
    """
    if not info.context or "allowed_backdrops" not in info.context:
        return None
    allowed = info.context["allowed_backdrops"]
    if allowed is None:
        return None
    return list(allowed)


def _extract_allowed_character_emotions(info: ValidationInfo) -> dict[int, list[str]] | None:
    """Extract optional per-character allowed emotion markers from validation context.

    Args:
        info: Pydantic validation info containing the runtime ``context`` dict.

    Returns:
        Mapping of ``{character_id: allowed_emotions}``, or ``None`` if unconfigured.
    """
    if not info.context or "allowed_character_emotions" not in info.context:
        return None
    mapping = info.context["allowed_character_emotions"]
    if mapping is None:
        return None
    return {int(character_id): list(emotions) for character_id, emotions in mapping.items()}


def _extract_allowed_target_backgrounds(info: ValidationInfo) -> dict[int, str]:
    """Extract required ``{target_background_id: target_background_name}`` map from context.

    Args:
        info: Pydantic validation info containing ``allowed_target_backgrounds``.

    Returns:
        Dictionary mapping permitted destination background IDs to their names.

    Raises:
        InvalidOperationError: If ``allowed_target_backgrounds`` is missing or ``None``.
    """
    if not info.context or "allowed_target_backgrounds" not in info.context:
        raise InvalidOperationError(
            "The validation context must include 'allowed_target_backgrounds'."
        )
    mapping = info.context["allowed_target_backgrounds"]
    if mapping is None:
        raise InvalidOperationError(
            "The validation context must include 'allowed_target_backgrounds'."
        )
    return {int(bg_id): str(bg_name) for bg_id, bg_name in mapping.items()}


def _validate_marker_value(
    value: str | None,
    allowed_values: list[str] | None,
    *,
    field_label: str,
) -> str | None:
    """Validate an optional visual marker against an allowed list.

    Empty or whitespace-only strings are normalized to ``None``. When
    ``allowed_values`` is ``None`` (no context restriction supplied), only
    normalization is applied. When ``allowed_values`` is empty, only ``None``
    is accepted; otherwise the value must exactly match one of the configured
    markers.

    Args:
        value: Raw marker string or ``None`` returned by the model.
        allowed_values: Allowed marker list, empty list (forbidding non-null), or ``None`` (unrestricted).
        field_label: Human-readable field label used in validation errors.

    Returns:
        Normalized marker string or ``None``.

    Raises:
        ValueError: If ``value`` violates the configured ``allowed_values`` constraint.
    """
    normalized = value.strip() or None if isinstance(value, str) else value

    if allowed_values is None:
        return normalized

    if not allowed_values:
        if normalized is not None:
            raise ValueError(
                f"Invalid {field_label} {normalized!r}. "
                "No allowed markers are configured; return null."
            )
        return None

    if normalized is None or normalized not in allowed_values:
        raise ValueError(
            f"Invalid {field_label} {normalized!r}. Allowed values: {allowed_values}."
        )
    return normalized


def _validate_backdrop_from_context(value: str | None, info: ValidationInfo) -> str | None:
    """Validate a scene backdrop marker against ``allowed_backdrops`` in context.

    Args:
        value: Raw backdrop marker string or ``None``.
        info: Pydantic validation info containing optional ``allowed_backdrops``.

    Returns:
        Validated backdrop marker string or ``None``.
    """
    allowed_backdrops = _extract_allowed_backdrops(info)
    return _validate_marker_value(value, allowed_backdrops, field_label="backdrop")


# Reusable type with built-in allowed ID validation
AllowedId = Annotated[int, AfterValidator(_validate_single_allowed_id)]


# ==========================================
# 1. Story Creation
# ==========================================

class BackdropOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backdrop: str = Field(description="Selected scene visual backdrop marker.")
    background_id: int | None = None
    background_name: str | None = None


class BackdropValidationPayload(BaseModel):
    """Internal helper schema for validating a streamed ``backdrop`` field early."""

    model_config = ConfigDict(extra="forbid")

    backdrop: str | None = Field(default=None, validate_default=True)

    @field_validator("backdrop")
    @classmethod
    def validate_backdrop(cls, value: str | None, info: ValidationInfo) -> str | None:
        """Validate the streamed ``backdrop`` field against context-configured markers.

        Args:
            value: Raw backdrop marker string or ``None``.
            info: Pydantic validation info containing optional ``allowed_backdrops``.

        Returns:
            Validated backdrop marker string or ``None``.
        """
        return _validate_backdrop_from_context(value, info)


class NarrationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["Narration"]
    content: str = Field(description="Narration text.")


def _require_schema_fields(*field_names: str):
    """Ensure nullable fields with Python defaults stay required and ordered in JSON Schema.

    ``llama-server``'s JSON-schema-to-GBNF compiler emits ``required`` properties first
    and moves optional properties to the end (allowing the model to omit them).
    Marking ``backdrop`` and ``emotion`` as required in the exported schema guarantees
    ``backdrop`` is generated before ``contents`` and ``emotion`` is generated before
    ``content`` without omission (using ``null`` when no markers are configured).

    Args:
        *field_names: Property names to enforce as required in the exported JSON Schema.

    Returns:
        Schema post-processing callback suitable for ``ConfigDict(json_schema_extra=...)``.
    """

    def _patch_schema(schema: dict[str, Any]) -> None:
        """Mutate the exported JSON Schema in place to require configured fields.

        Args:
            schema: Mutable JSON Schema dictionary generated by Pydantic.
        """
        properties = schema.get("properties", {})
        required_set = set(schema.get("required", [])) | set(field_names)
        schema["required"] = [name for name in properties if name in required_set]
        for name in field_names:
            if name in properties:
                properties[name].pop("default", None)

    return _patch_schema


class LLMDialogueOutput(BaseModel):
    """LLM-facing dialogue output schema without engine-injected background metadata."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra=_require_schema_fields("emotion"),
    )

    kind: Literal["Dialogue"]
    speaker_name: str = Field(description="Speaking character's name.")
    speaker_id: AllowedId = Field(description="Speaking character's ID (allowed IDs only).")
    emotion: str | None = Field(
        default=None,
        description=(
            "Speaker's expression/emotion visual marker from this speaker's allowed list, "
            "or null if none are configured."
        ),
    )
    content: str = Field(description="Spoken dialogue text.")

    @model_validator(mode="after")
    def validate_speaker_name_matches_id(self, info: ValidationInfo) -> Self:
        """Verify ``speaker_name`` matches ``speaker_id`` and ``emotion`` is in this speaker's allowed markers.

        Args:
            info: Pydantic validation info containing ``allowed_character_names``
                and ``allowed_character_emotions``.

        Returns:
            The validated dialogue output instance.
        """
        _validate_character_name_matches_id(
            self.speaker_id,
            self.speaker_name,
            info,
            id_field="speaker_id",
            name_field="speaker_name",
            extra_hint="Use Narration for speakers not in the allowed list.",
        )
        allowed_character_emotions = _extract_allowed_character_emotions(info)
        allowed_emotions = (
            allowed_character_emotions.get(self.speaker_id, [])
            if allowed_character_emotions is not None
            else None
        )
        self.emotion = _validate_marker_value(
            self.emotion,
            allowed_emotions,
            field_label=f"emotion for {self.speaker_name}(id:{self.speaker_id})",
        )
        return self


class DialogueOutput(LLMDialogueOutput):
    """Streamed dialogue item enriched with the speaker's active background identity."""

    speaker_background_id: int | None = None
    speaker_background_name: str | None = None


LLMStoryContentItem = Annotated[
    NarrationOutput | LLMDialogueOutput,
    Field(discriminator="kind"),
]

StoryContentItem = Annotated[
    NarrationOutput | DialogueOutput,
    Field(discriminator="kind"),
]


class StoryCreationResponse(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra=_require_schema_fields("backdrop"),
    )

    backdrop: str | None = Field(
        default=None,
        validate_default=True,
        description=(
            "Scene visual backdrop marker from the allowed backdrop list, "
            "or null if none are configured."
        ),
    )
    contents: list[LLMStoryContentItem] = Field(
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

    @field_validator("backdrop")
    @classmethod
    def validate_backdrop(cls, value: str | None, info: ValidationInfo) -> str | None:
        """Ensure ``backdrop`` matches one of the allowed backdrop markers (or ``None`` if unconfigured).

        Args:
            value: Raw backdrop marker string or ``None``.
            info: Pydantic validation info containing optional ``allowed_backdrops``.

        Returns:
            Validated backdrop marker string or ``None``.
        """
        return _validate_backdrop_from_context(value, info)

    @field_validator("event_summary")
    @classmethod
    def validate_event_summary_length(cls, value: str, info: ValidationInfo) -> str:
        """Ensure ``event_summary`` is non-empty and within the active length limit.

        Args:
            value: Raw ``event_summary`` text to validate.
            info: Pydantic validation info with optional per-language limits.

        Returns:
            Validated ``event_summary`` string.
        """
        max_length = _resolve_max_length(
            info,
            "max_turn_event_summary_length",
            MAX_TURN_EVENT_SUMMARY_LENGTH,
        )
        if len(value) == 0:
            raise ValueError("event_summary must not be empty.")
        if len(value) > max_length:
            raise ValueError(
                f"event_summary must be at most {max_length} characters; "
                f"received {len(value)}."
            )
        return value

    @field_validator("new_world_situation")
    @classmethod
    def validate_world_situation_length(cls, value: str, info: ValidationInfo) -> str:
        """Ensure ``new_world_situation`` fits within the active length limit.

        Args:
            value: Raw ``new_world_situation`` text to validate.
            info: Pydantic validation info with optional per-language limits.

        Returns:
            Validated ``new_world_situation`` string.
        """
        max_length = _resolve_max_length(
            info,
            "max_world_situation_length",
            MAX_WORLD_SITUATION_LENGTH,
        )
        if len(value) > max_length:
            raise ValueError(
                f"new_world_situation must be at most {max_length} characters; "
                f"received {len(value)}."
            )
        return value

    @field_validator("involved_character_ids")
    @classmethod
    def deduplicate_ids(cls, value: list[int]) -> list[int]:
        """Remove duplicate IDs while preserving first-seen order.

        Args:
            value: List of validated ``AllowedId`` integers.

        Returns:
            Deduplicated list of character IDs preserving first-seen order.
        """
        # Remove duplicates while preserving order after validating each AllowedId element
        return list(dict.fromkeys(value))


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
        """Verify that ``target_character_name`` matches the DB name mapped to ``target_character_id``.

        Args:
            info: Pydantic validation info containing ``allowed_character_names``.

        Returns:
            The validated :class:`OpinionAlter` instance.
        """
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
    def validate_opinion_length(cls, value: str, info: ValidationInfo) -> str:
        """Ensure ``new_opinion`` is non-empty and within the active length limit.

        Args:
            value: Raw ``new_opinion`` text to validate.
            info: Pydantic validation info with optional per-language limits.

        Returns:
            Validated ``new_opinion`` string.
        """
        # Validate length at the application level regardless of API JSON Schema maxLength support
        max_length = _resolve_max_length(
            info,
            "max_opinion_length",
            MAX_OPINION_LENGTH,
        )
        if len(value) == 0:
            raise ValueError("new_opinion must not be empty.")
        if len(value) > max_length:
            raise ValueError(
                f"new_opinion must be at most {max_length} characters; received {len(value)}."
            )
        return value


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
    def validate_memory_length(cls, value: str, info: ValidationInfo) -> str:
        """Ensure ``new_memory`` is non-empty and within the active length limit.

        Args:
            value: Raw ``new_memory`` text to validate.
            info: Pydantic validation info with optional per-language limits.

        Returns:
            Validated ``new_memory`` string.
        """
        max_length = _resolve_max_length(
            info,
            "max_memory_length",
            MAX_MEMORY_LENGTH,
        )
        if len(value) == 0:
            raise ValueError("new_memory must not be empty.")
        if len(value) > max_length:
            raise ValueError(
                f"new_memory must be at most {max_length} characters; "
                f"received {len(value)}."
            )
        return value

    @field_validator("new_status")
    @classmethod
    def validate_status_length(cls, value: str, info: ValidationInfo) -> str:
        """Ensure ``new_status`` fits within the active length limit.

        Args:
            value: Raw ``new_status`` text to validate.
            info: Pydantic validation info with optional per-language limits.

        Returns:
            Validated ``new_status`` string.
        """
        max_length = _resolve_max_length(
            info,
            "max_character_status_length",
            MAX_CHARACTER_STATUS_LENGTH,
        )
        if len(value) > max_length:
            raise ValueError(
                f"new_status must be at most {max_length} characters; "
                f"received {len(value)}."
            )
        return value

# ==========================================
# 3. model services
# ==========================================

class StreamQueueItemType(str, Enum):
    """Kinds of events delivered to consumers of the model output stream."""

    backdrop = "backdrop"
    content = "content"
    done = "done"
    error_retry = "error_retry"
    error_fail = "error_fail"


class StreamQueueItem(BaseModel):
    """Represent one backdrop, content, completion, or failure event in the output stream."""

    type: StreamQueueItemType
    content: StoryContentItem | BackdropOutput | SessionTurnRetrieve | None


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
    def validate_story_summary_length(cls, value: str, info: ValidationInfo) -> str:
        """Ensure ``new_summary`` is non-blank and within the story summary limit.

        Args:
            value: Raw story summary text to validate.
            info: Pydantic validation info with optional per-language limits.

        Returns:
            Validated story summary string.
        """
        max_length = _resolve_max_length(
            info,
            "max_story_summary_length",
            MAX_STORY_SUMMARY_BLOCK_LENGTH,
        )
        if not value.strip():
            raise ValueError("new_summary must not be empty.")
        if len(value) > max_length:
            raise ValueError(
                f"new_summary must be at most {max_length} characters; "
                f"received {len(value)}."
            )
        return value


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
    def validate_memory_summary_length(cls, value: str, info: ValidationInfo) -> str:
        """Ensure ``new_summary`` is non-blank and within the memory summary limit.

        Args:
            value: Raw character memory summary text to validate.
            info: Pydantic validation info with optional per-language limits.

        Returns:
            Validated character memory summary string.
        """
        max_length = _resolve_max_length(
            info,
            "max_memory_summary_length",
            MAX_MEMORY_SUMMARY_BLOCK_LENGTH,
        )
        if not value.strip():
            raise ValueError("new_summary must not be empty.")
        if len(value) > max_length:
            raise ValueError(
                f"new_summary must be at most {max_length} characters; "
                f"received {len(value)}."
            )
        return value


# ==========================================
# 5. Dynamic Background Transition
# ==========================================


class StayBackgroundDecision(BaseModel):
    """Decision indicating no background transition condition was satisfied."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["stay"]


class TransitionBackgroundDecision(BaseModel):
    """Decision selecting one outgoing target background whose condition was satisfied."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["transition"]
    target_background_name: str = Field(
        description=(
            "Exact name of the selected target background from the allowed transition candidates."
        )
    )
    target_background_id: int = Field(
        description=(
            "Exact ID of the selected target background from the allowed transition candidates."
        )
    )

    @model_validator(mode="after")
    def validate_target_background(self, info: ValidationInfo) -> Self:
        """Verify ``target_background_id`` is allowed and matches ``target_background_name``.

        Args:
            info: Pydantic validation info containing ``allowed_target_backgrounds``.

        Returns:
            The validated :class:`TransitionBackgroundDecision` instance.

        Raises:
            ValueError: If no transitions are allowed, ``target_background_id`` is not
                permitted, or ``target_background_name`` does not match the allowed target.
        """
        allowed_targets = _extract_allowed_target_backgrounds(info)
        if not allowed_targets:
            raise ValueError(
                "No background transitions are allowed. Return action='stay'."
            )

        allowed_pairs = _format_allowed_character_pairs(
            allowed_targets,
            set(allowed_targets.keys()),
        )
        if self.target_background_id not in allowed_targets:
            raise ValueError(
                f"Invalid target_background_id {self.target_background_id}. "
                f"Allowed target backgrounds: [{allowed_pairs}]."
            )

        expected_name = allowed_targets[self.target_background_id]
        if self.target_background_name != expected_name:
            raise ValueError(
                f"target_background_name {self.target_background_name!r} does not match "
                f"target_background_id {self.target_background_id} (expected {expected_name!r}). "
                f"Allowed target backgrounds: [{allowed_pairs}]."
            )
        return self


BackgroundTransitionDecision = Annotated[
    StayBackgroundDecision | TransitionBackgroundDecision,
    Field(discriminator="action"),
]


class BackgroundTransitionResponse(BaseModel):
    """Structured LLM decision on whether to stay in or transition from the active background."""

    model_config = ConfigDict(extra="forbid")

    decision: BackgroundTransitionDecision = Field(
        description=(
            "Choose action='stay' by default; choose action='transition' with exact "
            "target_background_name and target_background_id only when a candidate's "
            "condition is strictly satisfied."
        )
    )