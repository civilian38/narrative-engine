"""Dynamic Pydantic LLM output schema factories constrained to runtime allowed IDs."""

from enum import IntEnum
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    create_model,
)

from narrative_engine.config import (
    MAX_CHARACTER_STATUS_LENGTH,
    MAX_OPINION_LENGTH,
    MAX_WORLD_SITUATION_LENGTH,
)
from narrative_engine.exceptions import InvalidOperationError


class NarrationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["Narration"]
    content: str = Field(description="Narration text.")


def get_dialogue_output_model(
    allowed_ids: list[int],
) -> type[BaseModel]:
    """Build a dynamic ``DialogueOutput`` model constrained to ``allowed_ids``.

    Args:
        allowed_ids: Non-empty list of unique permitted speaker character IDs.

    Returns:
        Dynamically constructed Pydantic ``BaseModel`` subclass for dialogue items.

    Raises:
        InvalidOperationError: If ``allowed_ids`` is empty or contains duplicates.
    """
    if not allowed_ids:
        raise InvalidOperationError(
            "At least one allowed speaker ID is required to build the dialogue response model."
        )

    allowed_id_set = set(allowed_ids)
    if len(allowed_ids) != len(allowed_id_set):
        raise InvalidOperationError(
            "allowed_ids must not contain duplicate IDs."
        )

    speaker_id_enum = IntEnum(
        "SpeakerIDEnum",
        {f"ID_{item}": item for item in allowed_ids},
    )

    SpeakerID = Annotated[
        speaker_id_enum,
        AfterValidator(lambda x: x.value),
        PlainSerializer(int, return_type=int, when_used="json"),
    ]

    return create_model(
        "DialogueOutput",
        __config__=ConfigDict(extra="forbid"),
        kind=(Literal["Dialogue"], ...),
        speaker_name=(str, Field(description="Speaking character's name.")),
        speaker_id=(
            SpeakerID,
            Field(description=f"Speaking character's ID (allowed: {sorted(allowed_id_set)})."),
        ),
        content=(str, Field(description="Spoken dialogue text.")),
    )


def get_dialogue_output_item(allowed_ids: list[int]):
    """Build a union type of ``NarrationOutput`` and a dynamic ``DialogueOutput``.

    Args:
        allowed_ids: Non-empty list of unique permitted speaker character IDs.

    Returns:
        Union type annotation combining :class:`NarrationOutput` and the dynamic dialogue model.
    """
    dialogue_output = get_dialogue_output_model(allowed_ids)
    return NarrationOutput | dialogue_output


def get_story_creation_response_model(
    allowed_ids: list[int],
) -> type[BaseModel]:
    """Build a dynamic story creation response model constrained to ``allowed_ids``.

    Args:
        allowed_ids: Non-empty list of unique permitted speaker character IDs.

    Returns:
        Dynamically constructed Pydantic ``BaseModel`` subclass for story creation responses.
    """
    dialogue_output_item = get_dialogue_output_item(allowed_ids)

    return create_model(
        "DialogueList",
        __config__=ConfigDict(extra="forbid"),
        contents=(
            list[dialogue_output_item],
            Field(
                description="Ordered narration and dialogue items (use Narration for non-allowed speakers)."
            ),
        ),
        new_world_situation=(
            str,
            Field(
                max_length=MAX_WORLD_SITUATION_LENGTH,
                description=f"World state after this turn for the next turn (max {MAX_WORLD_SITUATION_LENGTH} chars).",
            ),
        ),
    )


def get_opinion_alter_model(
    allowed_ids: list[int],
) -> type[BaseModel]:
    """Build a dynamic ``OpinionAlter`` model constrained to ``allowed_ids``.

    Args:
        allowed_ids: Non-empty list of unique permitted target character IDs.

    Returns:
        Dynamically constructed Pydantic ``BaseModel`` subclass for opinion changes.

    Raises:
        InvalidOperationError: If ``allowed_ids`` is empty or contains duplicates.
    """
    if not allowed_ids:
        raise InvalidOperationError(
            "At least one allowed target character ID is required to build the opinion response model."
        )

    if len(allowed_ids) != len(set(allowed_ids)):
        raise InvalidOperationError(
            "The allowed target character ID list must not contain duplicate IDs."
        )

    allowed_id_set = set(allowed_ids)
    target_id_enum = IntEnum(
        "TargetIDEnum",
        {f"ID_{item}": item for item in allowed_ids},
    )

    TargetID = Annotated[
        target_id_enum,
        AfterValidator(lambda x: x.value),
        PlainSerializer(int, return_type=int, when_used="json"),
    ]

    return create_model(
        "OpinionAlter",
        __config__=ConfigDict(extra="forbid"),
        target_character_name=(
            str,
            Field(description="Target character's name."),
        ),
        target_character_id=(
            TargetID,
            Field(description=f"Target character's ID (allowed: {sorted(allowed_id_set)})."),
        ),
        new_opinion=(
            str,
            Field(
                min_length=1,
                max_length=MAX_OPINION_LENGTH,
                description=f"Updated opinion toward the target character (1-{MAX_OPINION_LENGTH} chars).",
            ),
        ),
    )


def get_opinion_alter_list_model(
    allowed_ids: list[int],
) -> type[BaseModel]:
    """Build a dynamic ``OpinionAlterList`` wrapper constrained to ``allowed_ids``.

    Args:
        allowed_ids: Non-empty list of unique permitted target character IDs.

    Returns:
        Dynamically constructed Pydantic ``BaseModel`` subclass wrapping opinion changes.
    """
    opinion_alter_item = get_opinion_alter_model(allowed_ids)

    return create_model(
        "OpinionAlterList",
        __config__=ConfigDict(extra="forbid"),
        alter_data=(
            list[opinion_alter_item],
            Field(description="Changed opinions toward other characters."),
        ),
    )


def get_character_change_response_model(
    allowed_ids: list[int],
) -> type[BaseModel]:
    """Build a dynamic character-change response model constrained to ``allowed_ids``.

    Args:
        allowed_ids: Non-empty list of unique permitted target character IDs.

    Returns:
        Dynamically constructed Pydantic ``BaseModel`` subclass for character-change responses.
    """
    opinion_alter_list = get_opinion_alter_list_model(
        allowed_ids
    )

    return create_model(
        "CharacterChange",
        __config__=ConfigDict(extra="forbid"),
        new_status=(
            str,
            Field(
                max_length=MAX_CHARACTER_STATUS_LENGTH,
                description=(
                    f"Post-turn state directing next-turn mood, tone, and behavior "
                    f"(max {MAX_CHARACTER_STATUS_LENGTH} chars)."
                ),
            ),
        ),
        opinion_alter=(
            opinion_alter_list,
            Field(description="Only opinions that changed this turn; empty list if unchanged."),
        ),
    )
