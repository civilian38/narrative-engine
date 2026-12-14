"""Strongly-typed scenario pack specifications and validation helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from narrative_engine.config import (
    MAX_CHARACTER_STATUS_LENGTH,
    MAX_MEMORY_LENGTH,
    MAX_MEMORY_SUMMARY_BLOCK_LENGTH,
    MAX_OPINION_LENGTH,
    MAX_STORY_SUMMARY_BLOCK_LENGTH,
    MAX_TURN_EVENT_SUMMARY_LENGTH,
    MAX_WORLD_SITUATION_LENGTH,
)
from narrative_engine.prompts import PromptPack, resolve_prompt_pack


DialogueKindLiteral = Literal["Narration", "Dialogue"]


@dataclass(frozen=True)
class ScenarioDialogueSpec:
    """One narration or spoken dialogue entry in a pre-populated turn."""

    kind: DialogueKindLiteral
    content: str
    speaker_name: str | None = None


@dataclass(frozen=True)
class ScenarioCharacterSpec:
    """Character blueprint, post-turn status, and optional memory compaction."""

    name: str
    background_description: str
    initial_status: str
    current_status: str | None = None
    memory_cutoff_index: int = 0
    pre_cutoff_memory_summary: str | None = None


@dataclass(frozen=True)
class ScenarioTurnSpec:
    """Pre-populated prior turn with dialogues, summary, and character memories."""

    user_input: str
    event_summary: str
    dialogues: tuple[ScenarioDialogueSpec, ...]
    memories: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ScenarioPack:
    """Complete pre-populated narrative scenario pack for benchmarking."""

    pack_id: str
    title: str
    genre: str
    language: str
    world_description: str
    initial_situation: str
    current_situation: str | None
    user_note: str | None
    characters: tuple[ScenarioCharacterSpec, ...]
    opinions: dict[tuple[str, str], str]
    prior_turns: tuple[ScenarioTurnSpec, ...]
    test_user_inputs: tuple[str, ...]
    story_cutoff_index: int = 0
    pre_cutoff_story_summary: str | None = None
    template_description: str | None = None
    story_summary_trigger_ratio: float | None = None
    story_summary_target_ratio: float | None = None
    memory_summary_trigger_ratio: float | None = None
    memory_summary_target_ratio: float | None = None


def validate_scenario_pack(
    pack: ScenarioPack,
    *,
    prompt_pack: PromptPack | None = None,
) -> list[str]:
    """Validate all domain, referential, and length rules on a ScenarioPack.

    Returns a list of human-readable error strings (empty when valid).
    """
    errors: list[str] = []
    resolved_pack = (
        prompt_pack
        if prompt_pack is not None
        else resolve_prompt_pack(language=pack.language)
    )

    if not pack.pack_id.strip():
        errors.append("pack_id must not be empty.")
    if not (1 <= len(pack.title) <= 100):
        errors.append(f"{pack.pack_id}: title length {len(pack.title)} out of [1, 100].")

    situation_limit = min(MAX_WORLD_SITUATION_LENGTH, resolved_pack.max_world_situation_length)
    status_limit = min(MAX_CHARACTER_STATUS_LENGTH, resolved_pack.max_character_status_length)
    opinion_limit = min(MAX_OPINION_LENGTH, resolved_pack.max_opinion_length)
    summary_limit = min(MAX_TURN_EVENT_SUMMARY_LENGTH, resolved_pack.max_turn_event_summary_length)
    memory_limit = min(MAX_MEMORY_LENGTH, resolved_pack.max_memory_length)
    story_compaction_limit = min(
        MAX_STORY_SUMMARY_BLOCK_LENGTH, resolved_pack.max_story_summary_length
    )
    memory_compaction_limit = min(
        MAX_MEMORY_SUMMARY_BLOCK_LENGTH, resolved_pack.max_memory_summary_length
    )

    if len(pack.initial_situation) > situation_limit:
        errors.append(
            f"{pack.pack_id}: initial_situation length {len(pack.initial_situation)} > {situation_limit}."
        )
    if pack.current_situation is not None and len(pack.current_situation) > situation_limit:
        errors.append(
            f"{pack.pack_id}: current_situation length {len(pack.current_situation)} > {situation_limit}."
        )

    if pack.story_cutoff_index < 0 or pack.story_cutoff_index > len(pack.prior_turns):
        errors.append(
            f"{pack.pack_id}: story_cutoff_index={pack.story_cutoff_index} out of [0, {len(pack.prior_turns)}]."
        )
    if pack.story_cutoff_index > 0 and not (pack.pre_cutoff_story_summary or "").strip():
        errors.append(
            f"{pack.pack_id}: pre_cutoff_story_summary is required when story_cutoff_index > 0."
        )
    if (
        pack.pre_cutoff_story_summary is not None
        and len(pack.pre_cutoff_story_summary) > story_compaction_limit
    ):
        errors.append(
            f"{pack.pack_id}: pre_cutoff_story_summary length "
            f"{len(pack.pre_cutoff_story_summary)} > {story_compaction_limit}."
        )

    character_names: list[str] = []
    seen_names: set[str] = set()
    for char in pack.characters:
        if not (1 <= len(char.name) <= 100):
            errors.append(f"{pack.pack_id}: character name {char.name!r} invalid length.")
        if char.name in seen_names:
            errors.append(f"{pack.pack_id}: duplicate character name {char.name!r}.")
        seen_names.add(char.name)
        character_names.append(char.name)

        if len(char.initial_status) > status_limit:
            errors.append(
                f"{pack.pack_id}/{char.name}: initial_status length {len(char.initial_status)} > {status_limit}."
            )
        if char.current_status is not None and len(char.current_status) > status_limit:
            errors.append(
                f"{pack.pack_id}/{char.name}: current_status length {len(char.current_status)} > {status_limit}."
            )
        if char.memory_cutoff_index < 0 or char.memory_cutoff_index > len(pack.prior_turns):
            errors.append(
                f"{pack.pack_id}/{char.name}: memory_cutoff_index={char.memory_cutoff_index} invalid."
            )
        if char.memory_cutoff_index > 0 and not (char.pre_cutoff_memory_summary or "").strip():
            errors.append(
                f"{pack.pack_id}/{char.name}: pre_cutoff_memory_summary required when memory_cutoff_index > 0."
            )
        if (
            char.pre_cutoff_memory_summary is not None
            and len(char.pre_cutoff_memory_summary) > memory_compaction_limit
        ):
            errors.append(
                f"{pack.pack_id}/{char.name}: pre_cutoff_memory_summary length "
                f"{len(char.pre_cutoff_memory_summary)} > {memory_compaction_limit}."
            )

    # Check pairwise opinions completeness and length
    expected_pairs = {
        (src, dst)
        for src in character_names
        for dst in character_names
        if src != dst
    }
    actual_pairs = set(pack.opinions.keys())
    missing_pairs = sorted(expected_pairs - actual_pairs)
    extra_pairs = sorted(actual_pairs - expected_pairs)
    if missing_pairs:
        errors.append(
            f"{pack.pack_id}: missing {len(missing_pairs)} pairwise opinions, e.g. {missing_pairs[:5]}."
        )
    if extra_pairs:
        errors.append(
            f"{pack.pack_id}: unexpected opinion pairs {extra_pairs[:5]}."
        )
    for (src, dst), opinion in pack.opinions.items():
        if not opinion.strip():
            errors.append(f"{pack.pack_id}: empty opinion for ({src!r}, {dst!r}).")
        elif len(opinion) > opinion_limit:
            errors.append(
                f"{pack.pack_id}: opinion ({src!r}->{dst!r}) length {len(opinion)} > {opinion_limit}."
            )

    # Check prior turns
    if len(pack.prior_turns) == 0:
        errors.append(f"{pack.pack_id}: prior_turns must not be empty.")
    for idx, turn in enumerate(pack.prior_turns):
        if not turn.event_summary.strip():
            errors.append(f"{pack.pack_id}: turn {idx} has empty event_summary.")
        elif len(turn.event_summary) > summary_limit:
            errors.append(
                f"{pack.pack_id}: turn {idx} event_summary length {len(turn.event_summary)} > {summary_limit}."
            )
        if not turn.dialogues:
            errors.append(f"{pack.pack_id}: turn {idx} has no dialogues.")
        for pos, dlg in enumerate(turn.dialogues):
            if dlg.kind == "Dialogue":
                if dlg.speaker_name not in seen_names:
                    errors.append(
                        f"{pack.pack_id}: turn {idx} dialogue {pos} references unknown speaker {dlg.speaker_name!r}."
                    )
            elif dlg.kind == "Narration":
                if dlg.speaker_name is not None:
                    errors.append(
                        f"{pack.pack_id}: turn {idx} narration {pos} must have speaker_name=None."
                    )
            else:
                errors.append(f"{pack.pack_id}: turn {idx} dialogue {pos} has invalid kind {dlg.kind!r}.")

        for char_name, memory_text in turn.memories.items():
            if char_name not in seen_names:
                errors.append(
                    f"{pack.pack_id}: turn {idx} memory references unknown character {char_name!r}."
                )
            if not memory_text.strip():
                errors.append(f"{pack.pack_id}: turn {idx} empty memory for {char_name!r}.")
            elif len(memory_text) > memory_limit:
                errors.append(
                    f"{pack.pack_id}: turn {idx} memory for {char_name!r} length "
                    f"{len(memory_text)} > {memory_limit}."
                )

    if not (2 <= len(pack.test_user_inputs) <= 4):
        errors.append(
            f"{pack.pack_id}: test_user_inputs count {len(pack.test_user_inputs)} not in [2, 4]."
        )
    for idx, text in enumerate(pack.test_user_inputs):
        if not text.strip():
            errors.append(f"{pack.pack_id}: test_user_inputs[{idx}] is empty.")

    for field_name in (
        "story_summary_trigger_ratio",
        "story_summary_target_ratio",
        "memory_summary_trigger_ratio",
        "memory_summary_target_ratio",
    ):
        val = getattr(pack, field_name)
        if val is not None and not (0.0 < val <= 1.0):
            errors.append(f"{pack.pack_id}: {field_name}={val} must be in (0.0, 1.0].")
    if (
        pack.story_summary_trigger_ratio is not None
        and pack.story_summary_target_ratio is not None
        and pack.story_summary_target_ratio > pack.story_summary_trigger_ratio
    ):
        errors.append(
            f"{pack.pack_id}: story_summary_target_ratio must be <= story_summary_trigger_ratio."
        )
    if (
        pack.memory_summary_trigger_ratio is not None
        and pack.memory_summary_target_ratio is not None
        and pack.memory_summary_target_ratio > pack.memory_summary_trigger_ratio
    ):
        errors.append(
            f"{pack.pack_id}: memory_summary_target_ratio must be <= memory_summary_trigger_ratio."
        )

    return errors
