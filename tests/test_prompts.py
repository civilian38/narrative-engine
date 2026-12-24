import asyncio
from dataclasses import replace
import json
import re

import pytest

from narrative_engine.config import (
    CHARACTER_MIN_VERBATIM_MEMORIES,
    CHARACTER_UPDATE_MAX_TOKENS_CAP,
    CONTEXT_SAFETY_MARGIN_MIN_TOKENS,
    CONTEXT_SAFETY_MARGIN_RATIO,
    DEFAULT_LANGUAGE,
    MAX_CHARACTER_STATUS_LENGTH,
    MAX_MEMORY_LENGTH,
    MAX_MEMORY_SUMMARY_BLOCK_LENGTH,
    MAX_OPINION_LENGTH,
    MAX_STORY_SUMMARY_BLOCK_LENGTH,
    MAX_TOKENS,
    MAX_TURN_EVENT_SUMMARY_LENGTH,
    MAX_WORLD_SITUATION_LENGTH,
    N_CTX,
    PROJECTED_CHARACTER_NEXT_TURN_TOKENS,
    PROJECTED_STORY_USER_INPUT_TOKENS,
    RECENT_FULL_TURNS_COUNT,
    STORY_MIN_VERBATIM_TURNS,
    SUMMARY_TARGET_CONTEXT_RATIO,
)
from narrative_engine.domain.models import (
    DialogueType,
    SessionCharacter,
    SessionCharacterMemory,
    SessionCharacterOpinion,
    SessionDialogue,
    SessionNarrative,
    SessionTurn,
)
from narrative_engine.domain.schemas.llm_io import (
    CharacterUpdateResponse,
    StoryCreationResponse,
    StreamQueueItemType,
)
from narrative_engine.engine import NarrativeEngine
from narrative_engine.exceptions import (
    ConfigurationError,
    InvalidOperationError,
    ResourceNotFoundError,
)
from narrative_engine.prompts import (
    CharacterMemorySummaryInput,
    DialogueInput,
    EN_PROMPT_PACK,
    KO_PROMPT_PACK,
    PromptBuilder,
    PromptPack,
    StorySummaryInput,
    TurnInput,
    TurnMemoryPairInput,
    list_supported_languages,
)
from narrative_engine.services.llm_service import LLMService
from tests._fake_llm import (
    attach_fake_llm,
    make_completion,
    make_stream,
    patch_llama_server,
)


def _build_engine(tmp_path, monkeypatch, **kwargs) -> NarrativeEngine:
    patch_llama_server(monkeypatch)
    monkeypatch.setattr(
        "narrative_engine.engine.resolve_model_path",
        lambda **_: str(tmp_path / "test-model.gguf"),
    )
    return NarrativeEngine(
        db_path=str(tmp_path / "test_narrative.db"),
        repo_id="test/model",
        **kwargs,
    )


def _create_engine(tmp_path, monkeypatch, **kwargs) -> NarrativeEngine:
    engine = _build_engine(tmp_path, monkeypatch, **kwargs)
    asyncio.run(engine.initialize())
    return engine


def _seed_two_character_session(engine: NarrativeEngine):
    template = engine.create_template_narrative_with_background(
        "Mist Harbor",
        "A foggy northern port city.",
        "The lighthouse has been dark for three days.",
    )
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(
        story.id,
        "Alice",
        "A cautious cartographer.",
        "Anxious and speaking in clipped sentences while guarding the brass key.",
    )
    bob = engine.create_session_character(
        story.id,
        "Bob",
        "A royal harbor guard.",
        "Calm on the surface, secretly watching for smugglers.",
    )
    engine.create_session_character_opinion(story.id, alice.id, bob.id, "Cautious trust")
    engine.create_session_character_opinion(story.id, bob.id, alice.id, "Too reckless")
    turn = engine.create_session_turn(story.id, "Check the harbor", [])
    engine.create_session_dialogue(
        turn.id,
        "The fog thickened around the pier.",
        0,
        DialogueType.Narration,
    )
    engine.create_session_character_memory(
        alice.id,
        turn.id,
        "Alice found wet footprints near the lighthouse steps.",
    )
    engine.create_session_character_memory(
        bob.id,
        turn.id,
        "Bob spotted an unmarked ship slipping past the breakwater.",
    )
    return story, alice, bob


def test_narrative_engine_defaults_to_english_prompt_pack(engine):
    assert DEFAULT_LANGUAGE == "en"
    assert list_supported_languages() == ("en", "ko")
    assert engine.language == "en"
    assert engine.prompt_pack is EN_PROMPT_PACK
    assert engine.local_model_service.prompt_pack is EN_PROMPT_PACK
    assert engine.local_model_service.llm_service.prompt_pack is EN_PROMPT_PACK


@pytest.mark.parametrize(
    ("language_input", "expected_pack"),
    [
        ("en", EN_PROMPT_PACK),
        ("EN-US", EN_PROMPT_PACK),
        ("en_GB", EN_PROMPT_PACK),
        ("ko", KO_PROMPT_PACK),
        ("ko-KR", KO_PROMPT_PACK),
    ],
)
def test_narrative_engine_resolves_supported_language_codes(
    tmp_path,
    monkeypatch,
    language_input,
    expected_pack,
):
    engine = _create_engine(tmp_path, monkeypatch, language=language_input)
    try:
        assert engine.language == expected_pack.language
        assert engine.prompt_pack is expected_pack
        assert engine.local_model_service.llm_service.prompt_pack is expected_pack
    finally:
        asyncio.run(engine.close())


def test_narrative_engine_rejects_unsupported_language_before_model_resolution(
    tmp_path,
    monkeypatch,
):
    resolve_called = False

    def fail_if_called(**kwargs):
        nonlocal resolve_called
        resolve_called = True
        raise AssertionError("resolve_model_path should not run for invalid language")

    monkeypatch.setattr(
        "narrative_engine.engine.resolve_model_path",
        fail_if_called,
    )

    with pytest.raises(ConfigurationError, match="Unsupported language"):
        NarrativeEngine(
            db_path=str(tmp_path / "unused.db"),
            repo_id="test/model",
            language="fr",
        )

    assert not resolve_called


def test_narrative_engine_accepts_custom_prompt_pack_and_rejects_invalid_pack(
    tmp_path,
    monkeypatch,
):
    custom_pack = replace(
        EN_PROMPT_PACK,
        language="custom-en",
        story_intro="CUSTOM STORY INTRO",
    )
    engine = _create_engine(
        tmp_path,
        monkeypatch,
        language="ko",
        prompt_pack=custom_pack,
    )
    try:
        assert engine.language == "custom-en"
        assert engine.prompt_pack is custom_pack
        story, _, _ = _seed_two_character_session(engine)
        prompt = engine.local_model_service.llm_service.create_story_prompt(
            story.id,
            "Open the door.",
        )
        assert isinstance(prompt, str)
        assert prompt.startswith("CUSTOM STORY INTRO")
    finally:
        asyncio.run(engine.close())

    with pytest.raises(ConfigurationError, match="PromptPack"):
        NarrativeEngine(
            db_path=str(tmp_path / "bad_pack.db"),
            repo_id="test/model",
            prompt_pack="not-a-pack",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("language", "expected_snippets"),
    [
        (
            "en",
            [
                "===World [Mist Harbor]===",
                "===Characters' Current States===",
                "===Previous Story===",
                "===User Input===",
                "speech tone",
                "event_summary",
                str(EN_PROMPT_PACK.max_turn_event_summary_length),
                str(EN_PROMPT_PACK.max_world_situation_length),
                "Allowed IDs:",
            ],
        ),
        (
            "ko",
            [
                "===세계관 [Mist Harbor] 정보===",
                "===등장인물 현재 상태===",
                "===이전 이야기===",
                "===사용자 입력===",
                "말투",
                "event_summary",
                str(KO_PROMPT_PACK.max_turn_event_summary_length),
                str(KO_PROMPT_PACK.max_world_situation_length),
                "사용할 수 있는 ID 목록:",
            ],
        ),
    ],
)
def test_story_prompt_localized_with_guidance_and_limits(
    engine,
    language,
    expected_snippets,
):
    story, alice, bob = _seed_two_character_session(engine)
    service = LLMService(engine.database, language=language)

    allowed_ids, prompt = service.create_story_prompt(
        story.id,
        "Alice tries the brass key.",
        return_allowed_ids=True,
    )

    assert allowed_ids == [alice.id, bob.id]
    for snippet in expected_snippets:
        assert snippet in prompt
    # Story creation relies on character status/opinions and must omit raw character memories.
    assert service.prompt_pack.memories_header not in prompt
    assert "Alice found wet footprints near the lighthouse steps." not in prompt
    assert "Bob spotted an unmarked ship slipping past the breakwater." not in prompt
    assert "The fog thickened around the pier." in prompt
    if language == "en":
        assert re.search(r"[\uAC00-\uD7A3]", prompt) is None


def test_story_prompt_omits_memories_header_when_characters_have_no_memories(engine):
    template = engine.create_template_narrative_with_background("World", "Desc", "Start")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Scout", "Calm")
    bob = engine.create_session_character(story.id, "Bob", "Guard", "Calm")
    engine.create_session_character_opinion(story.id, alice.id, bob.id, "Trust")
    engine.create_session_character_opinion(story.id, bob.id, alice.id, "Respect")

    service = LLMService(engine.database, language="en")
    prompt = service.create_story_prompt(story.id, "Look around.")
    assert service.prompt_pack.memories_header not in prompt


@pytest.mark.parametrize("language", ["en", "ko"])
def test_character_update_prompt_orders_shared_context_before_character_data(
    engine,
    language,
):
    story, alice, bob = _seed_two_character_session(engine)
    service = LLMService(engine.database, language=language)
    pack = service.prompt_pack

    story_result = StoryCreationResponse.model_validate(
        {
            "contents": [
                {"kind": "Narration", "content": "The rusted lock clicks open."},
                {
                    "kind": "Dialogue",
                    "speaker_name": "Alice",
                    "speaker_id": alice.id,
                    "content": "Someone was here recently.",
                },
            ],
            "event_summary": "The rusted lighthouse lock opened and Alice remarked that someone had been there recently.",
            "new_world_situation": "The lighthouse door is now unlocked.",
            "involved_character_ids": [alice.id, bob.id],
        },
        context={"allowed_ids": {alice.id, bob.id}},
    )

    alice_allowed, alice_prompt = service.create_character_update_prompt(
        alice.id,
        story_result,
        return_allowed_ids=True,
    )
    bob_allowed, bob_prompt = service.create_character_update_prompt(
        bob.id,
        story_result,
        return_allowed_ids=True,
    )

    assert alice_allowed == [bob.id]
    assert bob_allowed == [alice.id]

    # Shared context must appear strictly before the target character section.
    world_pos = alice_prompt.index("Mist Harbor")
    history_pos = alice_prompt.index(pack.character_update_history_header)
    current_turn_pos = alice_prompt.index(pack.character_update_current_turn_header)
    target_pos = alice_prompt.index(pack.character_update_target_header)
    allowed_ids_pos = alice_prompt.index(pack.allowed_ids_label)

    assert world_pos < history_pos < current_turn_pos < target_pos < allowed_ids_pos

    # Everything up to the target character header must be an identical prefix
    # across characters in the same turn (enabling KV-cache prefix reuse).
    alice_shared_prefix = alice_prompt[:target_pos]
    bob_shared_prefix = bob_prompt[: bob_prompt.index(pack.character_update_target_header)]
    assert alice_shared_prefix == bob_shared_prefix

    # Verify per-language length limits and perspective isolation.
    for limit in (
        pack.max_character_status_length,
        pack.max_memory_length,
        pack.max_opinion_length,
    ):
        assert str(limit) in alice_prompt

    assert "Cautious trust" in alice_prompt
    assert "wet footprints" in alice_prompt
    assert "Too reckless" not in alice_prompt
    assert "unmarked ship" not in alice_prompt
    assert alice_prompt.index(pack.memories_header) > target_pos
    assert (
        alice_prompt.index(pack.character_background_label, target_pos)
        < alice_prompt.index(pack.memories_header, target_pos)
        < alice_prompt.index(pack.character_status_label, target_pos)
        < alice_prompt.index(pack.opinions_to_others_header, target_pos)
    )
    assert bob_prompt.index(pack.memories_header) > bob_prompt.index(
        pack.character_update_target_header
    )
    assert "unmarked ship" in bob_prompt
    assert "wet footprints" not in bob_prompt


@pytest.mark.parametrize("language", ["en", "ko"])
def test_prompts_compress_older_turns_to_event_summary_and_keep_recent_two_full(
    engine,
    language,
):
    assert RECENT_FULL_TURNS_COUNT == 2

    template = engine.create_template_narrative_with_background("Mist Harbor", "Foggy port.", "Dark night.")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Cartographer", "Alert")
    bob = engine.create_session_character(story.id, "Bob", "Guard", "Watchful")
    engine.create_session_character_opinion(story.id, alice.id, bob.id, "Cautious")
    engine.create_session_character_opinion(story.id, bob.id, alice.id, "Skeptical")

    for i in range(4):
        turn = engine.create_session_turn(
            story.id,
            f"User action {i}",
            [],
            event_summary=f"Objective event summary for turn {i}.",
        )
        engine.create_session_dialogue(
            turn.id,
            f"Verbatim line from turn {i}.",
            0,
            DialogueType.Narration,
        )

    service = LLMService(engine.database, language=language)
    pack = service.prompt_pack

    story_prompt = service.create_story_prompt(story.id, "Next move")
    assert pack.earlier_events_summary_header not in story_prompt
    assert pack.recent_turns_header not in story_prompt
    # Story creation renders all persisted turns verbatim without event_summary compression.
    for i in range(4):
        assert f"Verbatim line from turn {i}." in story_prompt
        assert f"Objective event summary for turn {i}." not in story_prompt

    story_result = StoryCreationResponse.model_validate(
        {
            "contents": [{"kind": "Narration", "content": "Current turn 4 narration."}],
            "event_summary": "Objective event summary for turn 4.",
            "new_world_situation": "Updated situation.",
            "involved_character_ids": [alice.id, bob.id],
        },
        context={"allowed_ids": {alice.id, bob.id}},
    )
    alice_prompt = service.create_character_update_prompt(alice.id, story_result)
    bob_prompt = service.create_character_update_prompt(bob.id, story_result)

    assert pack.earlier_events_summary_header in alice_prompt
    assert pack.recent_turns_header in alice_prompt
    assert (
        alice_prompt.index(pack.earlier_events_summary_header)
        < alice_prompt.index(pack.recent_turns_header)
    )
    # Turns 0 and 1 are older than recent 2 -> objective summaries only
    assert "Turn 0: Objective event summary for turn 0." in alice_prompt
    assert "Turn 1: Objective event summary for turn 1." in alice_prompt
    assert "Verbatim line from turn 0." not in alice_prompt
    assert "Verbatim line from turn 1." not in alice_prompt
    # Turns 2 and 3 are the most recent 2 -> verbatim dialogue kept
    assert "Verbatim line from turn 2." in alice_prompt
    assert "Verbatim line from turn 3." in alice_prompt
    assert "Objective event summary for turn 2." not in alice_prompt
    assert "Objective event summary for turn 3." not in alice_prompt
    assert "Current turn 4 narration." in alice_prompt

    target_pos = alice_prompt.index(pack.character_update_target_header)
    assert alice_prompt[:target_pos] == bob_prompt[: bob_prompt.index(pack.character_update_target_header)]


def test_older_turn_without_event_summary_falls_back_to_full_turn(engine):
    template = engine.create_template_narrative_with_background("Mist Harbor", "Foggy port.", "Dark night.")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Cartographer", "Alert")
    bob = engine.create_session_character(story.id, "Bob", "Guard", "Watchful")
    engine.create_session_character_opinion(story.id, alice.id, bob.id, "Cautious")
    engine.create_session_character_opinion(story.id, bob.id, alice.id, "Skeptical")

    # Turn 0 has empty event_summary (legacy row); turns 1 and 2 are recent.
    t0 = engine.create_session_turn(story.id, "Old action", [], event_summary="")
    engine.create_session_dialogue(t0.id, "Legacy turn 0 verbatim text.", 0, DialogueType.Narration)
    t1 = engine.create_session_turn(story.id, "Action 1", [], event_summary="Summary 1.")
    engine.create_session_dialogue(t1.id, "Turn 1 verbatim text.", 0, DialogueType.Narration)
    t2 = engine.create_session_turn(story.id, "Action 2", [], event_summary="Summary 2.")
    engine.create_session_dialogue(t2.id, "Turn 2 verbatim text.", 0, DialogueType.Narration)

    story_result = StoryCreationResponse.model_validate(
        {
            "contents": [{"kind": "Narration", "content": "Current turn 3 narration."}],
            "event_summary": "Summary 3.",
            "new_world_situation": "Updated situation.",
            "involved_character_ids": [alice.id, bob.id],
        },
        context={"allowed_ids": {alice.id, bob.id}},
    )
    prompt = LLMService(engine.database, language="en").create_character_update_prompt(
        alice.id, story_result
    )
    assert "Legacy turn 0 verbatim text." in prompt
    assert "Turn 1 verbatim text." in prompt
    assert "Turn 2 verbatim text." in prompt


def test_character_update_prompt_raises_when_required_opinion_missing(engine):
    template = engine.create_template_narrative_with_background("World", "Desc", "Start")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Scout", "Calm")
    engine.create_session_character(story.id, "Bob", "Guard", "Calm")

    service = LLMService(engine.database, language="en")
    with pytest.raises(InvalidOperationError, match="missing one or more opinions"):
        service.create_story_prompt(story.id, "Go forward.")

    story_result = StoryCreationResponse.model_validate(
        {
            "contents": [{"kind": "Narration", "content": "Rain begins."}],
            "event_summary": "Rain began falling.",
            "new_world_situation": "It is raining.",
            "involved_character_ids": [alice.id],
        },
        context={"allowed_ids": {alice.id}},
    )
    with pytest.raises(InvalidOperationError, match="missing one or more opinions"):
        service.create_character_update_prompt(alice.id, story_result)


def test_korean_retry_feedback_used_during_validation_retry(tmp_path, monkeypatch):
    async def run():
        async with _build_engine(tmp_path, monkeypatch, language="ko") as engine:
            await engine.initialize()
            story, alice, bob = _seed_two_character_session(engine)
            captured_prompts: list[str] = []

            class RetryFakeServer:
                def __init__(self):
                    self.story_calls = 0

                def count_tokens(self, text: str) -> int:
                    return len(text.encode("utf-8"))

                async def create(self, **kwargs):
                    captured_prompts.append(kwargs["messages"][0]["content"])
                    if kwargs.get("stream"):
                        self.story_calls += 1
                        if self.story_calls == 1:
                            # Trigger validation error via invalid speaker_id
                            payload = json.dumps(
                                {
                                    "contents": [
                                        {
                                            "kind": "Dialogue",
                                            "speaker_name": "Unknown",
                                            "speaker_id": 99999,
                                            "content": "Invalid speaker",
                                        }
                                    ],
                                    "event_summary": "Invalid speaker spoke.",
                                    "new_world_situation": "Updated",
                                    "involved_character_ids": [alice.id],
                                }
                            )
                        else:
                            payload = json.dumps(
                                {
                                    "contents": [
                                        {"kind": "Narration", "content": "문이 열렸다."}
                                    ],
                                    "event_summary": "등대 문이 열렸다.",
                                    "new_world_situation": "등대 문이 열렸다.",
                                    "involved_character_ids": [alice.id],
                                }
                            )
                        return make_stream([payload])

                    character_payload = json.dumps(
                        {
                            "new_status": "긴장한 채 안으로 들어선다.",
                            "new_memory": "등대 문이 열리는 순간을 지켜봤다.",
                            "opinion_alter": {"alter_data": []},
                        }
                    )
                    return make_completion(character_payload)

            fake_server = RetryFakeServer()
            attach_fake_llm(
                engine.local_model_service,
                create=fake_server.create,
                count_tokens=fake_server.count_tokens,
            )

            events = [
                event
                async for event in engine.stream_story_creation(
                    story.id,
                    "등대 문을 연다.",
                )
            ]
            assert any(e.type == StreamQueueItemType.error_retry for e in events)
            assert events[-1].type == StreamQueueItemType.done
            # Second story call must include Korean retry feedback.
            assert "이전 JSON 응답이 스키마 검증에 실패했다." in captured_prompts[1]

    asyncio.run(run())


def test_orm_models_removed_legacy_prompt_methods():
    for model_cls in (
        SessionNarrative,
        SessionCharacter,
        SessionCharacterMemory,
        SessionCharacterOpinion,
        SessionTurn,
        SessionDialogue,
    ):
        assert not hasattr(model_cls, "to_prompt_text")
    assert not hasattr(SessionNarrative, "get_character_name_id_pairs")
    assert not hasattr(SessionCharacter, "name_id_text")
    assert not hasattr(SessionCharacterOpinion, "opinion_to_someone_prompt_text")
    assert not hasattr(SessionCharacterOpinion, "opinion_from_someone_prompt_text")


def test_default_context_and_max_tokens_config(tmp_path, monkeypatch):
    assert N_CTX == 32768
    assert MAX_TOKENS == 4096

    patch_llama_server(monkeypatch)
    monkeypatch.setattr(
        "narrative_engine.engine.resolve_model_path",
        lambda **_: str(tmp_path / "test-model.gguf"),
    )
    engine = NarrativeEngine(
        db_path=str(tmp_path / "defaults.db"),
        repo_id="test/model",
    )
    try:
        assert engine.local_model_service.n_ctx == 32768
        assert engine.local_model_service.max_tokens == 4096
    finally:
        asyncio.run(engine.close())


@pytest.mark.parametrize("language", ["en", "ko"])
def test_user_note_included_in_story_and_character_update_shared_prefix(
    engine,
    language,
):
    story, alice, bob = _seed_two_character_session(engine)
    service = LLMService(engine.database, language=language)
    pack = service.prompt_pack

    story_result = StoryCreationResponse.model_validate(
        {
            "contents": [
                {"kind": "Narration", "content": "The rusted lock clicks open."},
            ],
            "event_summary": "The rusted lock on the lighthouse door opened.",
            "new_world_situation": "The lighthouse door is now unlocked.",
            "involved_character_ids": [alice.id, bob.id],
        },
        context={"allowed_ids": {alice.id, bob.id}},
    )

    # Omitted when user_note is None or whitespace-only.
    story_prompt_without_note = service.create_story_prompt(story.id, "Open it.")
    char_prompt_without_note = service.create_character_update_prompt(
        alice.id, story_result
    )
    assert pack.user_note_header not in story_prompt_without_note
    assert pack.user_note_header not in char_prompt_without_note

    engine.update_session_narrative(story.id, user_note="   \n\t  ")
    assert pack.user_note_header not in service.create_story_prompt(story.id, "Open it.")
    assert pack.user_note_header not in service.create_character_update_prompt(
        alice.id, story_result
    )

    # Included in both prompts when set; placed in the shared prefix for character updates.
    note_text = "Keep the atmosphere noir and emphasize unspoken tension."
    engine.update_session_narrative(story.id, user_note=note_text)

    story_prompt = service.create_story_prompt(story.id, "Open it.")
    assert pack.user_note_header in story_prompt
    assert note_text in story_prompt
    assert (
        story_prompt.index("Mist Harbor")
        < story_prompt.index(pack.user_note_header)
        < story_prompt.index(pack.story_characters_header)
    )

    alice_prompt = service.create_character_update_prompt(alice.id, story_result)
    bob_prompt = service.create_character_update_prompt(bob.id, story_result)

    assert pack.user_note_header in alice_prompt
    assert note_text in alice_prompt

    world_pos = alice_prompt.index("Mist Harbor")
    note_pos = alice_prompt.index(pack.user_note_header)
    history_pos = alice_prompt.index(pack.character_update_history_header)
    target_pos = alice_prompt.index(pack.character_update_target_header)
    assert world_pos < note_pos < history_pos < target_pos

    # Shared prefix including user_note must be identical across characters for KV-cache reuse.
    assert alice_prompt[:target_pos] == bob_prompt[: bob_prompt.index(pack.character_update_target_header)]


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("max_world_situation_length", 0),
        ("max_world_situation_length", MAX_WORLD_SITUATION_LENGTH + 1),
        ("max_character_status_length", -1),
        ("max_character_status_length", MAX_CHARACTER_STATUS_LENGTH + 1),
        ("max_opinion_length", MAX_OPINION_LENGTH + 1),
        ("max_turn_event_summary_length", MAX_TURN_EVENT_SUMMARY_LENGTH + 1),
        ("max_memory_length", MAX_MEMORY_LENGTH + 1),
        ("max_memory_length", True),
        ("max_story_summary_length", 0),
        ("max_story_summary_length", MAX_STORY_SUMMARY_BLOCK_LENGTH + 1),
        ("max_memory_summary_length", 0),
        ("max_memory_summary_length", MAX_MEMORY_SUMMARY_BLOCK_LENGTH + 1),
    ],
)
def test_custom_prompt_pack_rejects_invalid_length_limits_fail_fast(
    tmp_path,
    monkeypatch,
    field_name,
    bad_value,
):
    bad_pack = replace(EN_PROMPT_PACK, **{field_name: bad_value})
    with pytest.raises(ConfigurationError, match=field_name):
        _create_engine(tmp_path, monkeypatch, prompt_pack=bad_pack)


def test_korean_engine_retries_when_output_exceeds_korean_length_limit(tmp_path, monkeypatch):
    async def run():
        async with _build_engine(tmp_path, monkeypatch, language="ko") as engine:
            await engine.initialize()
            story, alice, _ = _seed_two_character_session(engine)
            captured_prompts: list[str] = []

            class KoLengthFakeServer:
                def __init__(self):
                    self.story_calls = 0
                    self.char_calls = 0

                def count_tokens(self, text: str) -> int:
                    return len(text.encode("utf-8"))

                async def create(self, **kwargs):
                    captured_prompts.append(kwargs["messages"][0]["content"])
                    if kwargs.get("stream"):
                        self.story_calls += 1
                        # First attempt exceeds KO limit (200) while staying within global DB hard bound (400).
                        summary = (
                            "요" * (KO_PROMPT_PACK.max_turn_event_summary_length + 1)
                            if self.story_calls == 1
                            else "등대 문이 열렸다."
                        )
                        payload = json.dumps(
                            {
                                "contents": [{"kind": "Narration", "content": "문이 열렸다."}],
                                "event_summary": summary,
                                "new_world_situation": "등대 문이 열렸다.",
                                "involved_character_ids": [alice.id],
                            }
                        )
                        return make_stream([payload])

                    self.char_calls += 1
                    # First character update exceeds KO memory limit (250) while within global bound (500).
                    memory = (
                        "기" * (KO_PROMPT_PACK.max_memory_length + 1)
                        if self.char_calls == 1
                        else "등대 문이 열리는 순간을 지켜봤다."
                    )
                    character_payload = json.dumps(
                        {
                            "new_status": "긴장한 채 안으로 들어선다.",
                            "new_memory": memory,
                            "opinion_alter": {"alter_data": []},
                        }
                    )
                    return make_completion(character_payload)

            fake_server = KoLengthFakeServer()
            attach_fake_llm(
                engine.local_model_service,
                create=fake_server.create,
                count_tokens=fake_server.count_tokens,
            )

            events = [
                event
                async for event in engine.stream_story_creation(
                    story.id,
                    "등대 문을 연다.",
                )
            ]
            assert any(e.type == StreamQueueItemType.error_retry for e in events)
            assert events[-1].type == StreamQueueItemType.done
            # Story retry feedback must cite Korean limit (200).
            assert f"at most {KO_PROMPT_PACK.max_turn_event_summary_length} characters" in captured_prompts[1]
            # Character update retry feedback must cite Korean memory limit (250).
            assert f"at most {KO_PROMPT_PACK.max_memory_length} characters" in captured_prompts[3]

    asyncio.run(run())


@pytest.mark.parametrize("language", ["en", "ko"])
def test_story_cutoff_index_and_pre_cutoff_story_summary_in_prompts(
    engine,
    language,
):
    template = engine.create_template_narrative_with_background("Mist Harbor", "Foggy port.", "Dark night.")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Cartographer", "Alert")
    bob = engine.create_session_character(story.id, "Bob", "Guard", "Watchful")
    engine.create_session_character_opinion(story.id, alice.id, bob.id, "Cautious")
    engine.create_session_character_opinion(story.id, bob.id, alice.id, "Skeptical")

    for i in range(5):
        turn = engine.create_session_turn(
            story.id,
            f"User action {i}",
            [],
            event_summary=f"Objective summary turn {i}.",
        )
        engine.create_session_dialogue(
            turn.id,
            f"Verbatim scene turn {i}.",
            0,
            DialogueType.Narration,
        )

    service = LLMService(engine.database, language=language)
    pack = service.prompt_pack
    story_result = StoryCreationResponse.model_validate(
        {
            "contents": [{"kind": "Narration", "content": "Current turn 5 narration."}],
            "event_summary": "Objective summary turn 5.",
            "new_world_situation": "Updated situation.",
            "involved_character_ids": [alice.id, bob.id],
        },
        context={"allowed_ids": {alice.id, bob.id}},
    )

    # 1. cutoff_index == 0 ignores pre_cutoff_story_summary and prints all turns.
    engine.update_session_narrative_story_compaction(
        story.id,
        story_cutoff_index=0,
        pre_cutoff_story_summary="Ignored summary when cutoff is zero.",
    )
    zero_story_prompt = service.create_story_prompt(story.id, "Next move")
    zero_char_prompt = service.create_character_update_prompt(alice.id, story_result)
    assert "Ignored summary when cutoff is zero." not in zero_story_prompt
    assert "Ignored summary when cutoff is zero." not in zero_char_prompt
    for i in range(5):
        assert f"Verbatim scene turn {i}." in zero_story_prompt
    assert "Turn 0: Objective summary turn 0." in zero_char_prompt

    # 2. cutoff_index > 0 hides turns < cutoff and renders pre_cutoff_story_summary before remaining turns.
    summary_text = "Compacted summary covering turns 0 and 1."
    engine.update_session_narrative_story_compaction(
        story.id,
        story_cutoff_index=2,
        pre_cutoff_story_summary=summary_text,
    )
    expected_header = pack.pre_cutoff_story_summary_header_template.format(cutoff_index=2)

    story_prompt = service.create_story_prompt(story.id, "Next move")
    assert expected_header in story_prompt
    assert summary_text in story_prompt
    assert "Verbatim scene turn 0." not in story_prompt
    assert "Verbatim scene turn 1." not in story_prompt
    assert pack.turn_header_template.format(turn_index=0) not in story_prompt
    assert pack.turn_header_template.format(turn_index=1) not in story_prompt
    for i in (2, 3, 4):
        assert f"Verbatim scene turn {i}." in story_prompt
    assert (
        story_prompt.index(expected_header)
        < story_prompt.index(pack.turn_header_template.format(turn_index=2))
    )
    if language == "en":
        assert re.search(r"[\uAC00-\uD7A3]", story_prompt) is None

    alice_prompt = service.create_character_update_prompt(alice.id, story_result)
    bob_prompt = service.create_character_update_prompt(bob.id, story_result)
    assert expected_header in alice_prompt
    assert summary_text in alice_prompt
    assert "Verbatim scene turn 0." not in alice_prompt
    assert "Verbatim scene turn 1." not in alice_prompt
    assert "Objective summary turn 0." not in alice_prompt
    assert "Objective summary turn 1." not in alice_prompt
    # Remaining turns [2, 3, 4]: turn 2 is event_summary, turns 3 and 4 are recent verbatim turns.
    assert "Turn 2: Objective summary turn 2." in alice_prompt
    assert "Verbatim scene turn 2." not in alice_prompt
    assert "Verbatim scene turn 3." in alice_prompt
    assert "Verbatim scene turn 4." in alice_prompt
    assert "Current turn 5 narration." in alice_prompt
    assert (
        alice_prompt.index(expected_header)
        < alice_prompt.index(pack.earlier_events_summary_header)
        < alice_prompt.index(pack.recent_turns_header)
        < alice_prompt.index(pack.character_update_current_turn_header)
    )
    # Shared prefix remains identical across characters for KV-cache reuse.
    target_pos = alice_prompt.index(pack.character_update_target_header)
    assert alice_prompt[:target_pos] == bob_prompt[: bob_prompt.index(pack.character_update_target_header)]

    # 3. cutoff_index past all persisted turns renders summary only and keeps current turn content.
    engine.update_session_narrative_story_compaction(
        story.id,
        story_cutoff_index=5,
        pre_cutoff_story_summary="All turns 0-4 compacted.",
    )
    all_cut_story_prompt = service.create_story_prompt(story.id, "Next move")
    assert "All turns 0-4 compacted." in all_cut_story_prompt
    assert pack.no_previous_story not in all_cut_story_prompt
    for i in range(5):
        assert f"Verbatim scene turn {i}." not in all_cut_story_prompt

    all_cut_char_prompt = service.create_character_update_prompt(alice.id, story_result)
    assert "All turns 0-4 compacted." in all_cut_char_prompt
    assert "Current turn 5 narration." in all_cut_char_prompt

    # 4. cutoff_index past all persisted turns with empty summary omits summary header cleanly.
    engine.update_session_narrative_story_compaction(
        story.id,
        story_cutoff_index=5,
        pre_cutoff_story_summary=None,
    )
    empty_cut_story_prompt = service.create_story_prompt(story.id, "Next move")
    assert pack.pre_cutoff_story_summary_header_template.format(cutoff_index=5) not in empty_cut_story_prompt
    assert pack.no_previous_story in empty_cut_story_prompt


@pytest.mark.parametrize("language", ["en", "ko"])
def test_memory_cutoff_index_and_pre_cutoff_memory_summary_in_prompts(
    engine,
    language,
):
    template = engine.create_template_narrative_with_background("Mist Harbor", "Foggy port.", "Dark night.")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Cartographer", "Alert")
    bob = engine.create_session_character(story.id, "Bob", "Guard", "Watchful")
    engine.create_session_character_opinion(story.id, alice.id, bob.id, "Cautious")
    engine.create_session_character_opinion(story.id, bob.id, alice.id, "Skeptical")

    for i in range(4):
        turn = engine.create_session_turn(
            story.id,
            f"Action {i}",
            [],
            event_summary=f"Turn {i} summary.",
        )
        engine.create_session_dialogue(turn.id, f"Scene {i}.", 0, DialogueType.Narration)
        engine.create_session_character_memory(alice.id, turn.id, f"Alice memory {i}.")
        engine.create_session_character_memory(bob.id, turn.id, f"Bob memory {i}.")

    service = LLMService(engine.database, language=language)
    pack = service.prompt_pack
    story_result = StoryCreationResponse.model_validate(
        {
            "contents": [{"kind": "Narration", "content": "Current turn 4 narration."}],
            "event_summary": "Turn 4 summary.",
            "new_world_situation": "Updated situation.",
            "involved_character_ids": [alice.id, bob.id],
        },
        context={"allowed_ids": {alice.id, bob.id}},
    )

    # 1. memory_cutoff_index == 0 ignores pre_cutoff_memory_summary and prints all memories.
    engine.update_session_character_memory_compaction(
        alice.id,
        memory_cutoff_index=0,
        pre_cutoff_memory_summary="Ignored memory summary when cutoff is zero.",
    )
    zero_alice_prompt = service.create_character_update_prompt(alice.id, story_result)
    assert "Ignored memory summary when cutoff is zero." not in zero_alice_prompt
    for i in range(4):
        assert f"Turn {i}: Alice memory {i}." in zero_alice_prompt

    # 2. memory_cutoff_index > 0 hides memories with turn_index < cutoff and shows summary first.
    alice_summary = "Alice grew suspicious after early clues in turns 0 and 1."
    engine.update_session_character_memory_compaction(
        alice.id,
        memory_cutoff_index=2,
        pre_cutoff_memory_summary=alice_summary,
    )
    expected_mem_header = pack.pre_cutoff_memory_summary_header_template.format(cutoff_index=2)
    expected_mem_end = pack.pre_cutoff_memory_summary_end_template.format(cutoff_index=2)

    # Story prompt still omits character memories and memory summaries.
    story_prompt = service.create_story_prompt(story.id, "Continue")
    assert pack.memories_header not in story_prompt
    assert alice_summary not in story_prompt

    alice_prompt = service.create_character_update_prompt(alice.id, story_result)
    bob_prompt = service.create_character_update_prompt(bob.id, story_result)

    assert pack.memories_header in alice_prompt
    assert expected_mem_header in alice_prompt
    assert expected_mem_end in alice_prompt
    assert alice_summary in alice_prompt
    assert "Alice memory 0." not in alice_prompt
    assert "Alice memory 1." not in alice_prompt
    assert "Turn 2: Alice memory 2." in alice_prompt
    assert "Turn 3: Alice memory 3." in alice_prompt
    assert (
        alice_prompt.index(pack.memories_header)
        < alice_prompt.index(expected_mem_header)
        < alice_prompt.index(alice_summary)
        < alice_prompt.index(expected_mem_end)
        < alice_prompt.index("Turn 2: Alice memory 2.")
        < alice_prompt.index(
            f"{pack.character_status_label}: ",
            alice_prompt.index(pack.character_update_target_header),
        )
    )
    if language == "en":
        assert re.search(r"[\uAC00-\uD7A3]", alice_prompt) is None

    # Perspective isolation: Bob does not see Alice's memory summary and still has all own memories.
    assert alice_summary not in bob_prompt
    assert expected_mem_header not in bob_prompt
    for i in range(4):
        assert f"Turn {i}: Bob memory {i}." in bob_prompt

    # 3. memory_cutoff_index past all memories still renders memories_header when summary is present.
    engine.update_session_character_memory_compaction(
        alice.id,
        memory_cutoff_index=4,
        pre_cutoff_memory_summary="All of Alice's memories compacted.",
    )
    all_cut_alice_prompt = service.create_character_update_prompt(alice.id, story_result)
    assert pack.memories_header in all_cut_alice_prompt
    assert "All of Alice's memories compacted." in all_cut_alice_prompt
    for i in range(4):
        assert f"Alice memory {i}." not in all_cut_alice_prompt

    # 4. memory_cutoff_index past all memories with None summary omits memories_header completely.
    engine.update_session_character_memory_compaction(
        alice.id,
        memory_cutoff_index=4,
        pre_cutoff_memory_summary=None,
    )
    empty_cut_alice_prompt = service.create_character_update_prompt(alice.id, story_result)
    assert pack.memories_header not in empty_cut_alice_prompt


def _load_prompt_inputs(engine: NarrativeEngine, story_id: int, character_id: int):
    """Load immutable StoryPromptInput and CharacterUpdatePromptInput snapshots via LLMService."""
    service = LLMService(engine.database)
    return (
        service.load_story_prompt_input(story_id),
        service.load_character_update_prompt_input(character_id),
    )


def test_prompt_pack_per_language_summary_length_limits():
    assert EN_PROMPT_PACK.max_story_summary_length == 1200
    assert EN_PROMPT_PACK.max_memory_summary_length == 900
    assert KO_PROMPT_PACK.max_story_summary_length == 700
    assert KO_PROMPT_PACK.max_memory_summary_length == 500


def test_summary_placeholder_uses_prompt_pack_sample_and_scales_to_any_language():
    # Built-in packs use their configured localized sample without hardcoded language checks.
    en_placeholder = PromptBuilder(EN_PROMPT_PACK)._build_max_length_summary_placeholder(120)
    ko_placeholder = PromptBuilder(KO_PROMPT_PACK)._build_max_length_summary_placeholder(120)
    assert len(en_placeholder) == len(en_placeholder.strip()) == 120
    assert len(ko_placeholder) == len(ko_placeholder.strip()) == 120
    assert "Summary note:" in en_placeholder
    assert "사건 요약:" in ko_placeholder

    # A 3rd language pack with explicit summary_placeholder_sample uses that sample.
    ja_pack = replace(
        EN_PROMPT_PACK,
        language="ja",
        summary_placeholder_sample="要約メモ: 出来事、行動、手がかり、会話、結果。",
        max_story_summary_length=600,
    )
    ja_placeholder = PromptBuilder(ja_pack)._build_max_length_summary_placeholder(600)
    assert len(ja_placeholder) == len(ja_placeholder.strip()) == 600
    assert ja_placeholder.startswith("要約メモ:")

    # A 4th language pack omitting summary_placeholder_sample automatically falls back to story_intro.
    fr_pack = replace(
        EN_PROMPT_PACK,
        language="fr",
        story_intro="Continuez l'histoire selon la situation actuelle et les personnages.",
        summary_placeholder_sample=None,
    )
    fr_placeholder = PromptBuilder(fr_pack)._build_max_length_summary_placeholder(150)
    assert len(fr_placeholder) == len(fr_placeholder.strip()) == 150
    assert fr_placeholder.startswith("Continuez l'histoire")


@pytest.mark.parametrize("language", ["en", "ko"])
def test_prompt_builder_token_counting_and_projected_estimation(engine, language):
    story, alice, bob = _seed_two_character_session(engine)
    story_input, alice_update_input = _load_prompt_inputs(engine, story.id, alice.id)

    pack = EN_PROMPT_PACK if language == "en" else KO_PROMPT_PACK
    builder = PromptBuilder(pack)
    char_counter = len

    # 1. Raw prompt token counts match assembled prompts directly.
    _, story_prompt = builder.build_story_prompt(story_input, "")
    assert builder.count_story_prompt_tokens(story_input, char_counter) == len(story_prompt)

    _, story_prompt_with_input = builder.build_story_prompt(story_input, "Inspect the pier.")
    assert (
        builder.count_story_prompt_tokens(
            story_input,
            char_counter,
            user_input="Inspect the pier.",
        )
        == len(story_prompt_with_input)
    )

    empty_story_result = StoryCreationResponse.model_construct(
        contents=[],
        event_summary="",
        new_world_situation="",
        involved_character_ids=[],
    )
    _, char_prompt_empty_turn = builder.build_character_update_prompt(
        alice_update_input,
        empty_story_result,
    )
    assert builder.count_character_update_prompt_tokens(alice_update_input, char_counter) == len(
        char_prompt_empty_turn
    )
    assert pack.character_update_current_turn_header in char_prompt_empty_turn

    story_result = StoryCreationResponse.model_validate(
        {
            "contents": [{"kind": "Narration", "content": "A lantern flickers."}],
            "event_summary": "A lantern flickered.",
            "new_world_situation": "The pier is dimly lit.",
            "involved_character_ids": [alice.id, bob.id],
        },
        context={"allowed_ids": {alice.id, bob.id}},
    )
    _, char_prompt_with_turn = builder.build_character_update_prompt(
        alice_update_input, story_result
    )
    assert (
        builder.count_character_update_prompt_tokens(
            alice_update_input,
            char_counter,
            story_result=story_result,
        )
        == len(char_prompt_with_turn)
    )

    # 2. Projected totals follow config.py formula:
    # base_prompt + output_reserve + projected_next_delta + safety_margin.
    expected_margin_default = max(
        CONTEXT_SAFETY_MARGIN_MIN_TOKENS,
        int(N_CTX * CONTEXT_SAFETY_MARGIN_RATIO),
    )
    assert builder.calculate_context_safety_margin(N_CTX) == expected_margin_default
    assert builder.calculate_context_safety_margin(4096) == CONTEXT_SAFETY_MARGIN_MIN_TOKENS

    assert builder.estimate_story_projected_tokens(story_input, char_counter) == (
        len(story_prompt)
        + MAX_TOKENS
        + PROJECTED_STORY_USER_INPUT_TOKENS
        + expected_margin_default
    )
    assert builder.estimate_character_update_projected_tokens(alice_update_input, char_counter) == (
        len(char_prompt_empty_turn)
        + CHARACTER_UPDATE_MAX_TOKENS_CAP
        + PROJECTED_CHARACTER_NEXT_TURN_TOKENS
        + expected_margin_default
    )

    # 3. Override arguments work cleanly (including explicit None summary) without mutating DTOs.
    story_input_with_summary = replace(
        story_input,
        narrative=replace(
            story_input.narrative,
            story_cutoff_index=1,
            pre_cutoff_story_summary="Existing summary.",
        ),
    )
    captured_prompts: list[str] = []

    def capture_counter(text: str) -> int:
        captured_prompts.append(text)
        return len(text)

    builder.count_story_prompt_tokens(
        story_input_with_summary,
        capture_counter,
        story_cutoff_index=1,
        pre_cutoff_story_summary=None,
    )
    assert "Existing summary." not in captured_prompts[-1]
    assert story_input_with_summary.narrative.story_cutoff_index == 1
    assert story_input_with_summary.narrative.pre_cutoff_story_summary == "Existing summary."


@pytest.mark.parametrize("language", ["en", "ko"])
def test_find_target_story_cutoff_index_steps_up_to_target_ratio_and_respects_floor(
    engine,
    language,
):
    template = engine.create_template_narrative_with_background("Mist Harbor", "Foggy port.", "Dark night.")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Cartographer", "Alert")
    bob = engine.create_session_character(story.id, "Bob", "Guard", "Watchful")
    engine.create_session_character_opinion(story.id, alice.id, bob.id, "Cautious")
    engine.create_session_character_opinion(story.id, bob.id, alice.id, "Skeptical")

    # Create 6 bulky turns (~800 chars each) so raising cutoff meaningfully shrinks prompt tokens.
    for i in range(6):
        turn = engine.create_session_turn(
            story.id,
            f"Action {i}",
            [],
            event_summary=f"Summary for turn {i}.",
        )
        engine.create_session_dialogue(
            turn.id,
            f"Turn {i} scene: " + (f"detail{i} " * 90),
            0,
            DialogueType.Narration,
        )

    story_input, _ = _load_prompt_inputs(engine, story.id, alice.id)
    pack = EN_PROMPT_PACK if language == "en" else KO_PROMPT_PACK
    builder = PromptBuilder(pack)
    counter = len
    placeholder = builder._build_max_length_summary_placeholder(pack.max_story_summary_length)
    assert len(placeholder) == pack.max_story_summary_length
    assert len(placeholder.strip()) == pack.max_story_summary_length

    # 1. Already within target ratio -> returns current cutoff (0) unchanged.
    assert (
        builder.find_target_story_cutoff_index(
            story_input,
            counter,
            SUMMARY_TARGET_CONTEXT_RATIO,
            N_CTX,
        )
        == 0
    )

    # 2. Choose n_ctx so cutoff=3 hits target_ratio while cutoff=2 still exceeds it.
    n_ctx = 16000
    projected_by_cutoff = {
        cutoff: builder.estimate_story_projected_tokens(
            story_input,
            counter,
            n_ctx=n_ctx,
            story_cutoff_index=cutoff,
            pre_cutoff_story_summary=placeholder if cutoff > 0 else None,
        )
        for cutoff in range(0, 5)
    }
    assert projected_by_cutoff[2] > projected_by_cutoff[3]
    target_ratio = projected_by_cutoff[3] / n_ctx
    assert int(n_ctx * target_ratio) < projected_by_cutoff[2]
    assert projected_by_cutoff[3] <= int(n_ctx * target_ratio)

    chosen_cutoff = builder.find_target_story_cutoff_index(
        story_input,
        counter,
        target_ratio,
        n_ctx,
    )
    assert chosen_cutoff == 3
    # Input DTO must remain unmodified.
    assert story_input.narrative.story_cutoff_index == 0
    assert story_input.narrative.pre_cutoff_story_summary is None

    # 3. Unreachable tight budget clamps to min_verbatim_turns floor (6 turns -> keep turns 4, 5 -> cutoff 4).
    assert STORY_MIN_VERBATIM_TURNS == 2
    clamped_cutoff = builder.find_target_story_cutoff_index(
        story_input,
        counter,
        0.5,
        1000,
    )
    assert clamped_cutoff == 4

    # 4. With min_verbatim_turns=0, cutoff can advance past the final turn (last_turn_index + 1 = 6).
    unclamped_cutoff = builder.find_target_story_cutoff_index(
        story_input,
        counter,
        0.5,
        1000,
        min_verbatim_turns=0,
    )
    assert unclamped_cutoff == 6


def test_find_target_story_cutoff_reflects_per_language_summary_length(engine):
    template = engine.create_template_narrative_with_background("World", "Desc", "Start")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Scout", "Calm")
    bob = engine.create_session_character(story.id, "Bob", "Guard", "Calm")
    engine.create_session_character_opinion(story.id, alice.id, bob.id, "Trust")
    engine.create_session_character_opinion(story.id, bob.id, alice.id, "Respect")

    for i in range(6):
        turn = engine.create_session_turn(story.id, f"Move {i}", [], event_summary=f"Evt {i}")
        engine.create_session_dialogue(
            turn.id,
            f"Scene {i} " + ("word " * 120),
            0,
            DialogueType.Narration,
        )

    story_input, _ = _load_prompt_inputs(engine, story.id, alice.id)
    en_builder = PromptBuilder(EN_PROMPT_PACK)
    ko_builder = PromptBuilder(KO_PROMPT_PACK)
    # Use a custom KO-sized pack with EN template strings so the only difference is max_story_summary_length.
    shorter_summary_pack = replace(
        EN_PROMPT_PACK,
        max_story_summary_length=KO_PROMPT_PACK.max_story_summary_length,
    )
    shorter_builder = PromptBuilder(shorter_summary_pack)

    n_ctx = 16000
    ko_placeholder = shorter_builder._build_max_length_summary_placeholder(
        shorter_summary_pack.max_story_summary_length
    )
    en_placeholder = en_builder._build_max_length_summary_placeholder(
        EN_PROMPT_PACK.max_story_summary_length
    )
    assert len(ko_placeholder) == 700
    assert len(en_placeholder) == 1200

    # Target sits between the projected tokens at cutoff=2 with 700-char vs 1200-char summary.
    proj_short_at_2 = shorter_builder.estimate_story_projected_tokens(
        story_input,
        len,
        n_ctx=n_ctx,
        story_cutoff_index=2,
        pre_cutoff_story_summary=ko_placeholder,
    )
    proj_en_at_2 = en_builder.estimate_story_projected_tokens(
        story_input,
        len,
        n_ctx=n_ctx,
        story_cutoff_index=2,
        pre_cutoff_story_summary=en_placeholder,
    )
    assert proj_short_at_2 < proj_en_at_2

    target_ratio = (proj_short_at_2 + 50) / n_ctx
    assert (
        shorter_builder.find_target_story_cutoff_index(story_input, len, target_ratio, n_ctx)
        == 2
    )
    assert en_builder.find_target_story_cutoff_index(story_input, len, target_ratio, n_ctx) > 2
    assert (
        len(ko_builder._build_max_length_summary_placeholder(KO_PROMPT_PACK.max_story_summary_length))
        == 700
    )


@pytest.mark.parametrize("language", ["en", "ko"])
def test_find_target_character_memory_cutoff_index_sparse_memories_and_floor(
    engine,
    language,
):
    template = engine.create_template_narrative_with_background("Mist Harbor", "Foggy port.", "Dark night.")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Cartographer", "Alert")
    bob = engine.create_session_character(story.id, "Bob", "Guard", "Watchful")
    engine.create_session_character_opinion(story.id, alice.id, bob.id, "Cautious")
    engine.create_session_character_opinion(story.id, bob.id, alice.id, "Skeptical")

    # 14 turns total; Alice only participates (and records memories) on even turns [0, 2, 4, 6, 8, 10, 12].
    for i in range(14):
        turn = engine.create_session_turn(
            story.id,
            f"Action {i}",
            [],
            event_summary=f"Turn {i} summary.",
        )
        engine.create_session_dialogue(turn.id, f"Narration {i}.", 0, DialogueType.Narration)
        if i % 2 == 0:
            engine.create_session_character_memory(
                alice.id,
                turn.id,
                f"Alice memory on turn {i}: " + ("clue " * 90),
            )

    _, alice_update_input = _load_prompt_inputs(engine, story.id, alice.id)
    pack = EN_PROMPT_PACK if language == "en" else KO_PROMPT_PACK
    builder = PromptBuilder(pack)
    counter = len
    placeholder = builder._build_max_length_summary_placeholder(pack.max_memory_summary_length)
    assert len(placeholder) == pack.max_memory_summary_length
    assert len(placeholder.strip()) == pack.max_memory_summary_length

    # 1. Already below target ratio -> returns current memory_cutoff_index (0).
    assert (
        builder.find_target_character_memory_cutoff_index(
            alice_update_input,
            counter,
            SUMMARY_TARGET_CONTEXT_RATIO,
            N_CTX,
        )
        == 0
    )

    # 2. Target achieved once turns 0, 2, and 4 memories are compacted (cutoff=5 keeps [6, 8, 10, 12]).
    n_ctx = 16000
    proj_at_0 = builder.estimate_character_update_projected_tokens(
        alice_update_input,
        counter,
        n_ctx=n_ctx,
    )
    proj_at_3 = builder.estimate_character_update_projected_tokens(
        alice_update_input,
        counter,
        n_ctx=n_ctx,
        memory_cutoff_index=3,
        pre_cutoff_memory_summary=placeholder,
    )
    proj_at_5 = builder.estimate_character_update_projected_tokens(
        alice_update_input,
        counter,
        n_ctx=n_ctx,
        memory_cutoff_index=5,
        pre_cutoff_memory_summary=placeholder,
    )
    assert proj_at_0 > proj_at_5
    assert proj_at_3 > proj_at_5
    target_ratio = proj_at_5 / n_ctx
    assert int(n_ctx * target_ratio) < proj_at_0
    assert int(n_ctx * target_ratio) < proj_at_3

    chosen_cutoff = builder.find_target_character_memory_cutoff_index(
        alice_update_input,
        counter,
        target_ratio,
        n_ctx,
    )
    assert chosen_cutoff == 5
    assert alice_update_input.character.memory_cutoff_index == 0
    assert alice_update_input.character.pre_cutoff_memory_summary is None

    # 3. Tight unreachable budget clamps at CHARACTER_MIN_VERBATIM_MEMORIES (3) floor:
    # Alice's memories are [0, 2, 4, 6, 8, 10, 12], so keeping last 3 ([8, 10, 12]) caps cutoff at 8.
    assert CHARACTER_MIN_VERBATIM_MEMORIES == 3
    assert (
        builder.find_target_character_memory_cutoff_index(
            alice_update_input,
            counter,
            0.5,
            1000,
        )
        == 8
    )

    # 4. With min_verbatim_memories=0, cutoff can advance past final memory turn (12 + 1 = 13).
    assert (
        builder.find_target_character_memory_cutoff_index(
            alice_update_input,
            counter,
            0.5,
            1000,
            min_verbatim_memories=0,
        )
        == 13
    )

    # 5. Story cutoff override is respected during character memory cutoff evaluation.
    base_proj = builder.estimate_character_update_projected_tokens(
        alice_update_input,
        counter,
        n_ctx=n_ctx,
    )
    compacted_story_proj = builder.estimate_character_update_projected_tokens(
        alice_update_input,
        counter,
        n_ctx=n_ctx,
        story_cutoff_index=8,
        pre_cutoff_story_summary="Short story summary.",
    )
    assert compacted_story_proj < base_proj


def test_find_target_cutoff_edge_cases_and_validation(engine):
    template = engine.create_template_narrative_with_background("World", "Desc", "Start")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Scout", "Calm")
    bob = engine.create_session_character(story.id, "Bob", "Guard", "Calm")
    engine.create_session_character_opinion(story.id, alice.id, bob.id, "Trust")
    engine.create_session_character_opinion(story.id, bob.id, alice.id, "Respect")

    # Only 2 turns / 2 memories (at or below default floors 2 and 3).
    for i in range(2):
        turn = engine.create_session_turn(story.id, f"Move {i}", [], event_summary=f"Evt {i}")
        engine.create_session_dialogue(turn.id, f"Scene {i}.", 0, DialogueType.Narration)
        engine.create_session_character_memory(alice.id, turn.id, f"Memory {i}.")

    story_input, alice_update_input = _load_prompt_inputs(engine, story.id, alice.id)
    builder = PromptBuilder(EN_PROMPT_PACK)

    # Even with tiny n_ctx, cannot advance cutoff past floor when <= min_verbatim items exist.
    assert builder.find_target_story_cutoff_index(story_input, len, 0.5, 500) == 0
    assert builder.find_target_character_memory_cutoff_index(alice_update_input, len, 0.5, 500) == 0

    # Invalid numeric parameters raise ValueError.
    with pytest.raises(ValueError, match="n_ctx"):
        builder.find_target_story_cutoff_index(story_input, len, 0.6, 0)
    with pytest.raises(ValueError, match="n_ctx"):
        builder.find_target_story_cutoff_index(story_input, len, 0.6, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="target_context_ratio"):
        builder.find_target_story_cutoff_index(story_input, len, 0.0, 4096)
    with pytest.raises(ValueError, match="target_context_ratio"):
        builder.find_target_story_cutoff_index(story_input, len, 1.5, 4096)
    with pytest.raises(ValueError, match="max_output_tokens"):
        builder.find_target_character_memory_cutoff_index(
            alice_update_input,
            len,
            0.6,
            4096,
            max_output_tokens=-1,
        )
    with pytest.raises(ValueError, match="min_verbatim_count"):
        builder.find_target_story_cutoff_index(
            story_input,
            len,
            0.6,
            4096,
            min_verbatim_turns=-1,
        )


@pytest.mark.parametrize("language", ["en", "ko"])
def test_character_memory_summary_prompt_includes_all_pairs_in_order_when_within_budget(
    engine,
    language,
):
    template = engine.create_template_narrative_with_background("Mist Harbor", "Foggy port.", "Dark night.")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(
        story.id,
        "Alice",
        "A cautious cartographer tracing lost sea routes.",
        "FUTURE_STATUS_SHOULD_NOT_LEAK",
    )
    bob = engine.create_session_character(story.id, "Bob", "Guard", "Watchful")
    engine.create_session_character_opinion(story.id, alice.id, bob.id, "FUTURE_OPINION_SHOULD_NOT_LEAK")
    engine.create_session_character_opinion(story.id, bob.id, alice.id, "Skeptical")

    # 6 turns total; Alice participates in turns [0, 2, 3, 5], Bob in all turns.
    for i in range(6):
        turn = engine.create_session_turn(
            story.id,
            f"Action {i}",
            [],
            event_summary=f"Objective event {i}.",
        )
        engine.create_session_dialogue(turn.id, f"Narration {i}.", 0, DialogueType.Narration)
        if i in {0, 2, 3, 5}:
            engine.create_session_character_memory(
                alice.id,
                turn.id,
                f"Alice subjective reaction {i}.",
            )
        engine.create_session_character_memory(bob.id, turn.id, f"Bob private memory {i}.")

    # Even when an existing pre_cutoff_memory_summary is present, it is NOT used if all pairs fit.
    engine.update_session_character_memory_compaction(
        alice.id,
        memory_cutoff_index=2,
        pre_cutoff_memory_summary="OLD_COMPACTED_SUMMARY_SHOULD_BE_SKIPPED",
    )

    service = LLMService(engine.database, language=language)
    pack = service.prompt_pack

    prompt = service.create_character_memory_summary_prompt(
        alice.id,
        target_turn_index=3,
        token_counter=len,
        n_ctx=N_CTX,
    )

    assert f"Alice(id:{alice.id})" in prompt
    assert "A cautious cartographer tracing lost sea routes." in prompt
    assert "FUTURE_STATUS_SHOULD_NOT_LEAK" not in prompt
    assert "FUTURE_OPINION_SHOULD_NOT_LEAK" not in prompt
    assert "OLD_COMPACTED_SUMMARY_SHOULD_BE_SKIPPED" not in prompt
    assert "Bob private memory" not in prompt

    # Turns 0, 2, 3 (Alice's memories <= 3) appear chronologically with both event_summary and memory.
    for turn_idx in (0, 2, 3):
        assert f"=Turn {turn_idx}=" in prompt
        assert f"Objective event {turn_idx}." in prompt
        assert f"Alice subjective reaction {turn_idx}." in prompt
    assert prompt.index("=Turn 0=") < prompt.index("=Turn 2=") < prompt.index("=Turn 3=")

    # Turn 1 (no Alice memory) and Turn 5 (> target_turn_index=3) are excluded.
    assert "=Turn 1=" not in prompt
    assert "Objective event 1." not in prompt
    assert "=Turn 5=" not in prompt
    assert "Objective event 5." not in prompt
    assert "Alice subjective reaction 5." not in prompt

    # Verify length limit and inner-change / foreshadowing guidance are present.
    assert str(pack.max_memory_summary_length) in prompt
    if language == "en":
        assert re.search(r"[\uAC00-\uD7A3]", prompt) is None
        assert "inner state" in prompt
        assert "foreshadowing" in prompt
    else:
        assert "내면" in prompt
        assert "복선" in prompt


@pytest.mark.parametrize("language", ["en", "ko"])
def test_character_memory_summary_prompt_overflow_uses_existing_summary_and_maximizes_recent_turns(
    engine,
    language,
):
    template = engine.create_template_narrative_with_background("Mist Harbor", "Foggy port.", "Dark night.")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Cartographer", "Alert")

    # 8 turns (0..7), each pair ~260 chars so full prompt clearly exceeds a tuned n_ctx.
    for i in range(8):
        turn = engine.create_session_turn(
            story.id,
            f"Action {i}",
            [],
            event_summary=f"Turn {i} event: " + (f"evt{i} " * 20),
        )
        engine.create_session_character_memory(
            alice.id,
            turn.id,
            f"Turn {i} memory: " + (f"mem{i} " * 25),
        )

    existing_summary = "Existing summary covering Alice's early suspicion and the brass key."
    engine.update_session_character_memory_compaction(
        alice.id,
        memory_cutoff_index=3,
        pre_cutoff_memory_summary=existing_summary,
    )

    service = LLMService(engine.database, language=language)
    summary_input = service.load_character_memory_summary_input(
        alice.id,
        target_turn_index=7,
    )
    pack = service.prompt_pack
    builder = service.prompt_builder

    # Measure full prompt size (all 8 pairs, no existing summary).
    full_prompt = builder.build_character_memory_summary_prompt(
        summary_input,
        target_turn_index=7,
        token_counter=len,
        n_ctx=N_CTX,
    )
    assert existing_summary not in full_prompt
    for i in range(8):
        assert f"=Turn {i}=" in full_prompt

    # Choose a tight n_ctx smaller than full_prompt + reserves, but big enough for
    # existing_summary + several trailing turns ending at Turn 7.
    max_output = 500
    full_total_needed = len(full_prompt) + max_output + CONTEXT_SAFETY_MARGIN_MIN_TOKENS
    tight_n_ctx = full_total_needed - 450
    safety_margin = builder.calculate_context_safety_margin(tight_n_ctx)
    max_prompt_tokens = tight_n_ctx - max_output - safety_margin

    overflow_prompt = builder.build_character_memory_summary_prompt(
        summary_input,
        target_turn_index=7,
        token_counter=len,
        n_ctx=tight_n_ctx,
        max_output_tokens=max_output,
    )

    assert len(overflow_prompt) <= max_prompt_tokens
    assert existing_summary in overflow_prompt
    expected_existing_header = pack.memory_summary_existing_summary_header_template.format(
        cutoff_index=3,
        last_summarized_turn_index=2,
    )
    assert expected_existing_header in overflow_prompt
    assert "=Turn 7=" in overflow_prompt
    assert "=Turn 0=" not in overflow_prompt

    included_turns = [i for i in range(8) if f"=Turn {i}=" in overflow_prompt]
    # Included turns must be a contiguous suffix ending at target_turn_index (7), in ascending order.
    assert included_turns == list(range(included_turns[0], 8))
    assert len(included_turns) >= 2
    for prev_turn, next_turn in zip(included_turns, included_turns[1:]):
        assert overflow_prompt.index(f"=Turn {prev_turn}=") < overflow_prompt.index(
            f"=Turn {next_turn}="
        )
    assert overflow_prompt.index(expected_existing_header) < overflow_prompt.index(
        f"=Turn {included_turns[0]}="
    )

    # Verify maximality: adding one more earlier turn would exceed max_prompt_tokens.
    next_earlier_turn = included_turns[0] - 1
    assert next_earlier_turn >= 0
    extra_pair_text = builder.format_character_memory_turn_pair(
        summary_input.turn_pairs[next_earlier_turn]
    )
    assert len(overflow_prompt) + len("\n\n") + len(extra_pair_text) > max_prompt_tokens

    # Input DTO is immutable and unchanged.
    assert summary_input.memory_cutoff_index == 3
    assert summary_input.pre_cutoff_memory_summary == existing_summary


def test_character_memory_summary_prompt_overflow_without_usable_existing_summary(engine):
    template = engine.create_template_narrative_with_background("World", "Desc", "Start")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Scout", "Calm")

    for i in range(6):
        turn = engine.create_session_turn(
            story.id,
            f"Action {i}",
            [],
            event_summary=f"Event {i}: " + ("detail " * 25),
        )
        engine.create_session_character_memory(
            alice.id,
            turn.id,
            f"Memory {i}: " + ("thought " * 25),
        )

    service = LLMService(engine.database, language="en")
    builder = service.prompt_builder

    # 1. No existing summary (memory_cutoff_index == 0) -> packs as many trailing turns as fit.
    summary_input = service.load_character_memory_summary_input(alice.id, target_turn_index=5)
    full_prompt = builder.build_character_memory_summary_prompt(
        summary_input,
        target_turn_index=5,
        token_counter=len,
        n_ctx=N_CTX,
        max_output_tokens=0,
    )
    tight_n_ctx = len(full_prompt) + CONTEXT_SAFETY_MARGIN_MIN_TOKENS - 300
    prompt_no_summary = builder.build_character_memory_summary_prompt(
        summary_input,
        target_turn_index=5,
        token_counter=len,
        n_ctx=tight_n_ctx,
        max_output_tokens=0,
    )
    assert len(prompt_no_summary) <= tight_n_ctx - builder.calculate_context_safety_margin(tight_n_ctx)
    assert "=Turn 5=" in prompt_no_summary
    assert "=Turn 0=" not in prompt_no_summary

    # 2. Existing summary whose cutoff_index > target_turn_index + 1 covers future turns -> must NOT be used.
    future_summary = "SUMMARY_COVERING_FUTURE_TURNS_0_TO_4"
    engine.update_session_character_memory_compaction(
        alice.id,
        memory_cutoff_index=5,
        pre_cutoff_memory_summary=future_summary,
    )
    summary_input_3 = service.load_character_memory_summary_input(alice.id, target_turn_index=3)
    full_up_to_3 = builder.build_character_memory_summary_prompt(
        summary_input_3,
        target_turn_index=3,
        token_counter=len,
        n_ctx=N_CTX,
        max_output_tokens=0,
    )
    tight_for_3 = len(full_up_to_3) + CONTEXT_SAFETY_MARGIN_MIN_TOKENS - 250
    prompt_up_to_3 = builder.build_character_memory_summary_prompt(
        summary_input_3,
        target_turn_index=3,
        token_counter=len,
        n_ctx=tight_for_3,
        max_output_tokens=0,
    )
    assert future_summary not in prompt_up_to_3
    assert "=Turn 3=" in prompt_up_to_3
    assert "=Turn 0=" not in prompt_up_to_3


def test_character_memory_summary_prompt_empty_event_summary_and_edge_cases(engine):
    template = engine.create_template_narrative_with_background("World", "Desc", "Start")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Scout", "Calm")

    # Turn 0 has empty event_summary with a dialogue -> falls back to dialogue text.
    t0 = engine.create_session_turn(story.id, "Move 0", [], event_summary="")
    engine.create_session_dialogue(t0.id, "Fallback dialogue line.", 0, DialogueType.Narration)
    engine.create_session_character_memory(alice.id, t0.id, "Alice memory 0.")

    # Turn 1 has empty event_summary and no dialogues -> falls back to localized placeholder.
    t1 = engine.create_session_turn(story.id, "Move 1", [], event_summary="")
    engine.create_session_character_memory(alice.id, t1.id, "Alice memory 1.")

    service = LLMService(engine.database, language="en")
    alice_summary_input = service.load_character_memory_summary_input(alice.id, target_turn_index=1)
    builder = service.prompt_builder

    prompt = builder.build_character_memory_summary_prompt(
        alice_summary_input,
        target_turn_index=1,
        token_counter=len,
        n_ctx=N_CTX,
    )
    assert "Fallback dialogue line." in prompt
    assert EN_PROMPT_PACK.memory_summary_no_event_summary in prompt
    assert "Alice memory 0." in prompt
    assert "Alice memory 1." in prompt

    # Validation errors on bad numeric arguments.
    with pytest.raises(ValueError, match="target_turn_index"):
        builder.build_character_memory_summary_prompt(alice_summary_input, -1, len)
    with pytest.raises(ValueError, match="target_turn_index"):
        builder.build_character_memory_summary_prompt(alice_summary_input, True, len)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_ctx"):
        builder.build_character_memory_summary_prompt(alice_summary_input, 1, len, n_ctx=0)
    with pytest.raises(ValueError, match="max_output_tokens"):
        builder.build_character_memory_summary_prompt(
            alice_summary_input, 1, len, max_output_tokens=-1
        )

    # Budget too small to fit even a single turn raises InvalidOperationError.
    with pytest.raises(InvalidOperationError, match="available token budget"):
        builder.build_character_memory_summary_prompt(
            alice_summary_input,
            target_turn_index=1,
            token_counter=len,
            n_ctx=600,
            max_output_tokens=0,
        )

    # Character with no memories and no summary raises InvalidOperationError.
    bob = engine.create_session_character(story.id, "Bob", "Guard", "Calm")
    bob_summary_input = service.load_character_memory_summary_input(bob.id, target_turn_index=1)
    with pytest.raises(InvalidOperationError, match="no memories"):
        builder.build_character_memory_summary_prompt(
            bob_summary_input, target_turn_index=1, token_counter=len
        )

    # Character with no memories <= target_turn_index but usable pre_cutoff_memory_summary still succeeds.
    engine.update_session_character_memory_compaction(
        bob.id,
        memory_cutoff_index=2,
        pre_cutoff_memory_summary="Bob's prior summary through turn 1.",
    )
    summary_only_prompt = service.create_character_memory_summary_prompt(
        bob.id,
        target_turn_index=1,
        token_counter=len,
        n_ctx=N_CTX,
    )
    assert "Bob's prior summary through turn 1." in summary_only_prompt
    assert EN_PROMPT_PACK.memory_summary_turn_pairs_header not in summary_only_prompt


def test_prompt_builder_works_purely_with_dtos_without_database():
    builder = PromptBuilder(KO_PROMPT_PACK)
    summary_input = CharacterMemorySummaryInput(
        character_id=42,
        character_name="미라",
        background_description="항구 지도 제작자",
        memory_cutoff_index=1,
        pre_cutoff_memory_summary="초기 불안감이 도윤에 대한 신뢰로 바뀌었다.",
        turn_pairs=(
            TurnMemoryPairInput(
                turn_index=2,
                event_summary="미라가 황동 열쇠를 발견했다.",
                memory="열쇠의 문양이 옛 항로와 겹쳐 강한 호기심을 느꼈다.",
            ),
            TurnMemoryPairInput(
                turn_index=0,
                event_summary="선착장에 정체불명의 배가 정박했다.",
                memory="꺼진 등대와 맞물려 불길함을 느꼈다.",
            ),
        ),
    )

    prompt = builder.build_character_memory_summary_prompt(
        summary_input,
        target_turn_index=2,
        token_counter=len,
        n_ctx=N_CTX,
    )
    assert "미라(id:42)" in prompt
    assert prompt.index("=Turn 0=") < prompt.index("=Turn 2=")
    assert "열쇠의 문양이 옛 항로와 겹쳐 강한 호기심을 느꼈다." in prompt

    story_summary_input = StorySummaryInput(
        narrative_id=7,
        title="안개 항구",
        world_description="등대가 꺼진 뒤 밀수선이 드나드는 항구 도시",
        story_cutoff_index=1,
        pre_cutoff_story_summary="항구 경비대와 상인 조합 사이에 긴장이 높아졌다.",
        turns=(
            TurnInput(
                turn_index=2,
                event_summary="EVENT_SUMMARY_NOT_PREFERRED",
                dialogues=(
                    DialogueInput(kind="Narration", content="부두 끝 창고 문이 열렸다."),
                    DialogueInput(
                        kind="Dialogue",
                        speaker_id=42,
                        speaker_name="미라",
                        content="이 문양은 옛 항로 지도와 같아.",
                    ),
                ),
            ),
            TurnInput(
                turn_index=0,
                event_summary="EVENT_SUMMARY_0_NOT_PREFERRED",
                dialogues=(
                    DialogueInput(kind="Narration", content="안개 속에서 검은 배가 들어왔다."),
                ),
            ),
        ),
    )
    story_prompt = builder.build_story_summary_prompt(
        story_summary_input,
        target_turn_index=2,
        token_counter=len,
        n_ctx=N_CTX,
    )
    assert "안개 항구" in story_prompt
    assert "등대가 꺼진 뒤 밀수선이 드나드는 항구 도시" in story_prompt
    assert story_prompt.index("=Turn 0=") < story_prompt.index("=Turn 2=")
    assert "안개 속에서 검은 배가 들어왔다." in story_prompt
    assert "[미라(id:42)] 이 문양은 옛 항로 지도와 같아." in story_prompt
    assert "EVENT_SUMMARY_NOT_PREFERRED" not in story_prompt


@pytest.mark.parametrize("language", ["en", "ko"])
def test_story_summary_prompt_preserves_dialogue_and_narration_in_order_when_within_budget(
    engine,
    language,
):
    template = engine.create_template_narrative_with_background(
        "Mist Harbor",
        "A foggy port governed by rival merchant guilds.",
        "FUTURE_SITUATION_SHOULD_NOT_LEAK",
    )
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Cartographer", "Alert")
    bob = engine.create_session_character(story.id, "Bob", "Guard", "Watchful")

    for i in range(6):
        turn = engine.create_session_turn(
            story.id,
            f"USER_INPUT_SHOULD_NOT_APPEAR_{i}",
            [],
            event_summary=f"EVENT_SUMMARY_SHOULD_NOT_REPLACE_TURN_{i}",
        )
        engine.create_session_dialogue(
            turn.id,
            f"Narration beat {i}.",
            0,
            DialogueType.Narration,
        )
        engine.create_session_dialogue(
            turn.id,
            f"Alice line {i}.",
            1,
            DialogueType.Dialogue,
            speaker_id=alice.id,
        )
        engine.create_session_dialogue(
            turn.id,
            f"Bob line {i}.",
            2,
            DialogueType.Dialogue,
            speaker_id=bob.id,
        )
        engine.create_session_character_memory(
            alice.id,
            turn.id,
            f"PRIVATE_MEMORY_SHOULD_NOT_LEAK_{i}",
        )

    # Existing pre_cutoff_story_summary is skipped when all turns through target_turn_index fit.
    engine.update_session_narrative_story_compaction(
        story.id,
        story_cutoff_index=2,
        pre_cutoff_story_summary="OLD_STORY_SUMMARY_SHOULD_BE_SKIPPED",
    )

    service = LLMService(engine.database, language=language)
    pack = service.prompt_pack

    prompt = service.create_story_summary_prompt(
        story.id,
        target_turn_index=3,
        token_counter=len,
        n_ctx=N_CTX,
    )

    assert "Mist Harbor" in prompt
    assert "A foggy port governed by rival merchant guilds." in prompt
    assert "FUTURE_SITUATION_SHOULD_NOT_LEAK" not in prompt
    assert "OLD_STORY_SUMMARY_SHOULD_BE_SKIPPED" not in prompt
    assert "PRIVATE_MEMORY_SHOULD_NOT_LEAK" not in prompt
    assert "USER_INPUT_SHOULD_NOT_APPEAR" not in prompt
    assert "EVENT_SUMMARY_SHOULD_NOT_REPLACE_TURN" not in prompt

    # Turns 0..3 appear chronologically with verbatim Narration and Dialogue preserved.
    for turn_idx in range(4):
        assert f"=Turn {turn_idx}=" in prompt
        assert f"[Narration beat {turn_idx}.]" in prompt
        assert f"[Alice(id:{alice.id})] Alice line {turn_idx}." in prompt
        assert f"[Bob(id:{bob.id})] Bob line {turn_idx}." in prompt
    assert (
        prompt.index("=Turn 0=")
        < prompt.index("=Turn 1=")
        < prompt.index("=Turn 2=")
        < prompt.index("=Turn 3=")
    )

    # Turns 4 and 5 (> target_turn_index=3) are excluded.
    for turn_idx in (4, 5):
        assert f"=Turn {turn_idx}=" not in prompt
        assert f"Narration beat {turn_idx}." not in prompt
        assert f"Alice line {turn_idx}." not in prompt

    # Verify length limit and world-change / narrative-flow guidance are present.
    assert str(pack.max_story_summary_length) in prompt
    if language == "en":
        assert re.search(r"[\uAC00-\uD7A3]", prompt) is None
        assert "causal narrative arc" in prompt
        assert "foreshadowing" in prompt
    else:
        assert "세계관" in prompt
        assert "인과적 흐름" in prompt
        assert "복선" in prompt


@pytest.mark.parametrize("language", ["en", "ko"])
def test_story_summary_prompt_overflow_uses_existing_summary_and_maximizes_recent_turns(
    engine,
    language,
):
    template = engine.create_template_narrative_with_background("Mist Harbor", "Foggy port.", "Dark night.")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Cartographer", "Alert")

    # 8 turns (0..7) with bulky Narration & Dialogue so full prompt exceeds a tuned n_ctx.
    for i in range(8):
        turn = engine.create_session_turn(
            story.id,
            f"Action {i}",
            [],
            event_summary=f"Summary {i}.",
        )
        engine.create_session_dialogue(
            turn.id,
            f"Turn {i} narration: " + (f"scene{i} " * 25),
            0,
            DialogueType.Narration,
        )
        engine.create_session_dialogue(
            turn.id,
            f"Turn {i} speech: " + (f"quote{i} " * 25),
            1,
            DialogueType.Dialogue,
            speaker_id=alice.id,
        )

    existing_summary = "Existing story summary covering the harbor blockade and missing lighthouse keeper."
    engine.update_session_narrative_story_compaction(
        story.id,
        story_cutoff_index=3,
        pre_cutoff_story_summary=existing_summary,
    )

    service = LLMService(engine.database, language=language)
    summary_input = service.load_story_summary_input(
        story.id,
        target_turn_index=7,
    )
    pack = service.prompt_pack
    builder = service.prompt_builder

    # Full prompt fits within N_CTX and skips existing_summary.
    full_prompt = builder.build_story_summary_prompt(
        summary_input,
        target_turn_index=7,
        token_counter=len,
        n_ctx=N_CTX,
    )
    assert existing_summary not in full_prompt
    for i in range(8):
        assert f"=Turn {i}=" in full_prompt

    # Tight n_ctx smaller than full_prompt + reserves forces overflow path.
    max_output = 500
    full_total_needed = len(full_prompt) + max_output + CONTEXT_SAFETY_MARGIN_MIN_TOKENS
    tight_n_ctx = full_total_needed - 700
    safety_margin = builder.calculate_context_safety_margin(tight_n_ctx)
    max_prompt_tokens = tight_n_ctx - max_output - safety_margin

    overflow_prompt = builder.build_story_summary_prompt(
        summary_input,
        target_turn_index=7,
        token_counter=len,
        n_ctx=tight_n_ctx,
        max_output_tokens=max_output,
    )

    assert len(overflow_prompt) <= max_prompt_tokens
    assert existing_summary in overflow_prompt
    expected_existing_header = pack.story_summary_existing_summary_header_template.format(
        cutoff_index=3,
        last_summarized_turn_index=2,
    )
    assert expected_existing_header in overflow_prompt
    assert "=Turn 7=" in overflow_prompt
    assert "=Turn 0=" not in overflow_prompt

    included_turns = [i for i in range(8) if f"=Turn {i}=" in overflow_prompt]
    assert included_turns == list(range(included_turns[0], 8))
    assert len(included_turns) >= 2
    for prev_turn, next_turn in zip(included_turns, included_turns[1:]):
        assert overflow_prompt.index(f"=Turn {prev_turn}=") < overflow_prompt.index(
            f"=Turn {next_turn}="
        )
    assert overflow_prompt.index(expected_existing_header) < overflow_prompt.index(
        f"=Turn {included_turns[0]}="
    )

    # Verify maximality: adding one more earlier turn would exceed max_prompt_tokens.
    next_earlier_turn = included_turns[0] - 1
    assert next_earlier_turn >= 0
    extra_turn_text = builder.format_story_summary_turn(
        summary_input.turns[next_earlier_turn]
    )
    assert len(overflow_prompt) + len("\n\n") + len(extra_turn_text) > max_prompt_tokens

    # Input DTO remains immutable and unchanged.
    assert summary_input.story_cutoff_index == 3
    assert summary_input.pre_cutoff_story_summary == existing_summary


def test_story_summary_prompt_overflow_without_usable_existing_summary(engine):
    template = engine.create_template_narrative_with_background("World", "Desc", "Start")
    story = engine.create_session_narrative(template.id)

    for i in range(6):
        turn = engine.create_session_turn(story.id, f"Action {i}", [], event_summary=f"Evt {i}")
        engine.create_session_dialogue(
            turn.id,
            f"Narration {i}: " + ("detail " * 45),
            0,
            DialogueType.Narration,
        )

    service = LLMService(engine.database, language="en")
    builder = service.prompt_builder

    # 1. No existing summary (story_cutoff_index == 0) -> packs as many trailing turns as fit.
    summary_input = service.load_story_summary_input(story.id, target_turn_index=5)
    full_prompt = builder.build_story_summary_prompt(
        summary_input,
        target_turn_index=5,
        token_counter=len,
        n_ctx=N_CTX,
        max_output_tokens=0,
    )
    tight_n_ctx = len(full_prompt) + CONTEXT_SAFETY_MARGIN_MIN_TOKENS - 400
    prompt_no_summary = builder.build_story_summary_prompt(
        summary_input,
        target_turn_index=5,
        token_counter=len,
        n_ctx=tight_n_ctx,
        max_output_tokens=0,
    )
    assert len(prompt_no_summary) <= tight_n_ctx - builder.calculate_context_safety_margin(tight_n_ctx)
    assert "=Turn 5=" in prompt_no_summary
    assert "=Turn 0=" not in prompt_no_summary

    # 2. Existing summary whose story_cutoff_index > target_turn_index + 1 covers future turns -> must NOT be used.
    future_summary = "SUMMARY_COVERING_FUTURE_TURNS_0_TO_4"
    engine.update_session_narrative_story_compaction(
        story.id,
        story_cutoff_index=5,
        pre_cutoff_story_summary=future_summary,
    )
    summary_input_3 = service.load_story_summary_input(story.id, target_turn_index=3)
    full_up_to_3 = builder.build_story_summary_prompt(
        summary_input_3,
        target_turn_index=3,
        token_counter=len,
        n_ctx=N_CTX,
        max_output_tokens=0,
    )
    tight_for_3 = len(full_up_to_3) + CONTEXT_SAFETY_MARGIN_MIN_TOKENS - 350
    prompt_up_to_3 = builder.build_story_summary_prompt(
        summary_input_3,
        target_turn_index=3,
        token_counter=len,
        n_ctx=tight_for_3,
        max_output_tokens=0,
    )
    assert future_summary not in prompt_up_to_3
    assert "=Turn 3=" in prompt_up_to_3
    assert "=Turn 0=" not in prompt_up_to_3


def test_story_summary_prompt_empty_dialogue_fallback_and_edge_cases(engine):
    template = engine.create_template_narrative_with_background("World", "Desc", "Start")
    story = engine.create_session_narrative(template.id)

    # Turn 0 has no dialogues, non-empty event_summary -> falls back to event_summary.
    engine.create_session_turn(story.id, "Move 0", [], event_summary="Fallback event summary 0.")
    # Turn 1 has neither dialogues nor event_summary -> falls back to localized placeholder.
    engine.create_session_turn(story.id, "Move 1", [], event_summary="")

    service = LLMService(engine.database, language="en")
    summary_input = service.load_story_summary_input(story.id, target_turn_index=1)
    builder = service.prompt_builder

    prompt = builder.build_story_summary_prompt(
        summary_input,
        target_turn_index=1,
        token_counter=len,
        n_ctx=N_CTX,
    )
    assert "Fallback event summary 0." in prompt
    assert EN_PROMPT_PACK.story_summary_no_turn_content in prompt

    # Validation errors on bad numeric arguments and missing narrative.
    with pytest.raises(ValueError, match="target_turn_index"):
        builder.build_story_summary_prompt(summary_input, -1, len)
    with pytest.raises(ValueError, match="target_turn_index"):
        builder.build_story_summary_prompt(summary_input, True, len)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_ctx"):
        builder.build_story_summary_prompt(summary_input, 1, len, n_ctx=0)
    with pytest.raises(ValueError, match="max_output_tokens"):
        builder.build_story_summary_prompt(summary_input, 1, len, max_output_tokens=-1)
    with pytest.raises(ValueError, match="target_turn_index"):
        service.create_story_summary_prompt(story.id, -1, len)
    with pytest.raises(ResourceNotFoundError):
        service.create_story_summary_prompt(999_999, 0, len)

    # Budget too small to fit even a single turn raises InvalidOperationError.
    with pytest.raises(InvalidOperationError, match="available token budget"):
        builder.build_story_summary_prompt(
            summary_input,
            target_turn_index=1,
            token_counter=len,
            n_ctx=600,
            max_output_tokens=0,
        )

    # Narrative with no turns and no summary raises InvalidOperationError.
    empty_story = engine.create_session_narrative(template.id, title="Empty Story")
    empty_input = service.load_story_summary_input(empty_story.id, target_turn_index=1)
    with pytest.raises(InvalidOperationError, match="no turns"):
        builder.build_story_summary_prompt(empty_input, target_turn_index=1, token_counter=len)

    # Narrative with no turns <= target_turn_index but usable pre_cutoff_story_summary still succeeds.
    engine.update_session_narrative_story_compaction(
        empty_story.id,
        story_cutoff_index=2,
        pre_cutoff_story_summary="Prior story summary through turn 1.",
    )
    summary_only_prompt = service.create_story_summary_prompt(
        empty_story.id,
        target_turn_index=1,
        token_counter=len,
        n_ctx=N_CTX,
    )
    assert "Prior story summary through turn 1." in summary_only_prompt
    assert EN_PROMPT_PACK.story_summary_turns_header not in summary_only_prompt
