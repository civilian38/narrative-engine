import asyncio
from dataclasses import replace
import json
import re

import pytest

from narrative_engine.config import (
    DEFAULT_LANGUAGE,
    MAX_CHARACTER_STATUS_LENGTH,
    MAX_MEMORY_LENGTH,
    MAX_OPINION_LENGTH,
    MAX_TOKENS,
    MAX_TURN_EVENT_SUMMARY_LENGTH,
    MAX_WORLD_SITUATION_LENGTH,
    N_CTX,
    RECENT_FULL_TURNS_COUNT,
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
from narrative_engine.exceptions import ConfigurationError, InvalidOperationError
from narrative_engine.prompts import (
    EN_PROMPT_PACK,
    KO_PROMPT_PACK,
    PromptPack,
    list_supported_languages,
)
from narrative_engine.services.llm_service import LLMService


def _create_engine(tmp_path, monkeypatch, **kwargs) -> NarrativeEngine:
    monkeypatch.setattr(
        "narrative_engine.services.local_model_service.Llama",
        lambda **_: None,
    )
    monkeypatch.setattr(
        "narrative_engine.engine.resolve_model_path",
        lambda **_: str(tmp_path / "test-model.gguf"),
    )
    engine = NarrativeEngine(
        db_path=str(tmp_path / "test_narrative.db"),
        repo_id="test/model",
        **kwargs,
    )
    engine.initialize()
    return engine


def _seed_two_character_session(engine: NarrativeEngine):
    template = engine.create_template_narrative(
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
        engine.close()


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
        engine.close()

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
    template = engine.create_template_narrative("World", "Desc", "Start")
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

    template = engine.create_template_narrative("Mist Harbor", "Foggy port.", "Dark night.")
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
    template = engine.create_template_narrative("Mist Harbor", "Foggy port.", "Dark night.")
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
    template = engine.create_template_narrative("World", "Desc", "Start")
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
    engine = _create_engine(tmp_path, monkeypatch, language="ko")
    try:
        story, alice, bob = _seed_two_character_session(engine)
        captured_prompts: list[str] = []

        class RetryFakeLlama:
            def __init__(self):
                self.story_calls = 0

            def create_chat_completion(self, **kwargs):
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
                    return iter([{"choices": [{"delta": {"content": payload}}]}])

                character_payload = json.dumps(
                    {
                        "new_status": "긴장한 채 안으로 들어선다.",
                        "new_memory": "등대 문이 열리는 순간을 지켜봤다.",
                        "opinion_alter": {"alter_data": []},
                    }
                )
                return {"choices": [{"message": {"content": character_payload}}]}

        engine.local_model_service.llm = RetryFakeLlama()

        async def collect():
            return [
                event
                async for event in engine.stream_story_creation(
                    story.id,
                    "등대 문을 연다.",
                )
            ]

        events = asyncio.run(collect())
        assert any(e.type == StreamQueueItemType.error_retry for e in events)
        assert events[-1].type == StreamQueueItemType.done
        # Second story call must include Korean retry feedback.
        assert "이전 JSON 응답이 스키마 검증에 실패했다." in captured_prompts[1]
    finally:
        engine.close()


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

    captured_llama_kwargs: dict = {}

    def fake_llama(**kwargs):
        captured_llama_kwargs.update(kwargs)
        return None

    monkeypatch.setattr(
        "narrative_engine.services.local_model_service.Llama",
        fake_llama,
    )
    monkeypatch.setattr(
        "narrative_engine.engine.resolve_model_path",
        lambda **_: str(tmp_path / "test-model.gguf"),
    )
    engine = NarrativeEngine(
        db_path=str(tmp_path / "defaults.db"),
        repo_id="test/model",
    )
    try:
        assert captured_llama_kwargs["n_ctx"] == 32768
        assert engine.local_model_service.max_tokens == 4096
    finally:
        engine.close()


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
    engine = _create_engine(tmp_path, monkeypatch, language="ko")
    try:
        story, alice, _ = _seed_two_character_session(engine)
        captured_prompts: list[str] = []

        class KoLengthFakeLlama:
            def __init__(self):
                self.story_calls = 0
                self.char_calls = 0

            def create_chat_completion(self, **kwargs):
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
                    return iter([{"choices": [{"delta": {"content": payload}}]}])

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
                return {"choices": [{"message": {"content": character_payload}}]}

        engine.local_model_service.llm = KoLengthFakeLlama()

        async def collect():
            return [
                event
                async for event in engine.stream_story_creation(
                    story.id,
                    "등대 문을 연다.",
                )
            ]

        events = asyncio.run(collect())
        assert any(e.type == StreamQueueItemType.error_retry for e in events)
        assert events[-1].type == StreamQueueItemType.done
        # Story retry feedback must cite Korean limit (200).
        assert f"at most {KO_PROMPT_PACK.max_turn_event_summary_length} characters" in captured_prompts[1]
        # Character update retry feedback must cite Korean memory limit (250).
        assert f"at most {KO_PROMPT_PACK.max_memory_length} characters" in captured_prompts[3]
    finally:
        engine.close()


@pytest.mark.parametrize("language", ["en", "ko"])
def test_story_cutoff_index_and_pre_cutoff_story_summary_in_prompts(
    engine,
    language,
):
    template = engine.create_template_narrative("Mist Harbor", "Foggy port.", "Dark night.")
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
    template = engine.create_template_narrative("Mist Harbor", "Foggy port.", "Dark night.")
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
