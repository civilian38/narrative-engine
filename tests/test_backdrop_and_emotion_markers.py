import asyncio
import json

import pytest
from pydantic import ValidationError

import narrative_engine
from narrative_engine import (
    BackdropOutput,
    DialogueOutput,
    DialogueType,
    NarrationOutput,
    StreamQueueItemType,
)
from narrative_engine.config import MAX_BACKDROP_LENGTH, MAX_EMOTION_LENGTH
from narrative_engine.domain.schemas.llm_io import StoryCreationResponse
from narrative_engine.exceptions import InvalidModelResponseError, InvalidOperationError
from narrative_engine.prompts import EN_PROMPT_PACK, KO_PROMPT_PACK
from narrative_engine.services import local_model_service
from narrative_engine.services.llm_service import LLMService
from narrative_engine.services.local_model_service import StreamJsonParser
from tests._fake_llm import (
    attach_fake_llm,
    extract_schema_title,
    make_completion,
    make_stream,
    patch_llama_server,
)


def test_public_exports_include_backdrop_output_and_stream_type():
    assert narrative_engine.BackdropOutput is BackdropOutput
    assert StreamQueueItemType.backdrop.value == "backdrop"


def test_story_and_dialogue_json_schema_require_markers_in_declaration_order():
    story_schema = StoryCreationResponse.model_json_schema()
    assert story_schema["required"] == [
        "backdrop",
        "contents",
        "event_summary",
        "new_world_situation",
        "involved_character_ids",
    ]
    assert "default" not in story_schema["properties"]["backdrop"]

    dialogue_schema = story_schema["$defs"]["DialogueOutput"]
    assert dialogue_schema["required"] == [
        "kind",
        "speaker_name",
        "speaker_id",
        "emotion",
        "content",
    ]
    assert "default" not in dialogue_schema["properties"]["emotion"]


def test_template_and_session_marker_crud_and_cloning(engine):
    # Defaults are empty lists / None.
    plain_template = engine.create_template_narrative_with_background("Plain", "World", "Start")
    assert plain_template.available_backdrops == []
    plain_tchar = engine.create_template_character_with_background(
        plain_template.id, "Solo", "Desc", "Calm"
    )
    assert plain_tchar.available_emotions == []

    # Create with marker lists (normalization: strip & deduplicate preserving order).
    template = engine.create_template_narrative_with_background(
        "Harbor",
        "Foggy port",
        "Storm incoming",
        available_backdrops=[" harbor_pier ", "lighthouse_interior", "harbor_pier"],
    )
    assert template.available_backdrops == ["harbor_pier", "lighthouse_interior"]

    tchar = engine.create_template_character_with_background(
        template.id,
        "Mira",
        "Cartographer",
        "Alert",
        available_emotions=[" neutral ", "worried", "neutral", "surprised"],
    )
    assert tchar.available_emotions == ["neutral", "worried", "surprised"]

    # Cloning template -> session copies marker lists independently.
    story = engine.create_session_narrative(
        template.id,
        current_backdrop="harbor_pier",
    )
    assert story.available_backdrops == ["harbor_pier", "lighthouse_interior"]
    assert story.current_backdrop == "harbor_pier"
    assert len(story.session_characters) == 1
    mira = story.session_characters[0]
    assert mira.available_emotions == ["neutral", "worried", "surprised"]
    assert mira.current_emotion is None

    # Updating template lists does not mutate already-created session snapshots.
    updated_template = engine.update_template_narrative(
        template.id,
        available_backdrops=["tunnel"],
    )
    assert updated_template.available_backdrops == ["tunnel"]
    updated_tchar = engine.update_template_character(
        tchar.id,
        available_emotions=["angry"],
    )
    assert updated_tchar.available_emotions == ["angry"]
    assert engine.get_session_narrative(story.id).available_backdrops == [
        "harbor_pier",
        "lighthouse_interior",
    ]
    assert engine.get_session_character(mira.id).available_emotions == [
        "neutral",
        "worried",
        "surprised",
    ]

    # Session narrative & character updates support marker lists and nullable current markers.
    updated_story = engine.update_session_narrative(
        story.id,
        available_backdrops=["harbor_pier", "cliff_top"],
        current_backdrop="cliff_top",
    )
    assert updated_story.available_backdrops == ["harbor_pier", "cliff_top"]
    assert updated_story.current_backdrop == "cliff_top"
    assert engine.update_session_narrative(story.id, current_backdrop=None).current_backdrop is None
    assert engine.update_session_narrative(story.id, current_backdrop="   ").current_backdrop is None

    direct_char = engine.create_session_character(
        story.id,
        "Doyoon",
        "Guard",
        "Watchful",
        available_emotions=["calm", "stern"],
        current_emotion="calm",
    )
    assert direct_char.available_emotions == ["calm", "stern"]
    assert direct_char.current_emotion == "calm"

    updated_char = engine.update_session_character(
        direct_char.id,
        available_emotions=["calm", "stern", "smirk"],
        current_emotion="smirk",
    )
    assert updated_char.available_emotions == ["calm", "stern", "smirk"]
    assert updated_char.current_emotion == "smirk"
    assert engine.update_session_character(direct_char.id, current_emotion=None).current_emotion is None

    # Reject explicit None on non-nullable list fields and invalid marker items.
    with pytest.raises(ValidationError):
        engine.update_template_narrative(template.id, available_backdrops=None)
    with pytest.raises(ValidationError):
        engine.update_template_character(tchar.id, available_emotions=None)
    with pytest.raises(ValidationError):
        engine.update_session_narrative(story.id, available_backdrops=None)
    with pytest.raises(ValidationError):
        engine.update_session_character(direct_char.id, available_emotions=None)
    with pytest.raises(ValidationError):
        engine.update_session_narrative(story.id, available_backdrops=["   "])
    with pytest.raises(ValidationError):
        engine.update_session_narrative(
            story.id,
            available_backdrops=["b" * (MAX_BACKDROP_LENGTH + 1)],
        )
    with pytest.raises(ValidationError):
        engine.update_session_character(
            direct_char.id,
            available_emotions=["e" * (MAX_EMOTION_LENGTH + 1)],
        )
    with pytest.raises(ValidationError):
        engine.update_session_narrative(
            story.id,
            current_backdrop="b" * (MAX_BACKDROP_LENGTH + 1),
        )
    with pytest.raises(ValidationError):
        engine.update_session_character(
            direct_char.id,
            current_emotion="e" * (MAX_EMOTION_LENGTH + 1),
        )


def test_session_turn_backdrop_and_dialogue_emotion_crud(engine):
    template = engine.create_template_narrative_with_background("Harbor", "World", "Start")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Scout", "Calm")

    turn = engine.create_session_turn(
        story.id,
        "Enter the lighthouse",
        [],
        event_summary="Alice entered the lighthouse.",
        backdrop="lighthouse_interior",
    )
    assert turn.backdrop == "lighthouse_interior"
    assert engine.list_session_turns(session_narrative_id=story.id)[0].backdrop == "lighthouse_interior"

    updated_turn = engine.update_session_turn(turn.id, backdrop="harbor_pier")
    assert updated_turn.backdrop == "harbor_pier"
    assert engine.update_session_turn(turn.id, backdrop=None).backdrop is None

    narration = engine.create_session_dialogue(
        turn.id,
        "Rain beats against the glass.",
        0,
        DialogueType.Narration,
    )
    assert narration.emotion is None

    dialogue = engine.create_session_dialogue(
        turn.id,
        "Stay close.",
        1,
        DialogueType.Dialogue,
        speaker_id=alice.id,
        emotion="worried",
    )
    assert dialogue.emotion == "worried"
    assert engine.get_session_turn(turn.id).session_dialogues[1].emotion == "worried"
    assert engine.update_session_dialogue(dialogue.id, emotion="determined").emotion == "determined"
    assert engine.update_session_dialogue(dialogue.id, emotion=None).emotion is None

    # Narration cannot have an emotion on create or update.
    with pytest.raises(ValidationError, match="Narration cannot have an emotion"):
        engine.create_session_dialogue(
            turn.id,
            "Invalid narration.",
            2,
            DialogueType.Narration,
            emotion="happy",
        )

    engine.update_session_dialogue(dialogue.id, emotion="worried")
    with pytest.raises(ValidationError, match="Narration cannot have an emotion"):
        engine.update_session_dialogue(
            dialogue.id,
            kind=DialogueType.Narration,
            speaker_id=None,
        )
    # Converting Dialogue -> Narration succeeds when emotion is cleared together.
    converted = engine.update_session_dialogue(
        dialogue.id,
        kind=DialogueType.Narration,
        speaker_id=None,
        emotion=None,
    )
    assert converted.kind == DialogueType.Narration
    assert converted.emotion is None


def test_llm_io_validates_backdrop_and_per_character_emotions():
    context = LLMService.create_validation_context(
        [1, 2],
        allowed_character_names={1: "Alice", 2: "Bob"},
        allowed_backdrops=["harbor_pier", "lighthouse"],
        allowed_character_emotions={
            1: ["neutral", "worried"],
            2: [],
        },
    )

    valid = StoryCreationResponse.model_validate(
        {
            "backdrop": "harbor_pier",
            "contents": [
                {"kind": "Narration", "content": "Fog rolls in."},
                {
                    "kind": "Dialogue",
                    "speaker_name": "Alice",
                    "speaker_id": 1,
                    "emotion": "worried",
                    "content": "Something is out there.",
                },
                {
                    "kind": "Dialogue",
                    "speaker_name": "Bob",
                    "speaker_id": 2,
                    "emotion": None,
                    "content": "Hold the lantern steady.",
                },
            ],
            "event_summary": "Alice warned Bob in the fog.",
            "new_world_situation": "Both stand watch at the pier.",
            "involved_character_ids": [1, 2],
        },
        context=context,
    )
    assert valid.backdrop == "harbor_pier"
    assert valid.contents[1].emotion == "worried"
    assert valid.contents[2].emotion is None

    # Invalid backdrop rejected (wrong value or missing/None when list is non-empty).
    for bad_backdrop in ("forest", None, ""):
        with pytest.raises(ValidationError, match="backdrop"):
            StoryCreationResponse.model_validate(
                {
                    "backdrop": bad_backdrop,
                    "contents": [{"kind": "Narration", "content": "Fog."}],
                    "event_summary": "Fog rolled in.",
                    "new_world_situation": "Foggy.",
                    "involved_character_ids": [],
                },
                context=context,
            )

    # Omitting backdrop altogether is also rejected when allowed_backdrops is non-empty.
    with pytest.raises(ValidationError, match="backdrop"):
        StoryCreationResponse.model_validate(
            {
                "contents": [{"kind": "Narration", "content": "Fog."}],
                "event_summary": "Fog rolled in.",
                "new_world_situation": "Foggy.",
                "involved_character_ids": [],
            },
            context=context,
        )

    # Alice (non-empty emotions) rejects unknown emotion or None.
    for bad_emotion in ("angry", None, ""):
        with pytest.raises(ValidationError, match="emotion"):
            DialogueOutput.model_validate(
                {
                    "kind": "Dialogue",
                    "speaker_name": "Alice",
                    "speaker_id": 1,
                    "emotion": bad_emotion,
                    "content": "Wait!",
                },
                context=context,
            )

    # Bob (empty emotions) rejects any non-null marker (cannot borrow Alice's markers).
    with pytest.raises(ValidationError, match="No allowed markers are configured"):
        DialogueOutput.model_validate(
            {
                "kind": "Dialogue",
                "speaker_name": "Bob",
                "speaker_id": 2,
                "emotion": "worried",
                "content": "Wait!",
            },
            context=context,
        )

    # Empty allowed_backdrops accepts None / "" and rejects non-empty markers.
    empty_backdrop_ctx = LLMService.create_validation_context(
        [1],
        allowed_character_names={1: "Alice"},
        allowed_backdrops=[],
        allowed_character_emotions={1: []},
    )
    parsed_empty = StoryCreationResponse.model_validate(
        {
            "backdrop": "",
            "contents": [
                {
                    "kind": "Dialogue",
                    "speaker_name": "Alice",
                    "speaker_id": 1,
                    "emotion": "",
                    "content": "Hello.",
                }
            ],
            "event_summary": "Alice greeted.",
            "new_world_situation": "Quiet.",
            "involved_character_ids": [1],
        },
        context=empty_backdrop_ctx,
    )
    assert parsed_empty.backdrop is None
    assert parsed_empty.contents[0].emotion is None

    with pytest.raises(ValidationError, match="No allowed markers are configured"):
        StoryCreationResponse.model_validate(
            {
                "backdrop": "harbor_pier",
                "contents": [{"kind": "Narration", "content": "Quiet."}],
                "event_summary": "Quiet.",
                "new_world_situation": "Quiet.",
                "involved_character_ids": [],
            },
            context=empty_backdrop_ctx,
        )


@pytest.mark.parametrize("pack", [EN_PROMPT_PACK, KO_PROMPT_PACK])
def test_story_prompt_includes_backdrop_and_emotion_markers_and_guidance(engine, pack):
    template = engine.create_template_narrative_with_background(
        "Harbor",
        "Foggy port",
        "Storm incoming",
        available_backdrops=["harbor_pier", "lighthouse"],
    )
    story = engine.create_session_narrative(
        template.id,
        current_backdrop="harbor_pier",
    )
    alice = engine.create_session_character(
        story.id,
        "Alice",
        "Scout",
        "Alert",
        available_emotions=["neutral", "worried"],
        current_emotion="worried",
    )
    bob = engine.create_session_character(
        story.id,
        "Bob",
        "Guard",
        "Calm",
    )
    engine.create_session_character_opinion(story.id, alice.id, bob.id, "Trust")
    engine.create_session_character_opinion(story.id, bob.id, alice.id, "Respect")

    llm_service = LLMService(engine.database, prompt_pack=pack)
    prompt, validation_context = llm_service.create_story_prompt_and_validation_context(
        story.id,
        "Check the lighthouse.",
    )

    assert f"{pack.world_backdrop_label}: harbor_pier" in prompt
    assert f"{pack.allowed_backdrops_label}: harbor_pier|lighthouse" in prompt
    assert f"{pack.character_emotion_label}: worried" in prompt
    assert f"{pack.character_allowed_emotions_label}: neutral|worried" in prompt
    assert f"{pack.character_allowed_emotions_label}: {pack.no_allowed_markers_label}" in prompt
    assert "`backdrop`" in prompt
    assert "`emotion`" in prompt
    assert prompt.index("`backdrop`") < prompt.index("`contents`")

    assert validation_context["allowed_backdrops"] == ["harbor_pier", "lighthouse"]
    assert validation_context["allowed_character_emotions"] == {
        alice.id: ["neutral", "worried"],
        bob.id: [],
    }


def test_stream_json_parser_yields_backdrop_before_contents_and_fails_early():
    context = LLMService.create_validation_context(
        [1],
        allowed_character_names={1: "Alice"},
        allowed_backdrops=["harbor_pier", "lighthouse"],
        allowed_character_emotions={1: ["neutral", "surprised"]},
    )
    payload = json.dumps(
        {
            "backdrop": "lighthouse",
            "contents": [
                {"kind": "Narration", "content": "The beam flickers."},
                {
                    "kind": "Dialogue",
                    "speaker_name": "Alice",
                    "speaker_id": 1,
                    "emotion": "surprised",
                    "content": "Look up!",
                },
            ],
            "event_summary": "The lighthouse beam flickered.",
            "new_world_situation": "The lighthouse is lit.",
            "involved_character_ids": [1],
        }
    )

    # Stream one character at a time to test chunk-boundary safety.
    parser = StreamJsonParser(context)
    yielded = []
    for ch in payload:
        yielded.extend(parser.stream_in(ch))
    result = parser.finish()

    assert len(yielded) == 3
    assert yielded[0] == BackdropOutput(backdrop="lighthouse")
    assert isinstance(yielded[1], NarrationOutput)
    assert isinstance(yielded[2], DialogueOutput)
    assert yielded[2].emotion == "surprised"
    assert result.backdrop == "lighthouse"

    # When backdrop is null (allowed_backdrops=[]), no BackdropOutput is yielded.
    empty_ctx = LLMService.create_validation_context(
        [1],
        allowed_character_names={1: "Alice"},
        allowed_backdrops=[],
        allowed_character_emotions={1: []},
    )
    empty_payload = json.dumps(
        {
            "backdrop": None,
            "contents": [{"kind": "Narration", "content": "Quiet."}],
            "event_summary": "Quiet.",
            "new_world_situation": "Quiet.",
            "involved_character_ids": [],
        }
    )
    parser_empty = StreamJsonParser(empty_ctx)
    yielded_empty = list(parser_empty.stream_in(empty_payload))
    assert len(yielded_empty) == 1
    assert isinstance(yielded_empty[0], NarrationOutput)
    assert parser_empty.finish().backdrop is None

    # Invalid backdrop fails immediately at the comma before `contents` arrives.
    parser_bad_backdrop = StreamJsonParser(context)
    with pytest.raises(InvalidModelResponseError, match="invalid story backdrop"):
        list(parser_bad_backdrop.stream_in('{"backdrop": "unknown_room",'))

    # Invalid dialogue emotion fails mid-stream on the Dialogue object.
    parser_bad_emotion = StreamJsonParser(context)
    first_items = list(
        parser_bad_emotion.stream_in('{"backdrop": "lighthouse", "contents": [')
    )
    assert first_items == [BackdropOutput(backdrop="lighthouse")]
    with pytest.raises(InvalidModelResponseError, match="invalid story content"):
        list(
            parser_bad_emotion.stream_in(
                '{"kind": "Dialogue", "speaker_name": "Alice", "speaker_id": 1, '
                '"emotion": "furious", "content": "No!"}'
            )
        )


def test_end_to_end_story_stream_retries_invalid_markers_and_persists_state(
    engine,
    monkeypatch,
):
    template = engine.create_template_narrative_with_background(
        "Harbor",
        "Foggy port",
        "Storm incoming",
        available_backdrops=["harbor_pier", "lighthouse_interior"],
    )
    engine.create_template_character_with_background(
        template.id,
        "Alice",
        "Scout",
        "Calm",
        available_emotions=["neutral", "worried", "relieved"],
    )
    engine.create_template_character_with_background(
        template.id,
        "Bob",
        "Guard",
        "Watchful",
        available_emotions=[],
    )
    story = engine.create_session_narrative(template.id)
    alice, bob = story.session_characters
    engine.create_session_character_opinion(story.id, alice.id, bob.id, "Trust")
    engine.create_session_character_opinion(story.id, bob.id, alice.id, "Respect")

    story_attempts = 0
    captured_story_prompts: list[str] = []

    async def fake_create(**kwargs):
        nonlocal story_attempts
        prompt = kwargs["messages"][0]["content"]
        if kwargs.get("stream"):
            story_attempts += 1
            captured_story_prompts.append(prompt)
            if story_attempts == 1:
                # Attempt 1: invalid backdrop -> should fail early and retry.
                return make_stream(
                    [
                        '{"backdrop":"invalid_place",',
                        '"contents":[{"kind":"Narration","content":"Ignored."}],'
                        '"event_summary":"x","new_world_situation":"x","involved_character_ids":[]}',
                    ]
                )
            if story_attempts == 2:
                # Attempt 2: valid backdrop, but Alice uses an invalid emotion -> retry.
                return make_stream(
                    [
                        '{"backdrop":"lighthouse_interior",',
                        '"contents":[',
                        json.dumps(
                            {
                                "kind": "Dialogue",
                                "speaker_name": "Alice",
                                "speaker_id": alice.id,
                                "emotion": "furious",
                                "content": "Watch out!",
                            }
                        ),
                        '],"event_summary":"x","new_world_situation":"x",'
                        f'"involved_character_ids":[{alice.id}]}}',
                    ]
                )
            # Attempt 3: valid backdrop + Alice speaks twice with changing emotions + Bob speaks with None.
            payload = json.dumps(
                {
                    "backdrop": "lighthouse_interior",
                    "contents": [
                        {"kind": "Narration", "content": "The door creaks open."},
                        {
                            "kind": "Dialogue",
                            "speaker_name": "Alice",
                            "speaker_id": alice.id,
                            "emotion": "worried",
                            "content": "Is anyone here?",
                        },
                        {
                            "kind": "Dialogue",
                            "speaker_name": "Bob",
                            "speaker_id": bob.id,
                            "emotion": None,
                            "content": "Clear on the lower stairs.",
                        },
                        {
                            "kind": "Dialogue",
                            "speaker_name": "Alice",
                            "speaker_id": alice.id,
                            "emotion": "relieved",
                            "content": "Good, then let's check the lamp room.",
                        },
                    ],
                    "event_summary": "Alice and Bob entered the lighthouse and confirmed the stairs were clear.",
                    "new_world_situation": "Inside the lighthouse.",
                    "involved_character_ids": [alice.id],
                }
            )
            return make_stream([payload[:40], payload[40:120], payload[120:]])

        assert extract_schema_title(kwargs) == "CharacterUpdateResponse"
        return make_completion(
            json.dumps(
                {
                    "new_memory": "Entered the lighthouse with Bob.",
                    "opinion_alter": {"alter_data": []},
                    "new_status": "Focused on the lamp room.",
                }
            )
        )

    patch_llama_server(monkeypatch)
    service = local_model_service.LocalModelService(
        database=engine.database,
        model_path="unused.gguf",
        n_gpu_layers=0,
        n_ctx=100_000,
    )
    attach_fake_llm(
        service,
        create=fake_create,
        count_tokens=lambda text: len(text.encode("utf-8")),
    )

    async def run():
        await service.start()
        try:
            events = [
                event
                async for event in service.stream_story_creation(
                    story.id, "Go inside the lighthouse."
                )
            ]
            await service.join_task_queue()
            return events
        finally:
            await service.stop()

    events = asyncio.run(run())

    assert story_attempts == 3
    assert "invalid_place" in captured_story_prompts[1]
    assert "furious" in captured_story_prompts[2]

    # Verify streamed event sequence: retry -> backdrop+retry -> backdrop + 4 contents + done.
    assert [e.type for e in events] == [
        StreamQueueItemType.error_retry,
        StreamQueueItemType.backdrop,
        StreamQueueItemType.error_retry,
        StreamQueueItemType.backdrop,
        StreamQueueItemType.content,
        StreamQueueItemType.content,
        StreamQueueItemType.content,
        StreamQueueItemType.content,
        StreamQueueItemType.done,
    ]
    assert events[3].content == BackdropOutput(backdrop="lighthouse_interior")
    assert events[5].content.emotion == "worried"
    assert events[6].content.emotion is None
    assert events[7].content.emotion == "relieved"

    done_turn = events[-1].content
    assert done_turn.backdrop == "lighthouse_interior"
    assert [d.emotion for d in done_turn.session_dialogues] == [
        None,
        "worried",
        None,
        "relieved",
    ]

    # Verify DB persistence across SessionNarrative, SessionTurn, SessionDialogue, SessionCharacter.
    persisted_story = engine.get_session_narrative(story.id)
    assert persisted_story.current_backdrop == "lighthouse_interior"

    persisted_turn = engine.get_session_turn(done_turn.id)
    assert persisted_turn.backdrop == "lighthouse_interior"
    assert [d.emotion for d in persisted_turn.session_dialogues] == [
        None,
        "worried",
        None,
        "relieved",
    ]

    # Alice spoke twice (worried -> relieved), so current_emotion reflects her last dialogue.
    assert engine.get_session_character(alice.id).current_emotion == "relieved"
    # Bob had no emotions configured, so current_emotion stays None.
    assert engine.get_session_character(bob.id).current_emotion is None


def test_push_story_creation_result_rejects_unconfigured_markers_at_db_boundary(engine):
    template = engine.create_template_narrative_with_background(
        "Harbor",
        "World",
        "Before",
        available_backdrops=["harbor_pier"],
    )
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(
        story.id,
        "Alice",
        "Scout",
        "Calm",
        available_emotions=["neutral"],
    )

    # Construct a StoryCreationResponse validated with a stale context that no longer matches DB.
    stale_story_result = StoryCreationResponse.model_validate(
        {
            "backdrop": "old_room",
            "contents": [
                {
                    "kind": "Dialogue",
                    "speaker_name": "Alice",
                    "speaker_id": alice.id,
                    "emotion": "neutral",
                    "content": "Hello.",
                }
            ],
            "event_summary": "Alice spoke.",
            "new_world_situation": "After.",
            "involved_character_ids": [alice.id],
        },
        context=LLMService.create_validation_context(
            [alice.id],
            allowed_character_names={alice.id: "Alice"},
            allowed_backdrops=["old_room"],
            allowed_character_emotions={alice.id: ["neutral"]},
        ),
    )

    with pytest.raises(InvalidOperationError, match="available_backdrops"):
        LLMService(engine.database).push_story_creation_result(
            story.id,
            "Look around.",
            stale_story_result,
        )
    assert engine.list_session_turns(session_narrative_id=story.id) == []
