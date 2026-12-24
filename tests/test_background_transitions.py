import asyncio
import json

import pytest
from pydantic import ValidationError

from narrative_engine import (
    InvalidOperationError,
    NarrativeEngine,
    StreamQueueItemType,
    TemplateCharacterBackgroundGraphSpec,
    TemplateNarrativeBackgroundGraphSpec,
)
from narrative_engine.config import (
    BACKGROUND_TRANSITION_OUTPUT_TOKENS,
    BACKGROUND_TRANSITION_TEMPERATURE,
)
from narrative_engine.domain.schemas.llm_io import (
    BackgroundTransitionResponse,
    CharacterUpdateResponse,
    LLMDialogueOutput,
    NarrationOutput,
    OpinionAlter,
    OpinionAlterList,
    StayBackgroundDecision,
    StoryCreationResponse,
    TransitionBackgroundDecision,
)
from narrative_engine.prompts.locales import EN_PROMPT_PACK, KO_PROMPT_PACK
from narrative_engine.services.llm_service import LLMService
from tests._fake_llm import (
    attach_fake_llm,
    extract_schema_title,
    make_completion,
    make_stream,
    patch_llama_server,
)


def _create_branching_session(engine: NarrativeEngine):
    """Create a session with branching narrative and two branching characters."""
    template = engine.create_template_narrative(
        name="Harbor Conspiracy",
        initial_situation="Fog blankets the harbor pier.",
    )
    engine.create_template_narrative_background_graph(
        template.id,
        TemplateNarrativeBackgroundGraphSpec.builder()
        .add_background(
            "prologue",
            "A foggy port town under quiet curfew.",
            available_backdrops=["pier", "shared_alley"],
            is_initial=True,
        )
        .add_background(
            "conspiracy",
            "SECRET_NARRATIVE_TARGET_PROSE: The guard captain runs the smuggling ring.",
            available_backdrops=["warehouse", "shared_alley"],
        )
        .add_background(
            "ending_escape",
            "SECRET_ENDING_PROSE: The truth is exposed and the harbor opens.",
            available_backdrops=["open_sea"],
        )
        .add_transition(
            "prologue",
            "conspiracy",
            "The protagonist uncovers the hidden ledger inside the lighthouse cellar.",
        )
        .add_transition(
            "conspiracy",
            "ending_escape",
            "The protagonist delivers the ledger to the royal inspector.",
        )
        .build(),
    )

    t_alice = engine.create_template_character(template.id, "Alice", "Alert at the pier.")
    engine.create_template_character_background_graph(
        t_alice.id,
        TemplateCharacterBackgroundGraphSpec.builder()
        .add_background(
            "undercover",
            "Alice works undercover as a quiet harbor clerk.",
            available_emotions=["calm", "tense"],
            is_initial=True,
        )
        .add_background(
            "exposed",
            "SECRET_ALICE_TARGET_PROSE: Alice's cover is blown and she acts openly as an inspector.",
            available_emotions=["angry", "tense"],
        )
        .add_transition(
            "undercover",
            "exposed",
            "Alice reveals her royal inspector badge or her undercover identity is exposed.",
        )
        .build(),
    )

    t_bob = engine.create_template_character(template.id, "Bob", "Guarding the dock.")
    engine.create_template_character_background_graph(
        t_bob.id,
        TemplateCharacterBackgroundGraphSpec.builder()
        .add_background(
            "loyal_guard",
            "Bob faithfully obeys the harbor captain.",
            available_emotions=["smile", "stoic"],
            is_initial=True,
        )
        .add_background(
            "defector",
            "SECRET_BOB_TARGET_PROSE: Bob turns against the captain to help the protagonist.",
            available_emotions=["shocked", "determined"],
        )
        .add_transition(
            "loyal_guard",
            "defector",
            "Bob learns the captain betrayed his crew and decides to defect.",
        )
        .build(),
    )

    session = engine.create_session_narrative(template.id)
    alice, bob = session.session_characters
    engine.create_session_character_opinion(session.id, alice.id, bob.id, "Cautious of Bob.")
    engine.create_session_character_opinion(session.id, bob.id, alice.id, "Thinks Alice is just a clerk.")

    narrative_bgs = {
        bg.name: bg for bg in engine.list_session_narrative_backgrounds(session.id)
    }
    alice_bgs = {
        bg.name: bg for bg in engine.list_session_character_backgrounds(alice.id)
    }
    bob_bgs = {
        bg.name: bg for bg in engine.list_session_character_backgrounds(bob.id)
    }
    return session, alice, bob, narrative_bgs, alice_bgs, bob_bgs


# ==============================================================================
# 1. Schema & Validation Context Tests
# ==============================================================================


def test_background_transition_response_stay_and_valid_transition():
    context = {"allowed_target_backgrounds": {20: "conspiracy", 21: "ending_escape"}}

    stay = BackgroundTransitionResponse.model_validate_json(
        json.dumps({"decision": {"action": "stay"}}),
        context=context,
    )
    assert isinstance(stay.decision, StayBackgroundDecision)
    assert stay.decision.action == "stay"

    # Stay also validates cleanly without needing allowed_target_backgrounds.
    stay_no_ctx = BackgroundTransitionResponse.model_validate_json(
        json.dumps({"decision": {"action": "stay"}})
    )
    assert isinstance(stay_no_ctx.decision, StayBackgroundDecision)

    transition = BackgroundTransitionResponse.model_validate_json(
        json.dumps(
            {
                "decision": {
                    "action": "transition",
                    "target_background_name": "conspiracy",
                    "target_background_id": 20,
                }
            }
        ),
        context=context,
    )
    assert isinstance(transition.decision, TransitionBackgroundDecision)
    assert transition.decision.target_background_id == 20
    assert transition.decision.target_background_name == "conspiracy"


def test_background_transition_response_rejects_invalid_id_name_mismatch_and_missing_context():
    context = {"allowed_target_backgrounds": {20: "conspiracy"}}

    with pytest.raises(ValidationError, match="Invalid target_background_id 999"):
        BackgroundTransitionResponse.model_validate_json(
            json.dumps(
                {
                    "decision": {
                        "action": "transition",
                        "target_background_name": "conspiracy",
                        "target_background_id": 999,
                    }
                }
            ),
            context=context,
        )

    with pytest.raises(ValidationError, match="does not match target_background_id 20"):
        BackgroundTransitionResponse.model_validate_json(
            json.dumps(
                {
                    "decision": {
                        "action": "transition",
                        "target_background_name": "wrong_name",
                        "target_background_id": 20,
                    }
                }
            ),
            context=context,
        )

    with pytest.raises(InvalidOperationError, match="allowed_target_backgrounds"):
        BackgroundTransitionResponse.model_validate_json(
            json.dumps(
                {
                    "decision": {
                        "action": "transition",
                        "target_background_name": "conspiracy",
                        "target_background_id": 20,
                    }
                }
            )
        )

    with pytest.raises(ValidationError):
        BackgroundTransitionResponse.model_validate_json(
            json.dumps({"decision": {"action": "stay", "target_background_id": None}}),
            context=context,
        )


# ==============================================================================
# 2. Prompt Prefix Sharing, Target Prose Omission, and In-Memory Merge Tests
# ==============================================================================


@pytest.mark.parametrize(
    ("language", "pack"),
    [("en", EN_PROMPT_PACK), ("ko", KO_PROMPT_PACK)],
)
def test_transition_prompts_share_identical_prefix_omit_target_prose_and_merge_updates(
    engine,
    language,
    pack,
):
    session, alice, bob, narrative_bgs, alice_bgs, _ = _create_branching_session(engine)
    llm_service = LLMService(engine.database, language=language)

    story_result = StoryCreationResponse.model_construct(
        backdrop="pier",
        contents=[
            NarrationOutput(kind="Narration", content="Alice uncovers the ledger in the cellar."),
            LLMDialogueOutput.model_construct(
                kind="Dialogue",
                speaker_name="Alice",
                speaker_id=alice.id,
                emotion="tense",
                content="Look at this ledger. I am a royal inspector.",
            ),
        ],
        event_summary="Alice found the cellar ledger and revealed her inspector badge.",
        new_world_situation="The smuggling ledger is now exposed in the lighthouse cellar.",
        involved_character_ids=[alice.id, bob.id],
    )
    alice_update = CharacterUpdateResponse.model_construct(
        new_memory="I showed my inspector badge because the ledger proved the captain's guilt.",
        opinion_alter=OpinionAlterList(
            alter_data=[
                OpinionAlter.model_construct(
                    target_character_name="Bob",
                    target_character_id=bob.id,
                    new_opinion="Bob seems shaken and might side with me now.",
                )
            ]
        ),
        new_status="Openly confronting the smuggling conspiracy as a royal inspector.",
    )

    narrative_prepared = llm_service.create_narrative_transition_prompt_and_validation_context(
        session.id,
        story_result,
    )
    alice_prepared = llm_service.create_character_transition_prompt_and_validation_context(
        alice.id,
        story_result,
        alice_update,
    )
    assert narrative_prepared is not None
    assert alice_prepared is not None

    narrative_prompt, narrative_ctx = narrative_prepared
    alice_prompt, alice_ctx = alice_prepared

    # Shared prefix must be byte-for-byte identical for KV prefix caching.
    narrative_prefix, narrative_tail = narrative_prompt.split(
        pack.narrative_transition_target_header, maxsplit=1
    )
    alice_prefix, alice_tail = alice_prompt.split(
        pack.character_transition_target_header, maxsplit=1
    )
    assert narrative_prefix == alice_prefix
    assert story_result.event_summary in narrative_prefix
    assert story_result.new_world_situation in narrative_prefix

    # Candidate name(id) and condition must appear, but target background prose must NOT leak.
    conspiracy = narrative_bgs["conspiracy"]
    exposed = alice_bgs["exposed"]
    assert f"conspiracy(id:{conspiracy.id})" in narrative_tail
    assert "hidden ledger" in narrative_tail
    assert "SECRET_NARRATIVE_TARGET_PROSE" not in narrative_prompt

    assert f"exposed(id:{exposed.id})" in alice_tail
    assert "royal inspector badge" in alice_tail
    assert "SECRET_ALICE_TARGET_PROSE" not in alice_prompt

    # Character transition prompt must include in-memory Step-2 updates before DB commit.
    assert alice_update.new_memory in alice_tail
    assert alice_update.new_status in alice_tail
    assert "Bob seems shaken and might side with me now." in alice_tail

    assert narrative_ctx is not None
    assert narrative_ctx["allowed_target_backgrounds"] == {conspiracy.id: "conspiracy"}
    assert alice_ctx is not None
    assert alice_ctx["allowed_target_backgrounds"] == {exposed.id: "exposed"}


def test_transition_prompt_helpers_return_none_when_no_outgoing_transitions(engine):
    template = engine.create_template_narrative_with_background(
        "Static World",
        "Nothing changes here.",
        "Calm noon.",
    )
    engine.create_template_character_with_background(
        template.id,
        "Mira",
        "Quiet merchant.",
        "Relaxed.",
    )
    session = engine.create_session_narrative(template.id)
    mira = session.session_characters[0]

    llm_service = LLMService(engine.database)
    story_result = StoryCreationResponse.model_construct(
        backdrop=None,
        contents=[NarrationOutput(kind="Narration", content="A quiet breeze blows.")],
        event_summary="A quiet breeze blew.",
        new_world_situation="Still calm.",
        involved_character_ids=[mira.id],
    )
    mira_update = CharacterUpdateResponse.model_construct(
        new_memory="Nothing unusual happened.",
        opinion_alter=OpinionAlterList(alter_data=[]),
        new_status="Still relaxed.",
    )

    assert (
        llm_service.create_narrative_transition_prompt_and_validation_context(
            session.id,
            story_result,
        )
        is None
    )
    assert (
        llm_service.create_character_transition_prompt_and_validation_context(
            mira.id,
            story_result,
            mira_update,
        )
        is None
    )


# ==============================================================================
# 3. Atomic DB Persistence & Marker Hygiene Tests
# ==============================================================================


def test_push_story_and_character_updates_preserves_pre_transition_snapshots_and_cleans_markers(
    engine,
):
    session, alice, bob, narrative_bgs, alice_bgs, bob_bgs = _create_branching_session(engine)
    llm_service = LLMService(engine.database)

    story_result = StoryCreationResponse.model_construct(
        backdrop="pier",
        contents=[
            LLMDialogueOutput.model_construct(
                kind="Dialogue",
                speaker_name="Alice",
                speaker_id=alice.id,
                emotion="tense",
                content="The ledger exposes everything.",
            ),
            LLMDialogueOutput.model_construct(
                kind="Dialogue",
                speaker_name="Bob",
                speaker_id=bob.id,
                emotion="smile",
                content="Wait—that's the captain's signature!",
            ),
        ],
        event_summary="Alice showed Bob the captain's ledger at the pier.",
        new_world_situation="The conspiracy is out in the open.",
        involved_character_ids=[alice.id, bob.id],
    )
    alice_update = CharacterUpdateResponse.model_construct(
        new_memory="Revealed my badge and the ledger.",
        opinion_alter=OpinionAlterList(alter_data=[]),
        new_status="Acting openly as inspector.",
    )
    bob_update = CharacterUpdateResponse.model_construct(
        new_memory="Saw the captain's betrayal in the ledger.",
        opinion_alter=OpinionAlterList(alter_data=[]),
        new_status="Decided to defect from the captain.",
    )

    persisted_turn = llm_service.push_story_and_character_updates(
        session.id,
        "Show the ledger to Bob",
        story_result,
        [(alice.id, alice_update), (bob.id, bob_update)],
        narrative_next_background_id=narrative_bgs["conspiracy"].id,
        character_next_background_ids={
            alice.id: alice_bgs["exposed"].id,
            bob.id: bob_bgs["defector"].id,
        },
    )

    # Historical turn and dialogue snapshots must preserve PRE-transition backgrounds and markers.
    assert persisted_turn.background_id == narrative_bgs["prologue"].id
    assert persisted_turn.background_name == "prologue"
    assert persisted_turn.backdrop == "pier"
    assert len(persisted_turn.session_dialogues) == 2
    assert persisted_turn.session_dialogues[0].speaker_background_id == alice_bgs["undercover"].id
    assert persisted_turn.session_dialogues[0].speaker_background_name == "undercover"
    assert persisted_turn.session_dialogues[0].emotion == "tense"
    assert persisted_turn.session_dialogues[1].speaker_background_id == bob_bgs["loyal_guard"].id
    assert persisted_turn.session_dialogues[1].speaker_background_name == "loyal_guard"
    assert persisted_turn.session_dialogues[1].emotion == "smile"

    # Active session narrative and characters must now point to POST-transition backgrounds.
    updated_session = engine.get_session_narrative(session.id)
    assert updated_session.background_id == narrative_bgs["conspiracy"].id
    assert updated_session.background.name == "conspiracy"
    # "pier" is NOT allowed in conspiracy(["warehouse", "shared_alley"]) -> cleared to None.
    assert updated_session.current_backdrop is None

    updated_alice = engine.get_session_character(alice.id)
    assert updated_alice.background_id == alice_bgs["exposed"].id
    # "tense" IS allowed in exposed(["angry", "tense"]) -> preserved.
    assert updated_alice.current_emotion == "tense"

    updated_bob = engine.get_session_character(bob.id)
    assert updated_bob.background_id == bob_bgs["defector"].id
    # "smile" is NOT allowed in defector(["shocked", "determined"]) -> cleared to None.
    assert updated_bob.current_emotion is None


def test_invalid_background_transition_rolls_back_entire_turn_transaction(engine):
    session, alice, _, narrative_bgs, _, _ = _create_branching_session(engine)
    llm_service = LLMService(engine.database)

    story_result = StoryCreationResponse.model_construct(
        backdrop="pier",
        contents=[NarrationOutput(kind="Narration", content="Alice looks around.")],
        event_summary="Alice surveyed the pier.",
        new_world_situation="Still foggy.",
        involved_character_ids=[alice.id],
    )
    alice_update = CharacterUpdateResponse.model_construct(
        new_memory="Checked the pier.",
        opinion_alter=OpinionAlterList(alter_data=[]),
        new_status="Still alert.",
    )

    # prologue -> ending_escape has NO direct transition edge; entire transaction must roll back.
    with pytest.raises(InvalidOperationError, match="No outgoing narrative background transition"):
        llm_service.push_story_and_character_updates(
            session.id,
            "Skip straight to ending",
            story_result,
            [(alice.id, alice_update)],
            narrative_next_background_id=narrative_bgs["ending_escape"].id,
        )

    assert engine.list_session_turns(session_narrative_id=session.id) == []
    assert engine.list_session_character_memories_for_character(alice.id) == []
    reloaded = engine.get_session_narrative(session.id)
    assert reloaded.background_id == narrative_bgs["prologue"].id
    assert reloaded.situation == "Fog blankets the harbor pier."
    assert engine.get_session_character(alice.id).status == "Alert at the pier."


# ==============================================================================
# 4. End-to-End LocalModelService Pipeline, Concurrency, Retry & Rollback Tests
# ==============================================================================


def test_fast_path_skips_transition_llm_calls_when_no_outgoing_transitions(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "narrative_engine.engine.resolve_model_path",
        lambda **kwargs: str(tmp_path / "test-model.gguf"),
    )
    patch_llama_server(monkeypatch)
    engine = NarrativeEngine(db_path=str(tmp_path / "fast_path.db"), repo_id="test/model")

    schema_calls: list[str] = []

    async def _run():
        await engine.initialize()
        try:
            template = engine.create_template_narrative_with_background(
                "Static Harbor",
                "Calm harbor.",
                "Quiet morning.",
            )
            engine.create_template_character_with_background(
                template.id,
                "Mira",
                "Harbor merchant.",
                "Calm.",
            )
            session = engine.create_session_narrative(template.id)
            mira = session.session_characters[0]

            async def fake_create(**kwargs):
                title = extract_schema_title(kwargs)
                schema_calls.append(title)
                if kwargs.get("stream"):
                    return make_stream(
                        [
                            json.dumps(
                                {
                                    "backdrop": None,
                                    "contents": [
                                        {
                                            "kind": "Dialogue",
                                            "speaker_name": "Mira",
                                            "speaker_id": mira.id,
                                            "emotion": None,
                                            "content": "Good morning.",
                                        }
                                    ],
                                    "event_summary": "Mira greeted the traveler.",
                                    "new_world_situation": "Morning continues calmly.",
                                    "involved_character_ids": [mira.id],
                                }
                            )
                        ]
                    )
                if title == "CharacterUpdateResponse":
                    return make_completion(
                        json.dumps(
                            {
                                "new_memory": "Greeted a traveler.",
                                "opinion_alter": {"alter_data": []},
                                "new_status": "Cheerful.",
                            }
                        )
                    )
                raise AssertionError(f"Unexpected LLM schema call: {title}")

            attach_fake_llm(
                engine.local_model_service,
                create=fake_create,
                count_tokens=lambda text: len(text.split()),
            )

            events = [
                item async for item in engine.stream_story_creation(session.id, "Say hello")
            ]
            assert events[-1].type == StreamQueueItemType.done
        finally:
            await engine.close()

    asyncio.run(_run())
    assert schema_calls == ["StoryCreationResponse", "CharacterUpdateResponse"]


def test_narrative_transition_runs_when_no_characters_involved(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "narrative_engine.engine.resolve_model_path",
        lambda **kwargs: str(tmp_path / "test-model.gguf"),
    )
    patch_llama_server(monkeypatch)
    engine = NarrativeEngine(db_path=str(tmp_path / "solo_narrative.db"), repo_id="test/model")

    async def _run():
        await engine.initialize()
        try:
            session, _, _, narrative_bgs, _, _ = _create_branching_session(engine)
            conspiracy = narrative_bgs["conspiracy"]
            transition_calls: list[dict] = []

            async def fake_create(**kwargs):
                title = extract_schema_title(kwargs)
                if kwargs.get("stream"):
                    return make_stream(
                        [
                            json.dumps(
                                {
                                    "backdrop": "pier",
                                    "contents": [
                                        {
                                            "kind": "Narration",
                                            "content": "The protagonist finds the ledger alone in the cellar.",
                                        }
                                    ],
                                    "event_summary": "The protagonist uncovered the ledger in the lighthouse cellar.",
                                    "new_world_situation": "The smuggling ledger is discovered.",
                                    "involved_character_ids": [],
                                }
                            )
                        ]
                    )
                if title == "BackgroundTransitionResponse":
                    transition_calls.append(kwargs)
                    return make_completion(
                        json.dumps(
                            {
                                "decision": {
                                    "action": "transition",
                                    "target_background_name": "conspiracy",
                                    "target_background_id": conspiracy.id,
                                }
                            }
                        )
                    )
                raise AssertionError(f"Unexpected LLM schema call: {title}")

            attach_fake_llm(
                engine.local_model_service,
                create=fake_create,
                count_tokens=lambda text: len(text.split()),
            )

            events = [
                item
                async for item in engine.stream_story_creation(
                    session.id, "Search the cellar alone"
                )
            ]
            assert events[-1].type == StreamQueueItemType.done
            assert len(transition_calls) == 1
            assert engine.get_session_narrative(session.id).background_id == conspiracy.id
            assert events[-1].content.background_id == narrative_bgs["prologue"].id
        finally:
            await engine.close()

    asyncio.run(_run())


def test_two_turn_transitions_retry_name_mismatch_and_verify_thinking_params(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "narrative_engine.engine.resolve_model_path",
        lambda **kwargs: str(tmp_path / "test-model.gguf"),
    )
    patch_llama_server(monkeypatch)
    engine = NarrativeEngine(
        db_path=str(tmp_path / "two_turn.db"),
        repo_id="test/model",
        n_ctx=8192,
        max_tokens=1024,
        max_concurrency=4,
    )

    async def _run():
        await engine.initialize()
        try:
            session, alice, _, narrative_bgs, alice_bgs, _ = _create_branching_session(engine)
            conspiracy = narrative_bgs["conspiracy"]
            exposed = alice_bgs["exposed"]

            turn_num = 0
            narrative_transition_attempts = 0
            transition_kwargs_log: list[dict] = []
            turn2_story_prompt: str | None = None

            async def fake_create(**kwargs):
                nonlocal turn_num, narrative_transition_attempts, turn2_story_prompt
                prompt = kwargs["messages"][0]["content"]
                title = extract_schema_title(kwargs)

                if kwargs.get("stream"):
                    turn_num += 1
                    if turn_num == 1:
                        return make_stream(
                            [
                                json.dumps(
                                    {
                                        "backdrop": "pier",
                                        "contents": [
                                            {
                                                "kind": "Dialogue",
                                                "speaker_name": "Alice",
                                                "speaker_id": alice.id,
                                                "emotion": "tense",
                                                "content": "Here is the ledger and my inspector badge!",
                                            }
                                        ],
                                        "event_summary": "Alice uncovered the cellar ledger and revealed her badge.",
                                        "new_world_situation": "The conspiracy is exposed.",
                                        "involved_character_ids": [alice.id],
                                    }
                                )
                            ]
                        )
                    turn2_story_prompt = prompt
                    return make_stream(
                        [
                            json.dumps(
                                {
                                    "backdrop": "warehouse",
                                    "contents": [
                                        {
                                            "kind": "Dialogue",
                                            "speaker_name": "Alice",
                                            "speaker_id": alice.id,
                                            "emotion": "angry",
                                            "content": "We head to the warehouse now.",
                                        }
                                    ],
                                    "event_summary": "Alice moved toward the warehouse.",
                                    "new_world_situation": "Approaching the smuggler warehouse.",
                                    "involved_character_ids": [alice.id],
                                }
                            )
                        ]
                    )

                if title == "CharacterUpdateResponse":
                    return make_completion(
                        json.dumps(
                            {
                                "new_memory": f"Turn {turn_num} memory.",
                                "opinion_alter": {"alter_data": []},
                                "new_status": f"Turn {turn_num} inspector status.",
                            }
                        )
                    )

                if title == "BackgroundTransitionResponse":
                    transition_kwargs_log.append(kwargs)
                    if EN_PROMPT_PACK.narrative_transition_target_header in prompt:
                        if turn_num == 1:
                            narrative_transition_attempts += 1
                            if narrative_transition_attempts == 1:
                                # Return mismatched name on first attempt to verify retry feedback.
                                return make_completion(
                                    json.dumps(
                                        {
                                            "decision": {
                                                "action": "transition",
                                                "target_background_name": "wrong_bg_name",
                                                "target_background_id": conspiracy.id,
                                            }
                                        }
                                    )
                                )
                            assert "does not match target_background_id" in prompt
                            return make_completion(
                                json.dumps(
                                    {
                                        "decision": {
                                            "action": "transition",
                                            "target_background_name": "conspiracy",
                                            "target_background_id": conspiracy.id,
                                        }
                                    }
                                )
                            )
                        # Turn 2: condition for ending_escape not met -> stay.
                        return make_completion(json.dumps({"decision": {"action": "stay"}}))

                    if EN_PROMPT_PACK.character_transition_target_header in prompt:
                        return make_completion(
                            json.dumps(
                                {
                                    "decision": {
                                        "action": "transition",
                                        "target_background_name": "exposed",
                                        "target_background_id": exposed.id,
                                    }
                                }
                            )
                        )

                raise AssertionError(f"Unexpected call: {title}")

            attach_fake_llm(
                engine.local_model_service,
                create=fake_create,
                count_tokens=lambda text: len(text.split()),
            )

            # Turn 1: both narrative and Alice transition.
            turn1_events = [
                item async for item in engine.stream_story_creation(session.id, "Expose the ledger")
            ]
            assert turn1_events[-1].type == StreamQueueItemType.done
            assert narrative_transition_attempts == 2
            assert engine.get_session_narrative(session.id).background_id == conspiracy.id
            assert engine.get_session_character(alice.id).background_id == exposed.id

            # Verify thinking budget & conservative temperature on transition calls.
            for call_kwargs in transition_kwargs_log:
                assert call_kwargs["temperature"] == BACKGROUND_TRANSITION_TEMPERATURE
                extra_body = call_kwargs["extra_body"]
                assert extra_body["chat_template_kwargs"]["enable_thinking"] is True
                budget = extra_body["thinking_budget_tokens"]
                assert 0 < budget <= 1024
                assert call_kwargs["max_tokens"] == BACKGROUND_TRANSITION_OUTPUT_TOKENS + budget

            # Turn 2: story prompt must reflect transitioned narrative & character backgrounds and new markers.
            turn2_events = [
                item async for item in engine.stream_story_creation(session.id, "Move to warehouse")
            ]
            assert turn2_events[-1].type == StreamQueueItemType.done
            assert turn2_story_prompt is not None
            assert "SECRET_NARRATIVE_TARGET_PROSE" in turn2_story_prompt
            assert "warehouse|shared_alley" in turn2_story_prompt
            assert "SECRET_ALICE_TARGET_PROSE" in turn2_story_prompt
            assert "angry|tense" in turn2_story_prompt
            # Narrative stayed in conspiracy on Turn 2; Alice had no outgoing transitions from exposed.
            assert engine.get_session_narrative(session.id).background_id == conspiracy.id
            assert turn2_events[-1].content.background_id == conspiracy.id
            assert turn2_events[-1].content.session_dialogues[0].speaker_background_id == exposed.id
        finally:
            await engine.close()

    asyncio.run(_run())


def test_shared_semaphore_pipelining_starts_transition_before_slow_sibling_update_finishes(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "narrative_engine.engine.resolve_model_path",
        lambda **kwargs: str(tmp_path / "test-model.gguf"),
    )
    patch_llama_server(monkeypatch)
    engine = NarrativeEngine(
        db_path=str(tmp_path / "pipeline.db"),
        repo_id="test/model",
        max_concurrency=2,
    )

    async def _run():
        await engine.initialize()
        try:
            session, alice, bob, _, alice_bgs, bob_bgs = _create_branching_session(engine)

            bob_update_started = asyncio.Event()
            release_bob_update = asyncio.Event()
            alice_transition_completed_while_bob_blocked = False
            in_flight = 0
            peak_in_flight = 0

            async def fake_create(**kwargs):
                nonlocal in_flight, peak_in_flight, alice_transition_completed_while_bob_blocked
                prompt = kwargs["messages"][0]["content"]
                title = extract_schema_title(kwargs)

                if kwargs.get("stream"):
                    return make_stream(
                        [
                            json.dumps(
                                {
                                    "backdrop": "pier",
                                    "contents": [
                                        {
                                            "kind": "Dialogue",
                                            "speaker_name": "Alice",
                                            "speaker_id": alice.id,
                                            "emotion": "tense",
                                            "content": "Badge revealed.",
                                        },
                                        {
                                            "kind": "Dialogue",
                                            "speaker_name": "Bob",
                                            "speaker_id": bob.id,
                                            "emotion": "stoic",
                                            "content": "I need a moment.",
                                        },
                                    ],
                                    "event_summary": "Alice revealed her badge to Bob.",
                                    "new_world_situation": "Tense standoff.",
                                    "involved_character_ids": [alice.id, bob.id],
                                }
                            )
                        ]
                    )

                in_flight += 1
                peak_in_flight = max(peak_in_flight, in_flight)
                try:
                    if title == "CharacterUpdateResponse":
                        if f"==Character Bob(id:{bob.id})==" in prompt:
                            bob_update_started.set()
                            await asyncio.wait_for(release_bob_update.wait(), timeout=5.0)
                        elif f"==Character Alice(id:{alice.id})==" in prompt:
                            await asyncio.wait_for(bob_update_started.wait(), timeout=5.0)
                        return make_completion(
                            json.dumps(
                                {
                                    "new_memory": "Turn memory.",
                                    "opinion_alter": {"alter_data": []},
                                    "new_status": "Updated status.",
                                }
                            )
                        )

                    if title == "BackgroundTransitionResponse":
                        if EN_PROMPT_PACK.narrative_transition_target_header in prompt:
                            return make_completion(json.dumps({"decision": {"action": "stay"}}))
                        if f"==Character Alice(id:{alice.id})==" in prompt:
                            # Alice's transition MUST run while Bob's slow update is still holding the other slot!
                            if bob_update_started.is_set() and not release_bob_update.is_set():
                                alice_transition_completed_while_bob_blocked = True
                            release_bob_update.set()
                            return make_completion(
                                json.dumps(
                                    {
                                        "decision": {
                                            "action": "transition",
                                            "target_background_name": "exposed",
                                            "target_background_id": alice_bgs["exposed"].id,
                                        }
                                    }
                                )
                            )
                        if f"==Character Bob(id:{bob.id})==" in prompt:
                            return make_completion(
                                json.dumps(
                                    {
                                        "decision": {
                                            "action": "transition",
                                            "target_background_name": "defector",
                                            "target_background_id": bob_bgs["defector"].id,
                                        }
                                    }
                                )
                            )

                    raise AssertionError(f"Unexpected call: {title}")
                finally:
                    in_flight -= 1

            attach_fake_llm(
                engine.local_model_service,
                create=fake_create,
                count_tokens=lambda text: len(text.split()),
            )

            events = [
                item async for item in engine.stream_story_creation(session.id, "Confront Bob")
            ]
            assert events[-1].type == StreamQueueItemType.done
            assert alice_transition_completed_while_bob_blocked is True
            assert peak_in_flight <= 2
            assert engine.get_session_character(alice.id).background_id == alice_bgs["exposed"].id
            assert engine.get_session_character(bob.id).background_id == bob_bgs["defector"].id
        finally:
            await engine.close()

    asyncio.run(_run())


def test_transition_failure_after_max_retries_rolls_back_all_turn_writes(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "narrative_engine.engine.resolve_model_path",
        lambda **kwargs: str(tmp_path / "test-model.gguf"),
    )
    patch_llama_server(monkeypatch)
    engine = NarrativeEngine(db_path=str(tmp_path / "rollback.db"), repo_id="test/model")

    async def _run():
        await engine.initialize()
        try:
            session, alice, _, narrative_bgs, alice_bgs, _ = _create_branching_session(engine)

            async def fake_create(**kwargs):
                title = extract_schema_title(kwargs)
                if kwargs.get("stream"):
                    return make_stream(
                        [
                            json.dumps(
                                {
                                    "backdrop": "pier",
                                    "contents": [
                                        {
                                            "kind": "Dialogue",
                                            "speaker_name": "Alice",
                                            "speaker_id": alice.id,
                                            "emotion": "tense",
                                            "content": "Testing failure rollback.",
                                        }
                                    ],
                                    "event_summary": "Alice spoke.",
                                    "new_world_situation": "Should not persist.",
                                    "involved_character_ids": [alice.id],
                                }
                            )
                        ]
                    )
                if title == "CharacterUpdateResponse":
                    return make_completion(
                        json.dumps(
                            {
                                "new_memory": "Should not persist.",
                                "opinion_alter": {"alter_data": []},
                                "new_status": "Should not persist.",
                            }
                        )
                    )
                if title == "BackgroundTransitionResponse":
                    # Always return an invalid target ID to exhaust retries.
                    return make_completion(
                        json.dumps(
                            {
                                "decision": {
                                    "action": "transition",
                                    "target_background_name": "nonexistent",
                                    "target_background_id": 999999,
                                }
                            }
                        )
                    )
                raise AssertionError(f"Unexpected call: {title}")

            attach_fake_llm(
                engine.local_model_service,
                create=fake_create,
                count_tokens=lambda text: len(text.split()),
            )

            events = [
                item async for item in engine.stream_story_creation(session.id, "Trigger fail")
            ]
            assert events[-1].type == StreamQueueItemType.error_fail

            # Nothing from Step 1, Step 2, or Step 3 should be committed to SQLite.
            assert engine.list_session_turns(session_narrative_id=session.id) == []
            assert engine.list_session_character_memories_for_character(alice.id) == []
            reloaded_session = engine.get_session_narrative(session.id)
            assert reloaded_session.background_id == narrative_bgs["prologue"].id
            assert reloaded_session.situation == "Fog blankets the harbor pier."
            assert reloaded_session.current_backdrop is None
            reloaded_alice = engine.get_session_character(alice.id)
            assert reloaded_alice.background_id == alice_bgs["undercover"].id
            assert reloaded_alice.status == "Alert at the pier."
        finally:
            await engine.close()

    asyncio.run(_run())


def test_in_memory_db_concurrent_transition_pipelines_are_thread_safe(
    tmp_path,
    monkeypatch,
):
    """Verify :memory: StaticPool serializes concurrent asyncio.to_thread DB sessions safely."""
    monkeypatch.setattr(
        "narrative_engine.engine.resolve_model_path",
        lambda **kwargs: str(tmp_path / "test-model.gguf"),
    )
    patch_llama_server(monkeypatch)
    engine = NarrativeEngine(
        db_path=":memory:",
        repo_id="test/model",
        max_concurrency=4,
    )

    async def _run():
        await engine.initialize()
        try:
            session, alice, bob, narrative_bgs, alice_bgs, bob_bgs = _create_branching_session(
                engine
            )

            async def fake_create(**kwargs):
                prompt = kwargs["messages"][0]["content"]
                title = extract_schema_title(kwargs)
                if kwargs.get("stream"):
                    return make_stream(
                        [
                            json.dumps(
                                {
                                    "backdrop": "pier",
                                    "contents": [
                                        {
                                            "kind": "Dialogue",
                                            "speaker_name": "Alice",
                                            "speaker_id": alice.id,
                                            "emotion": "tense",
                                            "content": "We found the ledger.",
                                        },
                                        {
                                            "kind": "Dialogue",
                                            "speaker_name": "Bob",
                                            "speaker_id": bob.id,
                                            "emotion": "stoic",
                                            "content": "Then I am with you.",
                                        },
                                    ],
                                    "event_summary": "Alice and Bob uncovered the ledger together.",
                                    "new_world_situation": "The conspiracy is exposed.",
                                    "involved_character_ids": [alice.id, bob.id],
                                }
                            )
                        ]
                    )
                if title == "CharacterUpdateResponse":
                    return make_completion(
                        json.dumps(
                            {
                                "new_memory": "Concurrent in-memory update.",
                                "opinion_alter": {"alter_data": []},
                                "new_status": "Updated concurrently.",
                            }
                        )
                    )
                if title == "BackgroundTransitionResponse":
                    if EN_PROMPT_PACK.narrative_transition_target_header in prompt:
                        return make_completion(
                            json.dumps(
                                {
                                    "decision": {
                                        "action": "transition",
                                        "target_background_name": "conspiracy",
                                        "target_background_id": narrative_bgs["conspiracy"].id,
                                    }
                                }
                            )
                        )
                    if f"==Character Alice(id:{alice.id})==" in prompt:
                        return make_completion(
                            json.dumps(
                                {
                                    "decision": {
                                        "action": "transition",
                                        "target_background_name": "exposed",
                                        "target_background_id": alice_bgs["exposed"].id,
                                    }
                                }
                            )
                        )
                    if f"==Character Bob(id:{bob.id})==" in prompt:
                        return make_completion(
                            json.dumps(
                                {
                                    "decision": {
                                        "action": "transition",
                                        "target_background_name": "defector",
                                        "target_background_id": bob_bgs["defector"].id,
                                    }
                                }
                            )
                        )
                raise AssertionError(f"Unexpected call: {title}")

            attach_fake_llm(
                engine.local_model_service,
                create=fake_create,
                count_tokens=lambda text: len(text.split()),
            )

            events = [
                item async for item in engine.stream_story_creation(session.id, "Expose all")
            ]
            assert events[-1].type == StreamQueueItemType.done
            assert engine.get_session_narrative(session.id).background_id == narrative_bgs["conspiracy"].id
            assert engine.get_session_character(alice.id).background_id == alice_bgs["exposed"].id
            assert engine.get_session_character(bob.id).background_id == bob_bgs["defector"].id
        finally:
            await engine.close()

    asyncio.run(_run())
