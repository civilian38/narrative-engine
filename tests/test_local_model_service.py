import asyncio
import json
import re
import threading

from narrative_engine.config import SUMMARY_TRIGGER_CONTEXT_RATIO
from narrative_engine.domain.models import DialogueType
from narrative_engine.domain.schemas.llm_io import (
    CharacterMemorySummaryResponse,
    StreamQueueItemType,
)
from narrative_engine.engine import NarrativeEngine
from narrative_engine.prompts.locales.en import EN_PROMPT_PACK
from narrative_engine.services import local_model_service
from narrative_engine.services.llm_service import LLMService
from narrative_engine.services.local_model_service import (
    SCHEDULE_PRIORITY,
    SummaryCharacterMemoryTask,
)


def _extract_target_character_id(prompt: str, header: str) -> int:
    _, target_section = prompt.split(header, maxsplit=1)
    match = re.search(r"==Character [^\n]+\(id:(\d+)\)==", target_section)
    assert match is not None, f"Could not find target character ID after {header!r}."
    return int(match.group(1))


def _split_character_update_prompt(prompt: str) -> tuple[str, str, str]:
    before_current, from_current = prompt.split(
        EN_PROMPT_PACK.character_update_current_turn_header,
        maxsplit=1,
    )
    current_turn_section, target_section = from_current.split(
        EN_PROMPT_PACK.character_update_target_header,
        maxsplit=1,
    )
    return before_current, current_turn_section, target_section


def test_pending_user_inputs_do_not_corrupt_turn_order_or_character_update_prompts(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "narrative_engine.engine.resolve_model_path",
        lambda **kwargs: str(tmp_path / "test-model.gguf"),
    )

    def _run_scenario(db_name: str, *, overlap: bool):
        turn1_story_started = threading.Event()
        allow_turn1_story_finish = threading.Event()
        turn2_first_char_started = threading.Event()
        allow_turn2_first_char_finish = threading.Event()

        execution_log: list[tuple] = []
        story_prompts: dict[int, str] = {}
        char_update_prompts: dict[tuple[int, int], str] = {}

        monkeypatch.setattr(local_model_service, "Llama", lambda **kwargs: None)
        test_engine = NarrativeEngine(
            db_path=str(tmp_path / db_name),
            repo_id="test/model",
        )

        async def _execute():
            await test_engine.initialize()
            try:
                template = test_engine.create_template_narrative("Harbor", "Foggy port", "SITUATION_0")
                story = test_engine.create_session_narrative(template.id)
                alice = test_engine.create_session_character(story.id, "Alice", "Scout", "ALICE_STATUS_0")
                bob = test_engine.create_session_character(story.id, "Bob", "Guard", "BOB_STATUS_0")
                test_engine.create_session_character_opinion(story.id, alice.id, bob.id, "ALICE_OPINION_0")
                test_engine.create_session_character_opinion(story.id, bob.id, alice.id, "BOB_OPINION_0")

                turn0 = test_engine.create_session_turn(
                    story.id,
                    "USER_INPUT_0",
                    [],
                    event_summary="EVENT_SUMMARY_0",
                )
                test_engine.create_session_dialogue(turn0.id, "TURN_0_NARRATION", 0, DialogueType.Narration)
                test_engine.create_session_character_memory(alice.id, turn0.id, "ALICE_MEM_0")
                test_engine.create_session_character_memory(bob.id, turn0.id, "BOB_MEM_0")

                class FakeModel:
                    def __init__(self):
                        self.story_call_count = 0

                    def tokenize(self, data: bytes, add_bos: bool = True, special: bool = True):
                        return list(data)

                    def create_chat_completion(self, **kwargs):
                        prompt = kwargs["messages"][0]["content"]

                        if kwargs.get("stream"):
                            self.story_call_count += 1
                            turn_num = self.story_call_count
                            execution_log.append(("story", turn_num))
                            story_prompts[turn_num] = prompt

                            if overlap and turn_num == 1:
                                turn1_story_started.set()
                                assert allow_turn1_story_finish.wait(timeout=5), (
                                    "Timed out waiting to release Turn 1 story stream."
                                )

                            payload = json.dumps(
                                {
                                    "contents": [
                                        {"kind": "Narration", "content": f"TURN_{turn_num}_NARRATION"},
                                    ],
                                    "event_summary": f"EVENT_SUMMARY_{turn_num}",
                                    "new_world_situation": f"SITUATION_{turn_num}",
                                    "involved_character_ids": [alice.id, bob.id],
                                }
                            )
                            return iter([{"choices": [{"delta": {"content": payload}}]}])

                        schema_title = kwargs["response_format"]["schema"]["title"]
                        assert schema_title == "CharacterUpdateResponse", f"Unexpected task: {schema_title}"

                        turn_num = self.story_call_count
                        character_id = _extract_target_character_id(
                            prompt,
                            EN_PROMPT_PACK.character_update_target_header,
                        )
                        execution_log.append(("character_update", turn_num, character_id))
                        char_update_prompts[(turn_num, character_id)] = prompt

                        if overlap and turn_num == 2 and character_id == bob.id:
                            turn2_first_char_started.set()
                            assert allow_turn2_first_char_finish.wait(timeout=5), (
                                "Timed out waiting to release Turn 2 first character update."
                            )

                        is_alice = character_id == alice.id
                        prefix = "ALICE" if is_alice else "BOB"
                        other_name = "Bob" if is_alice else "Alice"
                        other_id = bob.id if is_alice else alice.id
                        payload = json.dumps(
                            {
                                "new_memory": f"{prefix}_MEM_{turn_num}",
                                "opinion_alter": {
                                    "alter_data": [
                                        {
                                            "target_character_name": other_name,
                                            "target_character_id": other_id,
                                            "new_opinion": f"{prefix}_OPINION_{turn_num}",
                                        }
                                    ]
                                },
                                "new_status": f"{prefix}_STATUS_{turn_num}",
                            }
                        )
                        return {"choices": [{"message": {"content": payload}}]}

                monkeypatch.setattr(local_model_service, "Llama", lambda **kwargs: FakeModel())
                service = local_model_service.LocalModelService(
                    database=test_engine.database,
                    model_path="unused.gguf",
                    n_gpu_layers=0,
                    n_ctx=100_000,
                )
                await service.start()
                try:
                    if overlap:
                        # Turn 1 starts; Turn 2 arrives before Turn 1 story generation finishes.
                        queue1 = await service.schedule_story_creation(story.id, "USER_INPUT_1")
                        await asyncio.to_thread(turn1_story_started.wait, 5)
                        assert turn1_story_started.is_set()

                        queue2 = await service.schedule_story_creation(story.id, "USER_INPUT_2")
                        assert 2 not in story_prompts
                        allow_turn1_story_finish.set()

                        # Wait until Turn 2's first character update is in progress, then submit Turn 3
                        # before Turn 2's remaining character update prompt is even constructed.
                        await asyncio.to_thread(turn2_first_char_started.wait, 5)
                        assert turn2_first_char_started.is_set()

                        queue3 = await service.schedule_story_creation(story.id, "USER_INPUT_3")
                        assert 3 not in story_prompts
                        assert (2, alice.id) not in char_update_prompts
                        allow_turn2_first_char_finish.set()

                        events1, events2, events3 = await asyncio.gather(
                            asyncio.create_task(_drain_stream(service, queue1)),
                            asyncio.create_task(_drain_stream(service, queue2)),
                            asyncio.create_task(_drain_stream(service, queue3)),
                        )
                        await service.task_queue.join()
                    else:
                        # Sequential baseline: each next input is submitted only after the prior
                        # turn has fully finished and committed.
                        queue1 = await service.schedule_story_creation(story.id, "USER_INPUT_1")
                        events1 = await _drain_stream(service, queue1)
                        await service.task_queue.join()

                        queue2 = await service.schedule_story_creation(story.id, "USER_INPUT_2")
                        events2 = await _drain_stream(service, queue2)
                        await service.task_queue.join()

                        queue3 = await service.schedule_story_creation(story.id, "USER_INPUT_3")
                        events3 = await _drain_stream(service, queue3)
                        await service.task_queue.join()
                finally:
                    allow_turn1_story_finish.set()
                    allow_turn2_first_char_finish.set()
                    await service.stop()

                persisted_turns = test_engine.list_session_turns(session_narrative_id=story.id)
                persisted_situation = test_engine.get_session_narrative(story.id).situation
                alice_memories = [
                    m.memory for m in test_engine.list_session_character_memories_for_character(alice.id)
                ]
                bob_memories = [
                    m.memory for m in test_engine.list_session_character_memories_for_character(bob.id)
                ]
                opinions = {
                    (o.from_character_id, o.to_character_id): o.opinion
                    for o in test_engine.list_session_character_opinions(story.id)
                }
                return {
                    "alice_id": alice.id,
                    "bob_id": bob.id,
                    "events": (events1, events2, events3),
                    "execution_log": execution_log,
                    "story_prompts": story_prompts,
                    "char_update_prompts": char_update_prompts,
                    "persisted_turns": persisted_turns,
                    "persisted_situation": persisted_situation,
                    "alice_memories": alice_memories,
                    "bob_memories": bob_memories,
                    "opinions": opinions,
                }
            finally:
                await test_engine.close()

        return asyncio.run(_execute())

    overlap_run = _run_scenario("overlap.db", overlap=True)
    sequential_run = _run_scenario("sequential.db", overlap=False)

    alice_id = overlap_run["alice_id"]
    bob_id = overlap_run["bob_id"]
    assert (alice_id, bob_id) == (sequential_run["alice_id"], sequential_run["bob_id"])

    # Overlapping requests must produce byte-for-byte identical prompts and execution order
    # compared to waiting for each prior turn to finish completely before submitting the next.
    assert overlap_run["execution_log"] == sequential_run["execution_log"]
    assert overlap_run["story_prompts"] == sequential_run["story_prompts"]
    assert overlap_run["char_update_prompts"] == sequential_run["char_update_prompts"]

    events1, events2, events3 = overlap_run["events"]
    execution_log = overlap_run["execution_log"]
    story_prompts = overlap_run["story_prompts"]
    char_update_prompts = overlap_run["char_update_prompts"]

    # All three turns completed cleanly with sequential turn_index values.
    assert events1[-1].type is StreamQueueItemType.done
    assert events2[-1].type is StreamQueueItemType.done
    assert events3[-1].type is StreamQueueItemType.done
    assert events1[-1].content.turn_index == 1
    assert events2[-1].content.turn_index == 2
    assert events3[-1].content.turn_index == 3

    # Pending user inputs never preempted in-flight story or character updates.
    assert execution_log == [
        ("story", 1),
        ("character_update", 1, bob_id),
        ("character_update", 1, alice_id),
        ("story", 2),
        ("character_update", 2, bob_id),
        ("character_update", 2, alice_id),
        ("story", 3),
        ("character_update", 3, bob_id),
        ("character_update", 3, alice_id),
    ]

    # Turn 1 character prompts (built while Turn 2 was pending) see Turn 0 as prior history
    # and Turn 1 as the current turn—never leaking Turn 2 or duplicating Turn 1.
    for char_id, prefix in ((bob_id, "BOB"), (alice_id, "ALICE")):
        before_curr, curr_turn, target = _split_character_update_prompt(
            char_update_prompts[(1, char_id)]
        )
        assert "Current Situation: SITUATION_0" in before_curr
        assert "=Turn 0=" in before_curr
        assert "TURN_0_NARRATION" in before_curr
        assert "=Turn 1=" not in before_curr
        assert "TURN_1_NARRATION" not in before_curr
        assert "TURN_2_NARRATION" not in before_curr
        assert "USER_INPUT_2" not in before_curr

        assert "TURN_1_NARRATION" in curr_turn
        assert "TURN_0_NARRATION" not in curr_turn
        assert "TURN_2_NARRATION" not in curr_turn

        assert f"Turn 0: {prefix}_MEM_0" in target
        assert f"Current Status: {prefix}_STATUS_0" in target
        assert f"{prefix}_OPINION_0" in target
        assert "Turn 1:" not in target

    # Shared context prefix must be identical for every character updated in Turn 1.
    t1_bob_shared, _ = char_update_prompts[(1, bob_id)].split(
        EN_PROMPT_PACK.character_update_target_header, maxsplit=1
    )
    t1_alice_shared, _ = char_update_prompts[(1, alice_id)].split(
        EN_PROMPT_PACK.character_update_target_header, maxsplit=1
    )
    assert t1_bob_shared == t1_alice_shared

    # Turn 2 story prompt was deferred until Turn 1 committed, so it sees Turn 1 state.
    assert "Current Situation: SITUATION_1" in story_prompts[2]
    assert "=Turn 1=" in story_prompts[2]
    assert "TURN_1_NARRATION" in story_prompts[2]
    assert "BOB_STATUS_1" in story_prompts[2]
    assert "ALICE_STATUS_1" in story_prompts[2]
    assert "BOB_OPINION_1" in story_prompts[2]
    assert "ALICE_OPINION_1" in story_prompts[2]
    assert "USER_INPUT_2" in story_prompts[2]
    assert "USER_INPUT_3" not in story_prompts[2]

    # Turn 2 character prompts (with Turn 3 arriving between Bob's start and Alice's prompt build)
    # see Turns 0..1 as prior history and Turn 2 as the current turn—never leaking Turn 3.
    for char_id, prefix in ((bob_id, "BOB"), (alice_id, "ALICE")):
        before_curr, curr_turn, target = _split_character_update_prompt(
            char_update_prompts[(2, char_id)]
        )
        assert "Current Situation: SITUATION_1" in before_curr
        assert "=Turn 0=" in before_curr
        assert "=Turn 1=" in before_curr
        assert "TURN_1_NARRATION" in before_curr
        assert "=Turn 2=" not in before_curr
        assert "TURN_2_NARRATION" not in before_curr
        assert "TURN_3_NARRATION" not in before_curr
        assert "USER_INPUT_3" not in before_curr

        assert "TURN_2_NARRATION" in curr_turn
        assert "TURN_1_NARRATION" not in curr_turn
        assert "TURN_3_NARRATION" not in curr_turn

        assert f"Turn 0: {prefix}_MEM_0" in target
        assert f"Turn 1: {prefix}_MEM_1" in target
        assert f"Current Status: {prefix}_STATUS_1" in target
        assert f"{prefix}_OPINION_1" in target
        assert "Turn 2:" not in target

    t2_bob_shared, _ = char_update_prompts[(2, bob_id)].split(
        EN_PROMPT_PACK.character_update_target_header, maxsplit=1
    )
    t2_alice_shared, _ = char_update_prompts[(2, alice_id)].split(
        EN_PROMPT_PACK.character_update_target_header, maxsplit=1
    )
    assert t2_bob_shared == t2_alice_shared

    # Turn 3 story and character prompts see Turns 0..2 committed cleanly.
    assert "Current Situation: SITUATION_2" in story_prompts[3]
    assert "=Turn 2=" in story_prompts[3]
    assert "TURN_2_NARRATION" in story_prompts[3]
    assert "BOB_STATUS_2" in story_prompts[3]
    assert "ALICE_STATUS_2" in story_prompts[3]
    assert "BOB_OPINION_2" in story_prompts[3]
    assert "ALICE_OPINION_2" in story_prompts[3]
    assert "USER_INPUT_3" in story_prompts[3]

    for char_id, prefix in ((bob_id, "BOB"), (alice_id, "ALICE")):
        before_curr, curr_turn, target = _split_character_update_prompt(
            char_update_prompts[(3, char_id)]
        )
        assert "Current Situation: SITUATION_2" in before_curr
        assert "Turn 0: EVENT_SUMMARY_0" in before_curr
        assert "=Turn 1=" in before_curr
        assert "=Turn 2=" in before_curr
        assert "=Turn 3=" not in before_curr
        assert "TURN_3_NARRATION" not in before_curr
        assert "TURN_3_NARRATION" in curr_turn
        assert f"Turn 2: {prefix}_MEM_2" in target
        assert f"{prefix}_OPINION_2" in target
        assert "Turn 3:" not in target

    # Final persisted DB state matches the sequential baseline and has strictly ordered turns/memories.
    persisted_turns = overlap_run["persisted_turns"]
    assert [t.turn_index for t in persisted_turns] == [0, 1, 2, 3]
    assert [t.user_input for t in persisted_turns] == [
        "USER_INPUT_0",
        "USER_INPUT_1",
        "USER_INPUT_2",
        "USER_INPUT_3",
    ]
    assert overlap_run["persisted_situation"] == "SITUATION_3"
    assert overlap_run["alice_memories"] == ["ALICE_MEM_0", "ALICE_MEM_1", "ALICE_MEM_2", "ALICE_MEM_3"]
    assert overlap_run["bob_memories"] == ["BOB_MEM_0", "BOB_MEM_1", "BOB_MEM_2", "BOB_MEM_3"]
    assert overlap_run["opinions"] == {
        (alice_id, bob_id): "ALICE_OPINION_3",
        (bob_id, alice_id): "BOB_OPINION_3",
    }
    assert overlap_run["opinions"] == sequential_run["opinions"]


def test_character_memory_summary_runs_only_after_all_character_updates_finish(
    engine,
    monkeypatch,
):
    template = engine.create_template_narrative("Citadel", "Ancient keep", "Calm evening.")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Scout", "Alert")
    bob = engine.create_session_character(story.id, "Bob", "Guard", "Steady")
    charlie = engine.create_session_character(story.id, "Charlie", "Scholar", "Curious")
    characters = [alice, bob, charlie]

    for src in characters:
        for dst in characters:
            if src.id != dst.id:
                engine.create_session_character_opinion(
                    story.id, src.id, dst.id, f"{src.name} trusts {dst.name}."
                )

    # Seed 5 turns with substantial per-character memories so one more turn pushes every
    # character across the real compaction trigger threshold.
    for idx in range(5):
        turn = engine.create_session_turn(
            story.id,
            f"Seed input {idx}",
            [],
            event_summary=f"Seed event {idx}.",
        )
        engine.create_session_dialogue(turn.id, f"Seed scene {idx}.", 0, DialogueType.Narration)
        for char in characters:
            engine.create_session_character_memory(
                char.id,
                turn.id,
                f"{char.name} memory {idx}: " + ("m" * 420),
            )

    byte_token_counter = lambda text: len(text.encode("utf-8"))
    probe_service = LLMService(engine.database)
    pre_turn_projected = [
        probe_service.prompt_builder.estimate_character_update_projected_tokens(
            probe_service.load_character_update_prompt_input(char.id),
            byte_token_counter,
            n_ctx=12_000,
        )
        for char in characters
    ]
    # Calibrate n_ctx so compaction is NOT triggered before Turn 5, but BECOMES needed
    # once Turn 5 adds each character's new ~440-byte memory.
    calibrated_n_ctx = int((max(pre_turn_projected) + 150) / SUMMARY_TRIGGER_CONTEXT_RATIO)

    for char in characters:
        assert (
            probe_service.find_target_character_memory_cutoff_index(
                char.id,
                calibrated_n_ctx,
                byte_token_counter,
            )
            == 0
        )

    execution_log: list[tuple[str, int | None]] = []
    first_char_update_started = threading.Event()
    allow_first_char_update_finish = threading.Event()
    next_turn_story_prompts: list[str] = []

    class FakeModel:
        def __init__(self):
            self.story_calls = 0

        def tokenize(self, data: bytes, add_bos: bool = True, special: bool = True):
            return list(data)

        def create_chat_completion(self, **kwargs):
            prompt = kwargs["messages"][0]["content"]

            if kwargs.get("stream"):
                self.story_calls += 1
                execution_log.append(("story", self.story_calls))
                if self.story_calls == 2:
                    next_turn_story_prompts.append(prompt)
                payload = json.dumps(
                    {
                        "contents": [
                            {"kind": "Narration", "content": f"Turn {4 + self.story_calls} scene."},
                        ],
                        "event_summary": f"Turn {4 + self.story_calls} event.",
                        "new_world_situation": f"World after turn {4 + self.story_calls}.",
                        "involved_character_ids": (
                            [alice.id, bob.id, charlie.id] if self.story_calls == 1 else []
                        ),
                    }
                )
                return iter([{"choices": [{"delta": {"content": payload}}]}])

            schema_title = kwargs["response_format"]["schema"]["title"]
            if schema_title == "CharacterUpdateResponse":
                char_id = _extract_target_character_id(
                    prompt,
                    EN_PROMPT_PACK.character_update_target_header,
                )
                execution_log.append(("character_update", char_id))

                if char_id == charlie.id:
                    first_char_update_started.set()
                    assert allow_first_char_update_finish.wait(timeout=5), (
                        "Timed out waiting to release Charlie's character update."
                    )

                payload = json.dumps(
                    {
                        "new_memory": f"Turn 5 memory for {char_id}: " + ("n" * 440),
                        "opinion_alter": {"alter_data": []},
                        "new_status": f"Updated status for {char_id}",
                    }
                )
                return {"choices": [{"message": {"content": payload}}]}

            if schema_title == "CharacterMemorySummaryResponse":
                char_id = _extract_target_character_id(
                    prompt,
                    EN_PROMPT_PACK.memory_summary_character_header,
                )
                execution_log.append(("memory_summary", char_id))
                payload = json.dumps(
                    {"new_summary": f"Compacted memory summary for character {char_id}."}
                )
                return {"choices": [{"message": {"content": payload}}]}

            if schema_title == "StorySummaryResponse":
                execution_log.append(("story_summary", None))
                return {"choices": [{"message": {"content": json.dumps({"new_summary": "Story summary."})}}]}

            raise AssertionError(f"Unexpected schema title: {schema_title}")

    monkeypatch.setattr(local_model_service, "Llama", lambda **kwargs: FakeModel())
    service = local_model_service.LocalModelService(
        database=engine.database,
        model_path="unused.gguf",
        n_gpu_layers=0,
        n_ctx=calibrated_n_ctx,
    )

    schedule_summary_invocations: list[tuple[list[int], int]] = []
    original_schedule_memory_summaries = service._schedule_character_memory_summaries_if_needed

    async def spy_schedule_memory_summaries(session_narrative_id: int, character_ids: list[int]):
        completed_updates = sum(1 for kind, _ in execution_log if kind == "character_update")
        schedule_summary_invocations.append((list(character_ids), completed_updates))
        return await original_schedule_memory_summaries(session_narrative_id, character_ids)

    monkeypatch.setattr(
        service,
        "_schedule_character_memory_summaries_if_needed",
        spy_schedule_memory_summaries,
    )

    async def run():
        await service.start()
        try:
            queue1 = await service.schedule_story_creation(story.id, "Advance to turn 5.")
            await asyncio.to_thread(first_char_update_started.wait, 5)
            assert first_char_update_started.is_set()

            # While character updates are still in progress, enqueue a follow-up user input too.
            queue2 = await service.schedule_story_creation(story.id, "Follow-up turn 6.")
            assert schedule_summary_invocations == []
            allow_first_char_update_finish.set()

            events1, events2 = await asyncio.gather(
                asyncio.create_task(_drain_stream(service, queue1)),
                asyncio.create_task(_drain_stream(service, queue2)),
            )
            await service.task_queue.join()
            return events1, events2
        finally:
            allow_first_char_update_finish.set()
            await service.stop()

    events1, events2 = asyncio.run(run())

    assert events1[-1].type is StreamQueueItemType.done
    assert events2[-1].type is StreamQueueItemType.done

    # Memory summary scheduling was triggered exactly once, AFTER all 3 character updates completed.
    assert len(schedule_summary_invocations) == 1
    scheduled_char_ids, updates_completed_at_schedule_time = schedule_summary_invocations[0]
    assert set(scheduled_char_ids) == {alice.id, bob.id, charlie.id}
    assert updates_completed_at_schedule_time == 3

    update_indices = [
        idx for idx, (kind, _) in enumerate(execution_log) if kind == "character_update"
    ]
    summary_indices = [
        idx for idx, (kind, _) in enumerate(execution_log) if kind == "memory_summary"
    ]
    next_story_index = execution_log.index(("story", 2))

    # Every character update ran before ANY memory summary started, and every memory summary
    # finished before the next pending user input (Turn 6) began.
    assert len(update_indices) == 3
    assert len(summary_indices) == 3
    assert max(update_indices) < min(summary_indices)
    assert max(summary_indices) < next_story_index

    assert {
        cid for kind, cid in execution_log if kind == "character_update"
    } == {alice.id, bob.id, charlie.id}
    assert {
        cid for kind, cid in execution_log if kind == "memory_summary"
    } == {alice.id, bob.id, charlie.id}

    assert len(next_turn_story_prompts) == 1
    assert "Current Situation: World after turn 5." in next_turn_story_prompts[0]
    for char in characters:
        assert f"Updated status for {char.id}" in next_turn_story_prompts[0]

    # DB reflects both all Turn 5 character updates and all post-update memory summaries.
    for char in characters:
        refreshed = engine.get_session_character(char.id)
        assert refreshed.status == f"Updated status for {char.id}"
        assert refreshed.memory_cutoff_index > 0
        assert refreshed.pre_cutoff_memory_summary == (
            f"Compacted memory summary for character {char.id}."
        )
        assert len(engine.list_session_character_memories_for_character(char.id)) == 6


def test_character_updates_preempt_already_queued_memory_summary_task(
    engine,
    monkeypatch,
):
    template = engine.create_template_narrative("Keep", "Stone fortress", "Before.")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Scout", "Calm")
    bob = engine.create_session_character(story.id, "Bob", "Guard", "Calm")
    charlie = engine.create_session_character(story.id, "Charlie", "Medic", "Calm")
    for src in (alice, bob, charlie):
        for dst in (alice, bob, charlie):
            if src.id != dst.id:
                engine.create_session_character_opinion(story.id, src.id, dst.id, "Neutral")

    execution_log: list[tuple[str, int]] = []
    first_update_started = threading.Event()
    allow_first_update_finish = threading.Event()

    class FakeModel:
        def tokenize(self, data: bytes, add_bos: bool = True, special: bool = True):
            return list(data)

        def create_chat_completion(self, **kwargs):
            prompt = kwargs["messages"][0]["content"]
            if kwargs.get("stream"):
                payload = json.dumps(
                    {
                        "contents": [{"kind": "Narration", "content": "A bell rings."}],
                        "event_summary": "A bell rang.",
                        "new_world_situation": "The bell rang.",
                        "involved_character_ids": [alice.id, bob.id],
                    }
                )
                return iter([{"choices": [{"delta": {"content": payload}}]}])

            schema_title = kwargs["response_format"]["schema"]["title"]
            if schema_title == "CharacterUpdateResponse":
                char_id = _extract_target_character_id(
                    prompt,
                    EN_PROMPT_PACK.character_update_target_header,
                )
                execution_log.append(("character_update", char_id))
                if char_id == bob.id:
                    first_update_started.set()
                    assert allow_first_update_finish.wait(timeout=5)
                payload = json.dumps(
                    {
                        "new_memory": f"Heard bell ({char_id}).",
                        "opinion_alter": {"alter_data": []},
                        "new_status": f"Alert ({char_id})",
                    }
                )
                return {"choices": [{"message": {"content": payload}}]}

            if schema_title == "CharacterMemorySummaryResponse":
                execution_log.append(("memory_summary", charlie.id))
                return {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps({"new_summary": "Charlie summary."})
                            }
                        }
                    ]
                }

            raise AssertionError(f"Unexpected schema title: {schema_title}")

    monkeypatch.setattr(local_model_service, "Llama", lambda **kwargs: FakeModel())
    service = local_model_service.LocalModelService(
        database=engine.database,
        model_path="unused.gguf",
        n_gpu_layers=0,
        n_ctx=100_000,
    )

    async def run():
        await service.start()
        try:
            queue = await service.schedule_story_creation(story.id, "Ring the bell.")
            await asyncio.to_thread(first_update_started.wait, 5)
            assert first_update_started.is_set()

            # Enqueue a memory summary task while character updates are still mid-flight.
            await service.task_queue.put(
                SummaryCharacterMemoryTask(
                    priority=SCHEDULE_PRIORITY,
                    user_input="Summarize Charlie's memory.",
                    response_model=CharacterMemorySummaryResponse,
                    error_history="",
                    validation_context=service.llm_service.build_validation_context(),
                    new_cutoff_index=1,
                    character_id=charlie.id,
                )
            )
            allow_first_update_finish.set()

            events = await _drain_stream(service, queue)
            await service.task_queue.join()
            return events
        finally:
            allow_first_update_finish.set()
            await service.stop()

    events = asyncio.run(run())

    assert events[-1].type is StreamQueueItemType.done
    # WAIT_PRIORITY (character updates) beats SCHEDULE_PRIORITY (memory summaries),
    # so Alice's remaining character update finishes before Charlie's queued summary runs.
    assert execution_log == [
        ("character_update", bob.id),
        ("character_update", alice.id),
        ("memory_summary", charlie.id),
    ]
    refreshed_charlie = engine.get_session_character(charlie.id)
    assert refreshed_charlie.memory_cutoff_index == 1
    assert refreshed_charlie.pre_cutoff_memory_summary == "Charlie summary."


def test_multiple_pending_user_inputs_preserve_fifo_order_after_character_updates(
    engine,
    monkeypatch,
):
    template = engine.create_template_narrative("Plaza", "Busy square", "Quiet morning.")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Scout", "Calm")

    turn1_story_started = threading.Event()
    allow_turn1_story_finish = threading.Event()
    observed_user_inputs: list[str] = []

    class FakeModel:
        def __init__(self):
            self.story_calls = 0

        def tokenize(self, data: bytes, add_bos: bool = True, special: bool = True):
            return list(data)

        def create_chat_completion(self, **kwargs):
            prompt = kwargs["messages"][0]["content"]
            if kwargs.get("stream"):
                self.story_calls += 1
                match = re.search(r"===User Input===\n([^\n]+)", prompt)
                assert match is not None
                user_input = match.group(1)
                observed_user_inputs.append(user_input)

                if self.story_calls == 1:
                    turn1_story_started.set()
                    assert allow_turn1_story_finish.wait(timeout=5)

                payload = json.dumps(
                    {
                        "contents": [{"kind": "Narration", "content": f"Scene for {user_input}"}],
                        "event_summary": f"Summary for {user_input}",
                        "new_world_situation": f"After {user_input}",
                        # Turn 1 triggers a CharacterUpdateTask (priority=2) while 3 pending
                        # USER_INPUT_PRIORITY tasks (T2, T3, T4) sit in the heap.
                        "involved_character_ids": [alice.id] if self.story_calls == 1 else [],
                    }
                )
                return iter([{"choices": [{"delta": {"content": payload}}]}])

            payload = json.dumps(
                {
                    "new_memory": "Alice saw turn 1.",
                    "opinion_alter": {"alter_data": []},
                    "new_status": "Alert",
                }
            )
            return {"choices": [{"message": {"content": payload}}]}

    monkeypatch.setattr(local_model_service, "Llama", lambda **kwargs: FakeModel())
    service = local_model_service.LocalModelService(
        database=engine.database,
        model_path="unused.gguf",
        n_gpu_layers=0,
        n_ctx=100_000,
    )

    async def run():
        await service.start()
        try:
            q1 = await service.schedule_story_creation(story.id, "INPUT_1")
            await asyncio.to_thread(turn1_story_started.wait, 5)
            assert turn1_story_started.is_set()

            # Queue 3 same-priority user inputs while Turn 1 is still streaming.
            q2 = await service.schedule_story_creation(story.id, "INPUT_2")
            q3 = await service.schedule_story_creation(story.id, "INPUT_3")
            q4 = await service.schedule_story_creation(story.id, "INPUT_4")
            allow_turn1_story_finish.set()

            results = await asyncio.gather(
                asyncio.create_task(_drain_stream(service, q1)),
                asyncio.create_task(_drain_stream(service, q2)),
                asyncio.create_task(_drain_stream(service, q3)),
                asyncio.create_task(_drain_stream(service, q4)),
            )
            await service.task_queue.join()
            return results
        finally:
            allow_turn1_story_finish.set()
            await service.stop()

    results = asyncio.run(run())

    assert [events[-1].type for events in results] == [StreamQueueItemType.done] * 4
    assert [events[-1].content.turn_index for events in results] == [0, 1, 2, 3]
    assert observed_user_inputs == ["INPUT_1", "INPUT_2", "INPUT_3", "INPUT_4"]
    persisted_turns = engine.list_session_turns(session_narrative_id=story.id)
    assert [t.user_input for t in persisted_turns] == [
        "INPUT_1",
        "INPUT_2",
        "INPUT_3",
        "INPUT_4",
    ]


async def _drain_stream(service, stream_queue):
    return [item async for item in service.pull_stream_output(stream_queue)]
