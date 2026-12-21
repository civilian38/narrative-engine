import asyncio
import json
import re

import httpx
import pytest
from pydantic import ValidationError

from narrative_engine.config import MAX_CONCURRENCY, SUMMARY_TRIGGER_CONTEXT_RATIO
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
    SUMMARY_PRIORITY,
    CharacterMemorySummaryTask,
    StorySummaryTask,
    SummaryTask,
)
from tests._fake_llm import (
    attach_fake_llm,
    extract_schema_title,
    make_completion,
    make_stream,
    patch_llama_server,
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
        execution_log: list[tuple] = []
        story_prompts: dict[int, str] = {}
        char_update_prompts: dict[tuple[int, int], str] = {}

        patch_llama_server(monkeypatch)
        test_engine = NarrativeEngine(
            db_path=str(tmp_path / db_name),
            repo_id="test/model",
        )

        async def _execute():
            turn1_story_started = asyncio.Event()
            allow_turn1_story_finish = asyncio.Event()
            turn2_first_char_started = asyncio.Event()
            allow_turn2_first_char_finish = asyncio.Event()

            await test_engine.initialize()
            try:
                template = test_engine.create_template_narrative_with_background("Harbor", "Foggy port", "SITUATION_0")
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

                    def count_tokens(self, text: str) -> int:
                        return len(text.encode("utf-8"))

                    async def create(self, **kwargs):
                        prompt = kwargs["messages"][0]["content"]

                        if kwargs.get("stream"):
                            self.story_call_count += 1
                            turn_num = self.story_call_count
                            execution_log.append(("story", turn_num))
                            story_prompts[turn_num] = prompt

                            if overlap and turn_num == 1:
                                turn1_story_started.set()
                                await asyncio.wait_for(allow_turn1_story_finish.wait(), timeout=5)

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
                            return make_stream([payload])

                        schema_title = extract_schema_title(kwargs)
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
                            await asyncio.wait_for(allow_turn2_first_char_finish.wait(), timeout=5)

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
                        return make_completion(payload)

                fake_model = FakeModel()
                service = local_model_service.LocalModelService(
                    database=test_engine.database,
                    model_path="unused.gguf",
                    n_gpu_layers=0,
                    n_ctx=100_000,
                )
                attach_fake_llm(
                    service,
                    create=fake_model.create,
                    count_tokens=fake_model.count_tokens,
                )
                await service.start()
                try:
                    if overlap:
                        # Turn 1 starts; Turn 2 arrives before Turn 1 story generation finishes.
                        queue1 = await service.schedule_story_creation(story.id, "USER_INPUT_1")
                        await asyncio.wait_for(turn1_story_started.wait(), timeout=5)
                        assert turn1_story_started.is_set()

                        queue2 = await service.schedule_story_creation(story.id, "USER_INPUT_2")
                        await asyncio.sleep(0)
                        assert 2 not in story_prompts
                        allow_turn1_story_finish.set()

                        # Wait until Turn 2's character update batch is in progress, then submit Turn 3
                        # while Turn 2's character updates have not yet committed.
                        await asyncio.wait_for(turn2_first_char_started.wait(), timeout=5)
                        assert turn2_first_char_started.is_set()

                        queue3 = await service.schedule_story_creation(story.id, "USER_INPUT_3")
                        await asyncio.sleep(0)
                        assert 3 not in story_prompts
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

    # Overlapping requests must produce byte-for-byte identical prompts and preserve
    # per-turn execution boundaries compared to waiting for each prior turn to finish.
    assert overlap_run["story_prompts"] == sequential_run["story_prompts"]
    assert overlap_run["char_update_prompts"] == sequential_run["char_update_prompts"]

    events1, events2, events3 = overlap_run["events"]
    story_prompts = overlap_run["story_prompts"]
    char_update_prompts = overlap_run["char_update_prompts"]

    # All three turns completed cleanly with sequential turn_index values.
    assert events1[-1].type is StreamQueueItemType.done
    assert events2[-1].type is StreamQueueItemType.done
    assert events3[-1].type is StreamQueueItemType.done
    assert events1[-1].content.turn_index == 1
    assert events2[-1].content.turn_index == 2
    assert events3[-1].content.turn_index == 3

    # Pending user inputs never preempted in-flight story or batched character updates.
    for run_result in (overlap_run, sequential_run):
        run_log = run_result["execution_log"]
        assert len(run_log) == 9
        for turn_idx in (1, 2, 3):
            base = (turn_idx - 1) * 3
            assert run_log[base] == ("story", turn_idx)
            assert set(run_log[base + 1 : base + 3]) == {
                ("character_update", turn_idx, alice_id),
                ("character_update", turn_idx, bob_id),
            }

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
    template = engine.create_template_narrative_with_background("Citadel", "Ancient keep", "Calm evening.")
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
    next_turn_story_prompts: list[str] = []
    schedule_summary_invocations: list[tuple[list[int], int]] = []

    patch_llama_server(monkeypatch)

    async def run():
        first_char_update_started = asyncio.Event()
        allow_first_char_update_finish = asyncio.Event()

        class FakeModel:
            def __init__(self):
                self.story_calls = 0

            def count_tokens(self, text: str) -> int:
                return len(text.encode("utf-8"))

            async def create(self, **kwargs):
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
                    return make_stream([payload])

                schema_title = extract_schema_title(kwargs)
                if schema_title == "CharacterUpdateResponse":
                    char_id = _extract_target_character_id(
                        prompt,
                        EN_PROMPT_PACK.character_update_target_header,
                    )
                    execution_log.append(("character_update", char_id))

                    if char_id == charlie.id:
                        first_char_update_started.set()
                        await asyncio.wait_for(allow_first_char_update_finish.wait(), timeout=5)

                    payload = json.dumps(
                        {
                            "new_memory": f"Turn 5 memory for {char_id}: " + ("n" * 440),
                            "opinion_alter": {"alter_data": []},
                            "new_status": f"Updated status for {char_id}",
                        }
                    )
                    return make_completion(payload)

                if schema_title == "CharacterMemorySummaryResponse":
                    char_id = _extract_target_character_id(
                        prompt,
                        EN_PROMPT_PACK.memory_summary_character_header,
                    )
                    execution_log.append(("memory_summary", char_id))
                    payload = json.dumps(
                        {"new_summary": f"Compacted memory summary for character {char_id}."}
                    )
                    return make_completion(payload)

                if schema_title == "StorySummaryResponse":
                    execution_log.append(("story_summary", None))
                    return make_completion(json.dumps({"new_summary": "Story summary."}))

                raise AssertionError(f"Unexpected schema title: {schema_title}")

        fake_model = FakeModel()
        service = local_model_service.LocalModelService(
            database=engine.database,
            model_path="unused.gguf",
            n_gpu_layers=0,
            n_ctx=calibrated_n_ctx,
        )
        attach_fake_llm(
            service,
            create=fake_model.create,
            count_tokens=fake_model.count_tokens,
        )

        original_build_memory_summaries = service._build_character_memory_summary_tasks_if_needed

        async def spy_build_memory_summaries(session_narrative_id: int, character_ids: list[int]):
            completed_updates = sum(1 for kind, _ in execution_log if kind == "character_update")
            schedule_summary_invocations.append((list(character_ids), completed_updates))
            return await original_build_memory_summaries(session_narrative_id, character_ids)

        monkeypatch.setattr(
            service,
            "_build_character_memory_summary_tasks_if_needed",
            spy_build_memory_summaries,
        )

        await service.start()
        try:
            queue1 = await service.schedule_story_creation(story.id, "Advance to turn 5.")
            await asyncio.wait_for(first_char_update_started.wait(), timeout=5)
            assert first_char_update_started.is_set()

            # While character updates are still in progress, enqueue a follow-up user input too.
            queue2 = await service.schedule_story_creation(story.id, "Follow-up turn 6.")
            await asyncio.sleep(0)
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
    template = engine.create_template_narrative_with_background("Keep", "Stone fortress", "Before.")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Scout", "Calm")
    bob = engine.create_session_character(story.id, "Bob", "Guard", "Calm")
    charlie = engine.create_session_character(story.id, "Charlie", "Medic", "Calm")
    for src in (alice, bob, charlie):
        for dst in (alice, bob, charlie):
            if src.id != dst.id:
                engine.create_session_character_opinion(story.id, src.id, dst.id, "Neutral")

    execution_log: list[tuple[str, int]] = []
    patch_llama_server(monkeypatch)

    async def run():
        first_update_started = asyncio.Event()
        allow_first_update_finish = asyncio.Event()

        class FakeModel:
            def count_tokens(self, text: str) -> int:
                return len(text.encode("utf-8"))

            async def create(self, **kwargs):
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
                    return make_stream([payload])

                schema_title = extract_schema_title(kwargs)
                if schema_title == "CharacterUpdateResponse":
                    char_id = _extract_target_character_id(
                        prompt,
                        EN_PROMPT_PACK.character_update_target_header,
                    )
                    execution_log.append(("character_update", char_id))
                    if char_id == bob.id:
                        first_update_started.set()
                        await asyncio.wait_for(allow_first_update_finish.wait(), timeout=5)
                    payload = json.dumps(
                        {
                            "new_memory": f"Heard bell ({char_id}).",
                            "opinion_alter": {"alter_data": []},
                            "new_status": f"Alert ({char_id})",
                        }
                    )
                    return make_completion(payload)

                if schema_title == "CharacterMemorySummaryResponse":
                    execution_log.append(("memory_summary", charlie.id))
                    return make_completion(json.dumps({"new_summary": "Charlie summary."}))

                raise AssertionError(f"Unexpected schema title: {schema_title}")

        fake_model = FakeModel()
        service = local_model_service.LocalModelService(
            database=engine.database,
            model_path="unused.gguf",
            n_gpu_layers=0,
            n_ctx=100_000,
        )
        attach_fake_llm(
            service,
            create=fake_model.create,
            count_tokens=fake_model.count_tokens,
        )

        await service.start()
        try:
            queue = await service.schedule_story_creation(story.id, "Ring the bell.")
            await asyncio.wait_for(first_update_started.wait(), timeout=5)
            assert first_update_started.is_set()

            # Enqueue a memory summary task while character updates are still mid-flight.
            await service.task_queue.put(
                SummaryTask(
                    priority=SUMMARY_PRIORITY,
                    memory_tasks=[
                        CharacterMemorySummaryTask(
                            prompt="Summarize Charlie's memory.",
                            validation_context=service.llm_service.build_validation_context(),
                            new_cutoff_index=1,
                            session_character_id=charlie.id,
                        )
                    ],
                )
            )
            await asyncio.sleep(0)
            allow_first_update_finish.set()

            events = await _drain_stream(service, queue)
            await service.task_queue.join()
            return events
        finally:
            allow_first_update_finish.set()
            await service.stop()

    events = asyncio.run(run())

    assert events[-1].type is StreamQueueItemType.done
    # Batched character updates complete atomically within StoryCreationTask before
    # the worker dequeues Charlie's queued SUMMARY_PRIORITY memory summary.
    assert len(execution_log) == 3
    assert set(execution_log[:2]) == {
        ("character_update", alice.id),
        ("character_update", bob.id),
    }
    assert execution_log[2] == ("memory_summary", charlie.id)
    refreshed_charlie = engine.get_session_character(charlie.id)
    assert refreshed_charlie.memory_cutoff_index == 1
    assert refreshed_charlie.pre_cutoff_memory_summary == "Charlie summary."


def test_multiple_pending_user_inputs_preserve_fifo_order_after_character_updates(
    engine,
    monkeypatch,
):
    template = engine.create_template_narrative_with_background("Plaza", "Busy square", "Quiet morning.")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Scout", "Calm")

    observed_user_inputs: list[str] = []
    patch_llama_server(monkeypatch)

    async def run():
        turn1_story_started = asyncio.Event()
        allow_turn1_story_finish = asyncio.Event()

        class FakeModel:
            def __init__(self):
                self.story_calls = 0

            def count_tokens(self, text: str) -> int:
                return len(text.encode("utf-8"))

            async def create(self, **kwargs):
                prompt = kwargs["messages"][0]["content"]
                if kwargs.get("stream"):
                    self.story_calls += 1
                    match = re.search(r"===User Input===\n([^\n]+)", prompt)
                    assert match is not None
                    user_input = match.group(1)
                    observed_user_inputs.append(user_input)

                    if self.story_calls == 1:
                        turn1_story_started.set()
                        await asyncio.wait_for(allow_turn1_story_finish.wait(), timeout=5)

                    payload = json.dumps(
                        {
                            "contents": [{"kind": "Narration", "content": f"Scene for {user_input}"}],
                            "event_summary": f"Summary for {user_input}",
                            "new_world_situation": f"After {user_input}",
                            # Turn 1 runs character updates while 3 pending
                            # USER_INPUT_PRIORITY tasks (T2, T3, T4) sit in the heap.
                            "involved_character_ids": [alice.id] if self.story_calls == 1 else [],
                        }
                    )
                    return make_stream([payload])

                payload = json.dumps(
                    {
                        "new_memory": "Alice saw turn 1.",
                        "opinion_alter": {"alter_data": []},
                        "new_status": "Alert",
                    }
                )
                return make_completion(payload)

        fake_model = FakeModel()
        service = local_model_service.LocalModelService(
            database=engine.database,
            model_path="unused.gguf",
            n_gpu_layers=0,
            n_ctx=100_000,
        )
        attach_fake_llm(
            service,
            create=fake_model.create,
            count_tokens=fake_model.count_tokens,
        )

        await service.start()
        try:
            q1 = await service.schedule_story_creation(story.id, "INPUT_1")
            await asyncio.wait_for(turn1_story_started.wait(), timeout=5)
            assert turn1_story_started.is_set()

            # Queue 3 same-priority user inputs while Turn 1 is still streaming.
            q2 = await service.schedule_story_creation(story.id, "INPUT_2")
            q3 = await service.schedule_story_creation(story.id, "INPUT_3")
            q4 = await service.schedule_story_creation(story.id, "INPUT_4")
            await asyncio.sleep(0)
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


def test_llama_server_startup_flags_and_tokenize_endpoint(tmp_path, monkeypatch):
    fake_bin = tmp_path / "llama-bin" / "llama-server"
    fake_bin.parent.mkdir(parents=True)
    fake_bin.write_text("", encoding="utf-8")

    spawned_calls: list[tuple[tuple[str, ...], dict]] = []

    class FakeStderr:
        async def readline(self):
            return b""

    class FakeProc:
        def __init__(self):
            self.returncode = None
            self.stderr = FakeStderr()
            self.terminated = False

        def terminate(self):
            self.terminated = True
            self.returncode = 0

        def kill(self):
            self.returncode = -9

        async def wait(self):
            return self.returncode

    async def fake_ensure_llama_server(release_tag=None):
        return fake_bin

    async def fake_create_subprocess_exec(*cmd, **kwargs):
        spawned_calls.append((cmd, kwargs))
        return FakeProc()

    async def fake_wait_ready(self, timeout=60.0):
        return None

    monkeypatch.setattr(local_model_service, "ensure_llama_server", fake_ensure_llama_server)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr(local_model_service.LocalModelService, "_wait_for_server_ready", fake_wait_ready)

    async def run():
        for apply_q8, custom_concurrency in (
            (True, None),
            (False, 2),
        ):
            kwargs = {}
            if custom_concurrency is not None:
                kwargs["max_concurrency"] = custom_concurrency
            service = local_model_service.LocalModelService(
                database=None,
                model_path="model.gguf",
                n_gpu_layers=-1,
                n_ctx=4096,
                apply_kv_q8_quantization=apply_q8,
                **kwargs,
            )
            transport = httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={"tokens": [1, 2, 3, 4]},
                )
            )
            service._sync_http.close()
            service._sync_http = httpx.Client(base_url=service.base_url, transport=transport)

            await service.start()
            try:
                assert service.is_worker_running()
                assert service.count_tokens("hello world") == 4
            finally:
                await service.stop()

    asyncio.run(run())

    assert len(spawned_calls) == 2
    q8_cmd, q8_kwargs = spawned_calls[0]
    plain_cmd, plain_kwargs = spawned_calls[1]

    assert q8_cmd[0] == str(fake_bin)
    assert "-ctk" in q8_cmd and "q8_0" in q8_cmd and "-fa" in q8_cmd
    assert q8_cmd[q8_cmd.index("-np") + 1] == str(MAX_CONCURRENCY)
    assert q8_cmd[q8_cmd.index("-c") + 1] == str(4096 * MAX_CONCURRENCY)
    assert "--reasoning" in q8_cmd and q8_cmd[q8_cmd.index("--reasoning") + 1] == "auto"
    assert "--kv-unified" in q8_cmd
    assert str(fake_bin.parent) in q8_kwargs["env"]["LD_LIBRARY_PATH"]

    assert plain_cmd[0] == str(fake_bin)
    assert "-ctk" not in plain_cmd and "-fa" not in plain_cmd
    assert plain_cmd[plain_cmd.index("-np") + 1] == "2"
    assert plain_cmd[plain_cmd.index("-c") + 1] == str(4096 * 2)
    assert "--reasoning" in plain_cmd and plain_cmd[plain_cmd.index("--reasoning") + 1] == "auto"
    assert "--kv-unified" in plain_cmd
    assert str(fake_bin.parent) in plain_kwargs["env"]["LD_LIBRARY_PATH"]


def test_main_observers_and_diagnostics_work_with_llama_server_client(
    tmp_path,
    monkeypatch,
    capsys,
):
    import main as main_module

    async def fake_create(**kwargs):
        schema_title = extract_schema_title(kwargs)
        if schema_title == "StoryCreationResponse":
            payload = json.dumps(
                {
                    "contents": [{"kind": "Narration", "content": "항구에 안개가 깔렸다."}],
                    "event_summary": "항구에 안개가 깔렸다.",
                    "new_world_situation": "안개가 짙어졌다.",
                    "involved_character_ids": [],
                },
                ensure_ascii=False,
            )
            return make_stream([payload])
        if schema_title == "StorySummaryResponse":
            return make_completion(
                json.dumps({"new_summary": "이전 항구 사건 요약."}, ensure_ascii=False)
            )
        raise AssertionError(f"Unexpected schema_title: {schema_title}")

    patch_llama_server(
        monkeypatch,
        create=fake_create,
        count_tokens=lambda text: max(1, len(text)),
    )
    monkeypatch.setattr(
        "narrative_engine.engine.resolve_model_path",
        lambda **kwargs: str(tmp_path / "dummy.gguf"),
    )

    async def run():
        async with NarrativeEngine(
            db_path=str(tmp_path / "main_check.db"),
            repo_id="test/model",
            n_ctx=32768,
            language="ko",
        ) as test_engine:
            await test_engine.initialize()
            main_module.attach_prompt_printer(test_engine)
            main_module.attach_raw_output_printer(test_engine)
            main_module.attach_summary_observer(test_engine)
            main_module.enable_demo_summary_trigger(
                test_engine, trigger_ratio=0.01, target_ratio=0.005
            )

            template = test_engine.create_template_narrative_with_background("항구", "세계관", "초기 상황")
            test_engine.create_template_character_with_background(template.id, "미라", "지도 제작자", "대기 중")
            story = test_engine.create_session_narrative(template.id)
            mira = test_engine.list_session_characters(session_narrative_id=story.id)[0]

            for idx in range(3):
                turn = test_engine.create_session_turn(
                    story.id,
                    f"입력 {idx}",
                    [],
                    event_summary=f"사건 {idx}",
                )
                test_engine.create_session_dialogue(
                    turn.id, f"서술 {idx}", 0, DialogueType.Narration
                )
                test_engine.create_session_character_memory(
                    mira.id, turn.id, f"기억 {idx}"
                )

            turn_id, _ = await main_module.stream_story_turn(
                test_engine, story.id, "주변을 살핀다."
            )
            assert turn_id is not None
            await test_engine.local_model_service.task_queue.join()
            main_module.print_prompt_token_diagnostics(test_engine, story.id)
            main_module.print_character_memory_summary_prompt_preview(
                test_engine, mira.id, target_turn_index=2
            )

    asyncio.run(run())
    captured = capsys.readouterr().out
    assert "[LLM 프롬프트 #" in captured
    assert "[LLM Raw 출력 #" in captured
    assert "[요약 프롬프트 #" in captured
    assert "[요약 LLM 생성 값 #" in captured
    assert "다음 턴 프롬프트 토큰 크기 및 압축 진단" in captured
    assert "캐릭터 기억 요약 프롬프트 미리보기" in captured


def test_llama_server_manager_selects_compatible_cuda_and_cudart_assets():
    from narrative_engine.llama_server_manager import _select_release_assets

    releases = [
        {
            "tag_name": "b13171",
            "assets": [
                {"name": "cudart-llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz"},
                {"name": "cudart-llama-b13171-bin-ubuntu-cuda-13.5-x64.tar.gz"},
                {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip"},
                {"name": "cudart-llama-bin-win-cuda-13.5-x64.zip"},
                {"name": "llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz"},
                {"name": "llama-b13171-bin-ubuntu-cuda-13.5-x64.tar.gz"},
                {"name": "llama-b13171-bin-ubuntu-vulkan-x64.tar.gz"},
                {"name": "llama-b13171-bin-ubuntu-x64.tar.gz"},
                {"name": "llama-b13171-bin-win-cuda-12.4-x64.zip"},
                {"name": "llama-b13171-bin-win-cuda-13.5-x64.zip"},
            ],
        }
    ]

    server, cudart = _select_release_assets(
        releases,
        keywords=["ubuntu-cuda-", "ubuntu-vulkan-x64", "ubuntu-x64"],
        arch="x64",
        driver_cuda_version=(13, 5),
    )
    assert server["name"] == "llama-b13171-bin-ubuntu-cuda-13.5-x64.tar.gz"
    assert cudart["name"] == "cudart-llama-b13171-bin-ubuntu-cuda-13.5-x64.tar.gz"

    server_12, cudart_12 = _select_release_assets(
        releases,
        keywords=["ubuntu-cuda-", "ubuntu-vulkan-x64", "ubuntu-x64"],
        arch="x64",
        driver_cuda_version=(12, 9),
    )
    assert server_12["name"] == "llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz"
    assert cudart_12["name"] == "cudart-llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz"

    win_server, win_cudart = _select_release_assets(
        releases,
        keywords=["win-cuda-", "win-vulkan-x64", "win-cpu-x64"],
        arch="x64",
        driver_cuda_version=(13, 5),
    )
    assert win_server["name"] == "llama-b13171-bin-win-cuda-13.5-x64.zip"
    assert win_cudart["name"] == "cudart-llama-bin-win-cuda-13.5-x64.zip"


def test_stream_story_creation_retries_on_mismatched_speaker_name_for_allowed_id(
    tmp_path,
    monkeypatch,
):
    patch_llama_server(monkeypatch)
    monkeypatch.setattr(
        "narrative_engine.engine.resolve_model_path",
        lambda **kwargs: str(tmp_path / "test-model.gguf"),
    )

    captured_story_prompts: list[str] = []
    captured_char_prompts: list[str] = []
    stream_closed_flags: list[bool] = []
    trailing_chunks_consumed: list[bool] = []

    async def run():
        async with NarrativeEngine(
            db_path=str(tmp_path / "speaker_name_retry.db"),
            repo_id="test/model",
            n_ctx=32768,
            language="ko",
        ) as test_engine:
            await test_engine.initialize()
            template = test_engine.create_template_narrative_with_background("항구", "지하 수로", "긴박한 대치")
            story = test_engine.create_session_narrative(template.id)
            mira = test_engine.create_session_character(story.id, "미라", "지도 제작자", "분노")
            doyun = test_engine.create_session_character(story.id, "도윤", "경비대원", "냉정")
            test_engine.create_session_character_opinion(story.id, mira.id, doyun.id, "의심")
            test_engine.create_session_character_opinion(story.id, doyun.id, mira.id, "경계")

            class MismatchedNameFakeLLM:
                def __init__(self):
                    self.story_calls = 0
                    self.char_calls = 0

                def count_tokens(self, text: str) -> int:
                    return len(text.encode("utf-8"))

                async def create(self, **kwargs):
                    prompt = kwargs["messages"][0]["content"]
                    if kwargs.get("stream"):
                        self.story_calls += 1
                        captured_story_prompts.append(prompt)
                        if self.story_calls == 1:
                            # Stream incrementally across chunks:
                            # 1) Narration #1, 2) Narration #2, 3) invalid Dialogue ('선원' + 도윤's id)
                            # split across two chunks, 4) trailing Dialogue & tail (must never be consumed).
                            chunks = [
                                '{"contents":[{"kind":"Narration","content":"1차 서술 #1"},',
                                '{"kind":"Narration","content":"1차 서술 #2"},',
                                f'{{"kind":"Dialogue","speaker_name":"선원","speaker_id":{doyun.id},',
                                '"content":"찾았다. 열쇠를 내놔라."},',
                                (
                                    f'{{"kind":"Dialogue","speaker_name":"도윤","speaker_id":{doyun.id},'
                                    '"content":"움직이지 마라."}],'
                                    '"event_summary":"선원들이 열쇠를 요구했다.",'
                                    '"new_world_situation":"포위되었다.",'
                                    f'"involved_character_ids":[{mira.id}]}}'
                                ),
                            ]

                            async def tracked_stream():
                                closed_idx = len(stream_closed_flags)
                                stream_closed_flags.append(False)
                                trailing_chunks_consumed.append(False)
                                try:
                                    idx = 0
                                    async for chunk in make_stream(chunks):
                                        if idx == len(chunks) - 1:
                                            trailing_chunks_consumed[closed_idx] = True
                                        idx += 1
                                        yield chunk
                                finally:
                                    stream_closed_flags[closed_idx] = True

                            return tracked_stream()

                        good_chunks = [
                            '{"contents":[{"kind":"Narration","content":"무장한 선원들이 나타나 \'찾았다. 열쇠를 내놔라.\'라고 외쳤다."},',
                            f'{{"kind":"Dialogue","speaker_name":"도윤","speaker_id":{doyun.id},"content":"움직이지 마라. 열쇠를 넘겨라."}},',
                            f'{{"kind":"Dialogue","speaker_name":"미라","speaker_id":{mira.id},"content":"배신자...?"}}],',
                            (
                                '"event_summary":"선원들이 나타났고 도윤이 미라에게 열쇠를 요구했다.",'
                                '"new_world_situation":"미라와 도윤이 지하 수로에서 대치 중이다.",'
                                f'"involved_character_ids":[{mira.id}]}}'
                            ),
                        ]
                        return make_stream(good_chunks)

                    self.char_calls += 1
                    captured_char_prompts.append(prompt)
                    if self.char_calls == 1:
                        # First character update attempt also mismatches target_character_name.
                        return make_completion(
                            json.dumps(
                                {
                                    "new_status": "경계하며 도주를 노린다.",
                                    "new_memory": "도윤과 선원들에게 배신당했다.",
                                    "opinion_alter": {
                                        "alter_data": [
                                            {
                                                "target_character_name": "선원",
                                                "target_character_id": doyun.id,
                                                "new_opinion": "절대 믿을 수 없다.",
                                            }
                                        ]
                                    },
                                },
                                ensure_ascii=False,
                            )
                        )

                    return make_completion(
                        json.dumps(
                            {
                                "new_status": "경계하며 도주를 노린다.",
                                "new_memory": "도윤의 배신을 확인했다.",
                                "opinion_alter": {
                                    "alter_data": [
                                        {
                                            "target_character_name": "도윤",
                                            "target_character_id": doyun.id,
                                            "new_opinion": "밀수 조직과 한패인 배신자다.",
                                        }
                                    ]
                                },
                            },
                            ensure_ascii=False,
                        )
                    )

            fake_llm = MismatchedNameFakeLLM()
            attach_fake_llm(
                test_engine.local_model_service,
                create=fake_llm.create,
                count_tokens=fake_llm.count_tokens,
            )

            events = [
                event
                async for event in test_engine.stream_story_creation(
                    story.id,
                    "선원들이 나타나고 도윤이 미라를 막아선다.",
                )
            ]
            persisted_turns = test_engine.list_session_turns(session_narrative_id=story.id)
            persisted_turn = (
                test_engine.get_session_turn(persisted_turns[0].id)
                if persisted_turns
                else None
            )
            opinions = test_engine.list_session_character_opinions(story.id, mira.id)
            return events, persisted_turns, persisted_turn, opinions, mira.id, doyun.id

    events, persisted_turns, persisted_turn, opinions, mira_id, doyun_id = asyncio.run(run())

    # Exact stream queue event timeline:
    # - Items emitted before the mismatched Dialogue arrive as `content`
    # - The mismatched '선원' Dialogue is NOT emitted; `error_retry` is put on the stream queue
    # - Trailing chunks after the bad Dialogue are never consumed and the stream is closed
    # - The retried attempt streams fresh `content` items and finishes with `done`
    event_summary = [
        (
            event.type,
            getattr(event.content, "kind", None),
            getattr(event.content, "speaker_name", None),
            getattr(event.content, "content", None),
        )
        for event in events
    ]
    assert event_summary == [
        (StreamQueueItemType.content, "Narration", None, "1차 서술 #1"),
        (StreamQueueItemType.content, "Narration", None, "1차 서술 #2"),
        (StreamQueueItemType.error_retry, None, None, None),
        (
            StreamQueueItemType.content,
            "Narration",
            None,
            "무장한 선원들이 나타나 '찾았다. 열쇠를 내놔라.'라고 외쳤다.",
        ),
        (StreamQueueItemType.content, "Dialogue", "도윤", "움직이지 마라. 열쇠를 넘겨라."),
        (StreamQueueItemType.content, "Dialogue", "미라", "배신자...?"),
        (StreamQueueItemType.done, None, None, None),
    ]
    assert trailing_chunks_consumed == [False]
    assert stream_closed_flags == [True]

    # Retry feedback for story creation explained the speaker_name/speaker_id mismatch.
    assert len(captured_story_prompts) == 2
    assert (
        f"speaker_name '선원' does not match speaker_id {doyun_id} (expected '도윤')"
        in captured_story_prompts[1]
    )
    assert "Use Narration for speakers not in the allowed list." in captured_story_prompts[1]

    # Retry feedback for character update explained the target_character_name mismatch.
    assert len(captured_char_prompts) == 2
    assert (
        f"target_character_name '선원' does not match target_character_id {doyun_id} (expected '도윤')"
        in captured_char_prompts[1]
    )

    # Final persisted turn contains ONLY the retried narration & dialogues (not attempt 1).
    assert len(persisted_turns) == 1
    assert persisted_turn is not None
    dialogues = persisted_turn.session_dialogues
    assert [(d.kind, d.speaker_id, d.content) for d in dialogues] == [
        (
            DialogueType.Narration,
            None,
            "무장한 선원들이 나타나 '찾았다. 열쇠를 내놔라.'라고 외쳤다.",
        ),
        (DialogueType.Dialogue, doyun_id, "움직이지 마라. 열쇠를 넘겨라."),
        (DialogueType.Dialogue, mira_id, "배신자...?"),
    ]
    assert opinions[0].opinion == "밀수 조직과 한패인 배신자다."


def test_stream_story_creation_emits_error_fail_after_exhausting_speaker_name_retries(
    tmp_path,
    monkeypatch,
):
    patch_llama_server(monkeypatch)
    monkeypatch.setattr(
        "narrative_engine.engine.resolve_model_path",
        lambda **kwargs: str(tmp_path / "test-model.gguf"),
    )

    story_calls = 0
    char_calls = 0

    async def run():
        async with NarrativeEngine(
            db_path=str(tmp_path / "speaker_name_exhaust.db"),
            repo_id="test/model",
            n_ctx=32768,
            language="ko",
        ) as test_engine:
            await test_engine.initialize()
            template = test_engine.create_template_narrative_with_background("항구", "지하 수로", "초기 상황")
            story = test_engine.create_session_narrative(template.id)
            mira = test_engine.create_session_character(story.id, "미라", "지도 제작자", "분노")
            doyun = test_engine.create_session_character(story.id, "도윤", "경비대원", "냉정")
            test_engine.create_session_character_opinion(story.id, mira.id, doyun.id, "의심")
            test_engine.create_session_character_opinion(story.id, doyun.id, mira.id, "경계")

            async def always_mismatch_create(**kwargs):
                nonlocal story_calls, char_calls
                if kwargs.get("stream"):
                    story_calls += 1
                    attempt = story_calls
                    return make_stream(
                        [
                            f'{{"contents":[{{"kind":"Narration","content":"시도 {attempt} 서술"}},',
                            f'{{"kind":"Dialogue","speaker_name":"선원","speaker_id":{doyun.id},"content":"열쇠를 내놔라."}}],',
                            f'"event_summary":"요약","new_world_situation":"변화","involved_character_ids":[{mira.id}]}}',
                        ]
                    )
                char_calls += 1
                raise AssertionError("Character update must not run when story creation fails.")

            attach_fake_llm(
                test_engine.local_model_service,
                create=always_mismatch_create,
                count_tokens=lambda text: len(text.encode("utf-8")),
            )

            events = [
                event
                async for event in test_engine.stream_story_creation(
                    story.id,
                    "선원들이 나타난다.",
                )
            ]
            turns = test_engine.list_session_turns(session_narrative_id=story.id)
            situation = test_engine.get_session_narrative(story.id).situation
            return events, turns, situation

    events, turns, situation = asyncio.run(run())

    # Default max_retries=3 -> 4 total attempts:
    # 3 `error_retry` events followed by `error_fail`, never emitting the mismatched Dialogue.
    assert story_calls == 4
    assert char_calls == 0
    assert [event.type for event in events] == [
        StreamQueueItemType.content,
        StreamQueueItemType.error_retry,
        StreamQueueItemType.content,
        StreamQueueItemType.error_retry,
        StreamQueueItemType.content,
        StreamQueueItemType.error_retry,
        StreamQueueItemType.content,
        StreamQueueItemType.error_fail,
    ]
    assert all(
        getattr(event.content, "kind", None) == "Narration"
        for event in events
        if event.type is StreamQueueItemType.content
    )
    assert turns == []
    assert situation == "초기 상황"


def test_character_updates_run_concurrently_and_respect_max_concurrency_limit(
    engine,
    monkeypatch,
):
    template = engine.create_template_narrative_with_background("Arena", "Grand hall", "Before.")
    story = engine.create_session_narrative(template.id)
    characters = [
        engine.create_session_character(story.id, f"Char{i}", f"Role {i}", "Calm")
        for i in range(5)
    ]
    for src in characters:
        for dst in characters:
            if src.id != dst.id:
                engine.create_session_character_opinion(story.id, src.id, dst.id, "Neutral")

    in_flight = 0
    peak_in_flight = 0
    seen_char_ids: list[int] = []
    patch_llama_server(monkeypatch)

    async def run():
        nonlocal in_flight, peak_in_flight
        reached_limit = asyncio.Event()

        async def fake_create(**kwargs):
            nonlocal in_flight, peak_in_flight
            prompt = kwargs["messages"][0]["content"]
            if kwargs.get("stream"):
                payload = json.dumps(
                    {
                        "contents": [{"kind": "Narration", "content": "Everyone reacts."}],
                        "event_summary": "Everyone reacted.",
                        "new_world_situation": "After.",
                        "involved_character_ids": [c.id for c in characters],
                    }
                )
                return make_stream([payload])

            char_id = _extract_target_character_id(
                prompt,
                EN_PROMPT_PACK.character_update_target_header,
            )
            seen_char_ids.append(char_id)
            in_flight += 1
            peak_in_flight = max(peak_in_flight, in_flight)
            try:
                if in_flight == 2:
                    reached_limit.set()
                await asyncio.wait_for(reached_limit.wait(), timeout=2)
                await asyncio.sleep(0.01)
            finally:
                in_flight -= 1

            return make_completion(
                json.dumps(
                    {
                        "new_memory": f"Memory for {char_id}",
                        "opinion_alter": {"alter_data": []},
                        "new_status": f"Status {char_id}",
                    }
                )
            )

        service = local_model_service.LocalModelService(
            database=engine.database,
            model_path="unused.gguf",
            n_gpu_layers=0,
            n_ctx=100_000,
            max_concurrency=2,
        )
        attach_fake_llm(
            service,
            create=fake_create,
            count_tokens=lambda text: len(text.encode("utf-8")),
        )

        await service.start()
        try:
            queue = await service.schedule_story_creation(story.id, "Signal the crowd.")
            events = await _drain_stream(service, queue)
            await service.join_task_queue()
            return events
        finally:
            await service.stop()

    events = asyncio.run(run())

    assert events[-1].type is StreamQueueItemType.done
    assert peak_in_flight == 2
    assert set(seen_char_ids) == {c.id for c in characters}
    for char in characters:
        refreshed = engine.get_session_character(char.id)
        assert refreshed.status == f"Status {char.id}"
        memories = engine.list_session_character_memories_for_character(char.id)
        assert [m.memory for m in memories] == [f"Memory for {char.id}"]


def test_character_update_batch_cancels_siblings_and_rolls_back_on_failure(
    engine,
    monkeypatch,
):
    template = engine.create_template_narrative_with_background("Vault", "Deep vault", "Sealed.")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Scout", "Calm")
    bob = engine.create_session_character(story.id, "Bob", "Guard", "Calm")
    charlie = engine.create_session_character(story.id, "Charlie", "Scholar", "Calm")
    for src in (alice, bob, charlie):
        for dst in (alice, bob, charlie):
            if src.id != dst.id:
                engine.create_session_character_opinion(story.id, src.id, dst.id, "Neutral")

    cancelled_ids: set[int] = set()
    patch_llama_server(monkeypatch)

    async def run():
        slow_started = {alice.id: asyncio.Event(), charlie.id: asyncio.Event()}
        never_set = asyncio.Event()

        async def fake_create(**kwargs):
            prompt = kwargs["messages"][0]["content"]
            if kwargs.get("stream"):
                payload = json.dumps(
                    {
                        "contents": [{"kind": "Narration", "content": "The lock snaps."}],
                        "event_summary": "The lock snapped.",
                        "new_world_situation": "Unlocked.",
                        "involved_character_ids": [alice.id, bob.id, charlie.id],
                    }
                )
                return make_stream([payload])

            char_id = _extract_target_character_id(
                prompt,
                EN_PROMPT_PACK.character_update_target_header,
            )
            if char_id in slow_started:
                slow_started[char_id].set()
                try:
                    await never_set.wait()
                except asyncio.CancelledError:
                    cancelled_ids.add(char_id)
                    raise

            # Wait until both sibling tasks are actively running, then fail validation.
            await asyncio.wait_for(slow_started[alice.id].wait(), timeout=2)
            await asyncio.wait_for(slow_started[charlie.id].wait(), timeout=2)
            return make_completion("{}")

        service = local_model_service.LocalModelService(
            database=engine.database,
            model_path="unused.gguf",
            n_gpu_layers=0,
            n_ctx=100_000,
            max_concurrency=3,
        )
        attach_fake_llm(
            service,
            create=fake_create,
            count_tokens=lambda text: len(text.encode("utf-8")),
        )

        await service.start()
        try:
            stream_queue = asyncio.Queue()
            await service.task_queue.put(
                local_model_service.StoryCreationTask(
                    priority=local_model_service.USER_INPUT_PRIORITY,
                    session_narrative_id=story.id,
                    user_input="Open the vault.",
                    prompt="Continue.",
                    response_model=local_model_service.StoryCreationResponse,
                    error_history="",
                    stream_queue=stream_queue,
                    validation_context=service.llm_service.build_validation_context(
                        [alice.id, bob.id, charlie.id]
                    ),
                    max_retries=0,
                )
            )
            events = await _drain_stream(service, stream_queue)
            await service.join_task_queue()
            return events
        finally:
            await service.stop()

    events = asyncio.run(run())

    assert events[-1].type is StreamQueueItemType.error_fail
    assert cancelled_ids == {alice.id, charlie.id}
    assert engine.list_session_turns(session_narrative_id=story.id) == []
    assert engine.get_session_narrative(story.id).situation == "Sealed."
    for char in (alice, bob, charlie):
        assert engine.get_session_character(char.id).status == "Calm"
        assert engine.list_session_character_memories_for_character(char.id) == []


def test_max_concurrency_validation_rejects_invalid_values(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "narrative_engine.engine.resolve_model_path",
        lambda **kwargs: str(tmp_path / "test-model.gguf"),
    )
    for bad_value in (0, -1, True, False, "2"):
        with pytest.raises(ValueError, match="max_concurrency"):
            local_model_service.LocalModelService(
                database=None,
                model_path="unused.gguf",
                n_gpu_layers=0,
                n_ctx=4096,
                max_concurrency=bad_value,  # type: ignore[arg-type]
            )

    with pytest.raises(ValueError, match="max_concurrency"):
        NarrativeEngine(
            db_path=str(tmp_path / "bad_concurrency.db"),
            repo_id="test/model",
            max_concurrency=0,
        )


def test_db_validation_error_after_story_creation_does_not_retry_story_generation(
    engine,
    monkeypatch,
):
    template = engine.create_template_narrative_with_background("Tower", "High spire", "Quiet.")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Scout", "Calm")

    story_calls = 0
    patch_llama_server(monkeypatch)

    async def fake_create(**kwargs):
        nonlocal story_calls
        if kwargs.get("stream"):
            story_calls += 1
            return make_stream(
                [
                    json.dumps(
                        {
                            "contents": [{"kind": "Narration", "content": "Wind blows."}],
                            "event_summary": "Wind blew.",
                            "new_world_situation": "Windy.",
                            "involved_character_ids": [alice.id],
                        }
                    )
                ]
            )
        return make_completion(
            json.dumps(
                {
                    "new_memory": "Felt the wind.",
                    "opinion_alter": {"alter_data": []},
                    "new_status": "Cold",
                }
            )
        )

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

    def raise_db_validation_error(*args, **kwargs):
        # Simulate an unexpected Pydantic ValidationError during DB persistence.
        raise ValidationError.from_exception_data("SessionTurnCreate", [])

    monkeypatch.setattr(
        service.llm_service,
        "push_story_and_character_updates",
        raise_db_validation_error,
    )

    async def run():
        await service.start()
        try:
            queue = await service.schedule_story_creation(story.id, "Step onto the ledge.")
            events = await _drain_stream(service, queue)
            await service.join_task_queue()
            return events
        finally:
            await service.stop()

    events = asyncio.run(run())

    assert story_calls == 1
    assert StreamQueueItemType.error_retry not in [e.type for e in events]
    assert events[-1].type is StreamQueueItemType.error_fail


def test_summary_batch_runs_concurrently_and_respects_max_concurrency_limit(
    engine,
    monkeypatch,
):
    template = engine.create_template_narrative_with_background("Citadel", "Ancient keep", "Calm evening.")
    story = engine.create_session_narrative(template.id)
    characters = [
        engine.create_session_character(story.id, f"Char{i}", f"Role {i}", "Calm")
        for i in range(4)
    ]

    in_flight = 0
    peak_in_flight = 0
    seen_targets: list[tuple[str, int]] = []
    patch_llama_server(monkeypatch)

    async def run():
        nonlocal in_flight, peak_in_flight
        reached_limit = asyncio.Event()

        async def fake_create(**kwargs):
            nonlocal in_flight, peak_in_flight
            schema_title = extract_schema_title(kwargs)
            prompt = kwargs["messages"][0]["content"]
            in_flight += 1
            peak_in_flight = max(peak_in_flight, in_flight)
            try:
                if in_flight == 2:
                    reached_limit.set()
                await asyncio.wait_for(reached_limit.wait(), timeout=2)
                await asyncio.sleep(0.01)
            finally:
                in_flight -= 1

            if schema_title == "StorySummaryResponse":
                seen_targets.append(("story", story.id))
                return make_completion(json.dumps({"new_summary": "Compacted story summary."}))

            if schema_title == "CharacterMemorySummaryResponse":
                match = re.search(r"character_id=(\d+)", prompt)
                assert match is not None
                char_id = int(match.group(1))
                seen_targets.append(("memory", char_id))
                return make_completion(
                    json.dumps({"new_summary": f"Compacted memory for {char_id}."})
                )

            raise AssertionError(f"Unexpected schema title: {schema_title}")

        service = local_model_service.LocalModelService(
            database=engine.database,
            model_path="unused.gguf",
            n_gpu_layers=0,
            n_ctx=100_000,
            max_concurrency=2,
        )
        attach_fake_llm(
            service,
            create=fake_create,
            count_tokens=lambda text: len(text.encode("utf-8")),
        )

        validation_context = service.llm_service.build_validation_context()
        await service.start()
        try:
            await service.task_queue.put(
                SummaryTask(
                    priority=SUMMARY_PRIORITY,
                    story_task=StorySummaryTask(
                        prompt=f"Summarize story_id={story.id}",
                        validation_context=validation_context,
                        new_cutoff_index=3,
                        session_narrative_id=story.id,
                    ),
                    memory_tasks=[
                        CharacterMemorySummaryTask(
                            prompt=f"Summarize character_id={c.id}",
                            validation_context=validation_context,
                            new_cutoff_index=2,
                            session_character_id=c.id,
                        )
                        for c in characters
                    ],
                )
            )
            await service.join_task_queue()
        finally:
            await service.stop()

    asyncio.run(run())

    assert peak_in_flight == 2
    assert set(seen_targets) == {("story", story.id)} | {("memory", c.id) for c in characters}
    refreshed_story = engine.get_session_narrative(story.id)
    assert refreshed_story.story_cutoff_index == 3
    assert refreshed_story.pre_cutoff_story_summary == "Compacted story summary."
    for char in characters:
        refreshed_char = engine.get_session_character(char.id)
        assert refreshed_char.memory_cutoff_index == 2
        assert refreshed_char.pre_cutoff_memory_summary == f"Compacted memory for {char.id}."


def test_summary_batch_partial_failure_persists_successful_summaries_and_respects_max_retries(
    engine,
    monkeypatch,
):
    template = engine.create_template_narrative_with_background("Harbor", "Foggy docks", "Quiet.")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Scout", "Calm")
    bob = engine.create_session_character(story.id, "Bob", "Guard", "Calm")

    call_counts: dict[str, int] = {"story": 0, "alice": 0, "bob": 0}
    patch_llama_server(monkeypatch)

    async def run():
        async def fake_create(**kwargs):
            schema_title = extract_schema_title(kwargs)
            prompt = kwargs["messages"][0]["content"]
            if schema_title == "StorySummaryResponse":
                call_counts["story"] += 1
                await asyncio.sleep(0.02)
                return make_completion(json.dumps({"new_summary": "Story summary ok."}))

            if f"character_id={alice.id}" in prompt:
                call_counts["alice"] += 1
                # Always return invalid JSON payload to exhaust max_retries=1 (2 total attempts).
                return make_completion("{}")

            if f"character_id={bob.id}" in prompt:
                call_counts["bob"] += 1
                await asyncio.sleep(0.02)
                return make_completion(json.dumps({"new_summary": "Bob summary ok."}))

            raise AssertionError(f"Unexpected prompt: {prompt}")

        service = local_model_service.LocalModelService(
            database=engine.database,
            model_path="unused.gguf",
            n_gpu_layers=0,
            n_ctx=100_000,
            max_concurrency=3,
        )
        attach_fake_llm(
            service,
            create=fake_create,
            count_tokens=lambda text: len(text.encode("utf-8")),
        )

        validation_context = service.llm_service.build_validation_context()
        await service.start()
        try:
            await service.task_queue.put(
                SummaryTask(
                    priority=SUMMARY_PRIORITY,
                    story_task=StorySummaryTask(
                        prompt="Summarize story.",
                        validation_context=validation_context,
                        new_cutoff_index=4,
                        session_narrative_id=story.id,
                    ),
                    memory_tasks=[
                        CharacterMemorySummaryTask(
                            prompt=f"Summarize character_id={alice.id}",
                            validation_context=validation_context,
                            new_cutoff_index=2,
                            session_character_id=alice.id,
                            max_retries=1,
                        ),
                        CharacterMemorySummaryTask(
                            prompt=f"Summarize character_id={bob.id}",
                            validation_context=validation_context,
                            new_cutoff_index=2,
                            session_character_id=bob.id,
                        ),
                    ],
                )
            )
            await service.join_task_queue()
        finally:
            await service.stop()

    asyncio.run(run())

    # Alice exhausted max_retries=1 (1 initial + 1 retry = 2 calls) without cancelling siblings.
    assert call_counts == {"story": 1, "alice": 2, "bob": 1}

    refreshed_story = engine.get_session_narrative(story.id)
    assert refreshed_story.story_cutoff_index == 4
    assert refreshed_story.pre_cutoff_story_summary == "Story summary ok."

    refreshed_alice = engine.get_session_character(alice.id)
    assert refreshed_alice.memory_cutoff_index == 0
    assert refreshed_alice.pre_cutoff_memory_summary is None

    refreshed_bob = engine.get_session_character(bob.id)
    assert refreshed_bob.memory_cutoff_index == 2
    assert refreshed_bob.pre_cutoff_memory_summary == "Bob summary ok."


def test_story_creation_thinking_budget_adapts_to_spare_unified_context(
    engine,
    monkeypatch,
):
    template = engine.create_template_narrative_with_background("Harbor", "Foggy docks", "Quiet.")
    story = engine.create_session_narrative(template.id)
    alice = engine.create_session_character(story.id, "Alice", "Scout", "Calm")

    patch_llama_server(monkeypatch)

    def _run_case(
        *,
        n_ctx: int,
        max_concurrency: int,
        max_tokens: int,
        prompt_token_count: int,
    ) -> tuple[dict, dict]:
        captured: dict[str, dict] = {}
        tokenize_calls = 0

        def fake_count_tokens(text: str) -> int:
            nonlocal tokenize_calls
            tokenize_calls += 1
            return prompt_token_count

        async def fake_create(**kwargs):
            if kwargs.get("stream"):
                captured["story"] = kwargs
                payload = json.dumps(
                    {
                        "contents": [{"kind": "Narration", "content": "Fog rolls in."}],
                        "event_summary": "Fog rolled in.",
                        "new_world_situation": "Foggy.",
                        "involved_character_ids": [alice.id],
                    }
                )
                return make_stream([payload])

            captured["character"] = kwargs
            return make_completion(
                json.dumps(
                    {
                        "new_memory": "Saw the fog.",
                        "opinion_alter": {"alter_data": []},
                        "new_status": "Watchful",
                    }
                )
            )

        service = local_model_service.LocalModelService(
            database=engine.database,
            model_path="unused.gguf",
            n_gpu_layers=0,
            n_ctx=n_ctx,
            max_tokens=max_tokens,
            max_concurrency=max_concurrency,
        )
        attach_fake_llm(service, create=fake_create, count_tokens=fake_count_tokens)

        async def _noop_schedule_summaries(*args, **kwargs):
            return None

        monkeypatch.setattr(
            service,
            "_schedule_summaries_if_needed",
            _noop_schedule_summaries,
        )

        async def _execute():
            await service.start()
            try:
                stream_queue = await service.schedule_story_creation(story.id, "Look around.")
                events = await _drain_stream(service, stream_queue)
                await service.join_task_queue()
                assert events[-1].type is StreamQueueItemType.done
            finally:
                await service.stop()

        asyncio.run(_execute())
        return captured["story"], captured["character"], tokenize_calls

    # Case 1: Plenty of unified spare context -> thinking budget capped at max_tokens.
    story_full, char_full, tok_full = _run_case(
        n_ctx=32768,
        max_concurrency=4,
        max_tokens=4096,
        prompt_token_count=2000,
    )
    assert tok_full == 1
    assert story_full["max_tokens"] == 4096 + 4096
    assert story_full["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True}
    assert story_full["extra_body"]["thinking_budget_tokens"] == 4096
    assert char_full["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "thinking_budget_tokens" not in char_full["extra_body"]

    # Case 2: Single slot with partial spare context -> thinking budget shrunk to fit.
    # safety_margin = max(512, int(8192 * 0.03)) = 512; available = 8192 - 512 - 2048 - 5000 = 632.
    story_partial, _, tok_partial = _run_case(
        n_ctx=8192,
        max_concurrency=1,
        max_tokens=2048,
        prompt_token_count=5000,
    )
    assert tok_partial == 1
    assert story_partial["max_tokens"] == 2048 + 632
    assert story_partial["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True}
    assert story_partial["extra_body"]["thinking_budget_tokens"] == 632

    # Case 3: Prompt leaves no spare room -> thinking disabled and max_tokens preserved.
    story_tight, _, tok_tight = _run_case(
        n_ctx=8192,
        max_concurrency=1,
        max_tokens=2048,
        prompt_token_count=6000,
    )
    assert tok_tight == 1
    assert story_tight["max_tokens"] == 2048
    assert story_tight["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "thinking_budget_tokens" not in story_tight["extra_body"]

    # Case 4: Total KV pool smaller than max_tokens -> short-circuits without /tokenize,
    # no negative budget, thinking disabled.
    story_small, _, tok_small = _run_case(
        n_ctx=128,
        max_concurrency=2,
        max_tokens=4096,
        prompt_token_count=50,
    )
    assert tok_small == 0
    assert story_small["max_tokens"] == 4096
    assert story_small["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "thinking_budget_tokens" not in story_small["extra_body"]


def test_story_creation_retries_when_stream_contains_only_reasoning_chunks(
    engine,
    monkeypatch,
):
    from types import SimpleNamespace

    template = engine.create_template_narrative_with_background("Harbor", "Foggy docks", "Quiet.")
    story = engine.create_session_narrative(template.id)

    patch_llama_server(monkeypatch)
    attempts = 0

    async def reasoning_only_then_valid(**kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            async def reasoning_only_stream():
                yield SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content=None, reasoning_content="Thinking..."),
                            finish_reason="length",
                        )
                    ],
                    usage=None,
                )

            return reasoning_only_stream()

        payload = json.dumps(
            {
                "contents": [{"kind": "Narration", "content": "Recovered scene."}],
                "event_summary": "Recovered.",
                "new_world_situation": "Clear.",
                "involved_character_ids": [],
            }
        )
        return make_stream([payload])

    service = local_model_service.LocalModelService(
        database=engine.database,
        model_path="unused.gguf",
        n_gpu_layers=0,
        n_ctx=32768,
    )
    attach_fake_llm(
        service,
        create=reasoning_only_then_valid,
        count_tokens=lambda text: len(text.encode("utf-8")),
    )

    async def _execute():
        await service.start()
        try:
            stream_queue = await service.schedule_story_creation(story.id, "Wait.")
            events = await _drain_stream(service, stream_queue)
            await service.join_task_queue()
            return events
        finally:
            await service.stop()

    events = asyncio.run(_execute())
    assert attempts == 2
    assert [e.type for e in events] == [
        StreamQueueItemType.error_retry,
        StreamQueueItemType.content,
        StreamQueueItemType.done,
    ]


def test_engine_generate_structured_output_forwards_enable_thinking(tmp_path, monkeypatch):
    from pydantic import BaseModel

    class TagOutput(BaseModel):
        tag: str

    seen_extra_bodies: list[dict] = []

    async def fake_create(**kwargs):
        seen_extra_bodies.append(kwargs["extra_body"])
        return make_completion('{"tag": "ok"}')

    patch_llama_server(monkeypatch, create=fake_create)
    monkeypatch.setattr(
        "narrative_engine.engine.resolve_model_path",
        lambda **kwargs: str(tmp_path / "test-model.gguf"),
    )

    async def _execute():
        async with NarrativeEngine(
            db_path=str(tmp_path / "thinking_toggle.db"),
            repo_id="test/model",
        ) as test_engine:
            await test_engine.initialize()
            default_res = await test_engine.generate_structured_output(
                "Classify.",
                TagOutput,
            )
            thinking_res = await test_engine.generate_structured_output(
                "Classify carefully.",
                TagOutput,
                enable_thinking=True,
            )
            assert default_res == TagOutput(tag="ok")
            assert thinking_res == TagOutput(tag="ok")

    asyncio.run(_execute())
    assert seen_extra_bodies[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen_extra_bodies[1]["chat_template_kwargs"] == {"enable_thinking": True}
