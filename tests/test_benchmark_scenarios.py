"""Tests validating all 10 benchmark scenario packs and the benchmark runner."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import re
from typing import Any

import pytest

from benchmarks.run_benchmark import run_benchmark, seed_scenario_pack, set_engine_language
from benchmarks.scenarios import ALL_SCENARIO_PACKS, validate_scenario_pack
from narrative_engine.engine import NarrativeEngine
from narrative_engine.prompts import resolve_prompt_pack
from tests._fake_llm import (
    extract_schema_title,
    make_completion,
    make_stream,
    patch_llama_server,
)


class FakeLlamaServer:
    """Minimal mock llama-server OpenAI client returning valid schema-constrained JSON responses."""

    def __init__(self) -> None:
        self._call_counter = 0

    def count_tokens(self, text: str) -> int:
        # Simple deterministic token count approximation for tests.
        return max(1, len(text) // 3)

    @staticmethod
    def _extract_first_character(prompt: str) -> tuple[str, int]:
        match = re.search(r"([가-힣A-Za-z0-9_]+)\(id:(\d+)\)", prompt)
        if not match:
            return "테스트", 1
        return match.group(1), int(match.group(2))

    @staticmethod
    def _extract_allowed_pairs(prompt: str) -> list[tuple[str, int]]:
        idx = max(
            prompt.rfind("사용할 수 있는 ID 목록"),
            prompt.rfind("Allowed IDs"),
        )
        tail = prompt[idx:] if idx != -1 else prompt
        return [
            (name, int(cid))
            for name, cid in re.findall(r"([가-힣A-Za-z0-9_]+)\(id:(\d+)\)", tail)
        ]

    async def create(
        self,
        *,
        messages: list[dict[str, str]],
        response_format: dict[str, Any],
        stream: bool = False,
        **kwargs: Any,
    ) -> Any:
        prompt = "\n".join(m.get("content", "") for m in messages)
        schema_title = extract_schema_title({"response_format": response_format})
        allowed_pairs = self._extract_allowed_pairs(prompt)

        if schema_title == "StoryCreationResponse":
            speaker_name, speaker_id = (
                allowed_pairs[0] if allowed_pairs else self._extract_first_character(prompt)
            )
            involved = [cid for _, cid in allowed_pairs[:2]] or [speaker_id]
            payload = {
                "contents": [
                    {"kind": "Narration", "content": "긴장감이 감도는 가운데 인물들이 움직였다."},
                    {
                        "kind": "Dialogue",
                        "speaker_name": speaker_name,
                        "speaker_id": speaker_id,
                        "content": "지금 결단을 내려야 할 때다.",
                    },
                ],
                "event_summary": f"{speaker_name}이(가) 결단을 촉구하며 현장의 대치가 새 국면에 접어들었다.",
                "new_world_situation": "새로운 대치가 이어지며 각 인물이 다음 행동을 준비하고 있다.",
                "involved_character_ids": involved,
            }
        elif schema_title == "CharacterUpdateResponse":
            self._call_counter += 1
            alter_data = []
            if allowed_pairs:
                target_name, target_id = allowed_pairs[0]
                alter_data.append(
                    {
                        "target_character_name": target_name,
                        "target_character_id": target_id,
                        "new_opinion": f"#{self._call_counter} 방금 일로 {target_name}에 대한 경계심이 한층 깊어졌다.",
                    }
                )
            payload = {
                "new_memory": "이번 충돌을 겪으며 앞으로의 선택이 더욱 중요해졌음을 절감했다.",
                "opinion_alter": {"alter_data": alter_data},
                "new_status": "긴장 상태를 유지한 채 다음 국면에 대비하고 있다.",
            }
        elif schema_title in {"StorySummaryResponse", "CharacterMemorySummaryResponse"}:
            payload = {"new_summary": "이전까지의 핵심 사건과 변화가 압축 요약되었다."}
        else:
            raise AssertionError(f"Unexpected schema_title: {schema_title}")

        text = json.dumps(payload, ensure_ascii=False)
        usage = {
            "prompt_tokens": max(1, len(prompt) // 3),
            "completion_tokens": max(1, len(text) // 3),
        }
        if stream:
            midpoint = max(1, len(text) // 2)
            chunks = [text[:midpoint], text[midpoint:]]
            return make_stream(chunks, usage=usage)

        return make_completion(text, usage=usage)


def test_all_10_scenario_packs_pass_validation() -> None:
    assert len(ALL_SCENARIO_PACKS) == 10
    seen_ids: set[str] = set()
    lang_counts: dict[str, int] = {}
    inputs_by_lang: dict[str, list[int]] = {}

    for pack in ALL_SCENARIO_PACKS:
        assert pack.pack_id not in seen_ids
        seen_ids.add(pack.pack_id)
        lang_counts[pack.language] = lang_counts.get(pack.language, 0) + 1
        inputs_by_lang.setdefault(pack.language, []).append(len(pack.test_user_inputs))

        prompt_pack = resolve_prompt_pack(language=pack.language)
        errors = validate_scenario_pack(pack, prompt_pack=prompt_pack)
        assert errors == [], f"Validation errors in {pack.pack_id}: {errors}"
        assert len(pack.characters) >= 5
        assert len(pack.prior_turns) >= 11
        assert 2 <= len(pack.test_user_inputs) <= 4
        expected_opinions = len(pack.characters) * (len(pack.characters) - 1)
        assert len(pack.opinions) == expected_opinions

    assert lang_counts == {"ko": 5, "en": 5}
    assert sorted(inputs_by_lang["ko"]) == [2, 2, 3, 3, 4]
    assert sorted(inputs_by_lang["en"]) == [2, 2, 3, 3, 4]


def test_seed_all_10_packs_and_build_prompts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch_llama_server(monkeypatch)
    monkeypatch.setattr(
        "narrative_engine.engine.resolve_model_path",
        lambda **kwargs: str(tmp_path / "dummy.gguf"),
    )

    async def _run() -> None:
        async with NarrativeEngine(
            db_path=str(tmp_path / "seed_test.db"),
            repo_id="test/model",
            language="ko",
        ) as engine:
            await engine.initialize()
            llm_service = engine.local_model_service.llm_service

            for pack in ALL_SCENARIO_PACKS:
                set_engine_language(engine, pack.language)
                session_id, char_map, seed_secs = seed_scenario_pack(engine, pack)
                assert seed_secs >= 0.0
                assert len(char_map) == len(pack.characters)

                allowed_ids, story_prompt = llm_service.create_story_prompt(
                    session_id,
                    pack.test_user_inputs[0],
                    return_allowed_ids=True,
                )
                assert len(allowed_ids) == len(pack.characters)
                assert pack.title in story_prompt
                assert pack.test_user_inputs[0] in story_prompt
                if pack.language == "ko":
                    assert "===세계관 [" in story_prompt
                else:
                    assert "===World [" in story_prompt

    asyncio.run(_run())


def test_benchmark_runner_records_prompts_timings_responses_and_db_reflection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_server = FakeLlamaServer()
    patch_llama_server(
        monkeypatch,
        create=fake_server.create,
        count_tokens=fake_server.count_tokens,
    )
    monkeypatch.setattr(
        "narrative_engine.engine.resolve_model_path",
        lambda **kwargs: str(tmp_path / "fake.gguf"),
    )

    output_dir = tmp_path / "bench_out"
    # Pack 01 is Korean ("ko"), Pack 02 is English ("en").
    selected = list(ALL_SCENARIO_PACKS[:2])

    summary = asyncio.run(
        run_benchmark(
            packs=selected,
            output_dir=output_dir,
            repo_id="test/model",
            model_filename="fake.gguf",
            max_concurrency=2,
            max_inputs=2,
            dry_run=False,
        )
    )

    assert summary["metadata"]["max_concurrency"] == 2
    assert summary["overall_stats"]["pack_count"] == 2
    assert summary["overall_stats"]["total_requests"] == 4
    assert summary["overall_stats"]["succeeded_requests"] == 4
    assert summary["overall_stats"]["failed_requests"] == 0
    assert set(summary["by_language"].keys()) == {"ko", "en"}
    assert (output_dir / "summary.json").exists()
    assert (output_dir / "report.md").exists()
    assert (output_dir / "benchmark.db").exists()

    for pack in selected:
        pack_json_path = output_dir / "packs" / f"{pack.pack_id}.json"
        assert pack_json_path.exists()
        pack_data = json.loads(pack_json_path.read_text(encoding="utf-8"))
        assert pack_data["language"] == pack.language
        assert pack_data["timings"]["pack_total_with_seed_seconds"] > 0
        assert len(pack_data["requests"]) == 2

        for req in pack_data["requests"]:
            assert req["status"] == "done"
            assert req["timings"]["total_request_seconds"] > 0
            assert req["timings"]["first_content_seconds"] is not None
            assert req["timings"]["story_ttft_seconds"] is not None
            assert req["timings"]["avg_char_update_ttft_seconds"] is not None
            assert req["timings"]["total_ttft_seconds"] is not None
            assert req["timings"]["character_update_wall_seconds"] > 0
            assert "summary_wall_seconds" in req["timings"]
            assert req["timings"]["summary_wall_seconds"] <= req["timings"]["summary_llm_seconds"] + 1e-6
            assert req["timings"]["total_llm_wall_seconds"] > 0
            assert req["timings"]["total_llm_wall_seconds"] <= req["timings"]["total_llm_seconds"] + 1e-6
            # 1 StoryCreationResponse + 2 CharacterUpdateResponse calls
            assert len(req["prompts_and_llm_calls"]) == 3
            for call in req["prompts_and_llm_calls"]:
                assert call["first_token_seconds"] is not None
                assert call["elapsed_seconds"] > 0
            story_call = req["prompts_and_llm_calls"][0]
            assert story_call["schema_title"] == "StoryCreationResponse"
            assert story_call["prompt_text"]
            if pack.language == "ko":
                assert "===세계관 [" in story_call["prompt_text"]
            else:
                assert "===World [" in story_call["prompt_text"]
            assert story_call["parsed_output"] is not None
            assert req["db_reflection"]["persisted"] is True
            assert req["db_reflection"]["created_turn"] is not None
            assert req["db_reflection"]["counts"]["dialogue_count"] == 2
            assert req["db_reflection"]["counts"]["memory_count"] == 2
            assert req["db_reflection"]["counts"]["updated_character_count"] >= 2
            assert req["db_reflection"]["counts"]["changed_opinion_count"] >= 1

    report_text = (output_dir / "report.md").read_text(encoding="utf-8")
    assert "개별 LLM 요청별 첫 토큰 생성 시간(TTFT) 및 총 응답시간" in report_text
    assert "`StoryCreationResponse`" in report_text
    assert "`CharacterUpdateResponse`" in report_text


def test_exactly_one_ko_and_one_en_pack_have_summary_overrides() -> None:
    summary_packs = [
        p
        for p in ALL_SCENARIO_PACKS
        if p.story_summary_trigger_ratio is not None
        or p.memory_summary_trigger_ratio is not None
    ]
    assert len(summary_packs) == 2
    assert sorted(p.language for p in summary_packs) == ["en", "ko"]
    assert all(len(p.test_user_inputs) == 4 for p in summary_packs)
    assert {p.pack_id for p in summary_packs} == {
        "08_zombie_bunker_survival",
        "10_interstellar_diplomacy",
    }


def test_per_pack_summary_triggers_on_ko_and_en_summary_packs_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Approximate Gemma-4 token density (~0.62 tok/char KO, ~0.24 tok/char EN)
    class CalibratedFakeLlamaServer(FakeLlamaServer):
        def count_tokens(self, text: str) -> int:
            non_ascii = sum(1 for ch in text if ord(ch) > 127)
            ascii_cnt = len(text) - non_ascii
            est = int(non_ascii * 1.1 + ascii_cnt * 0.25) + 40
            return max(1, est)

    fake_server = CalibratedFakeLlamaServer()
    patch_llama_server(
        monkeypatch,
        create=fake_server.create,
        count_tokens=fake_server.count_tokens,
    )
    monkeypatch.setattr(
        "narrative_engine.engine.resolve_model_path",
        lambda **kwargs: str(tmp_path / "fake.gguf"),
    )

    packs_by_id = {p.pack_id: p for p in ALL_SCENARIO_PACKS}
    selected = [
        packs_by_id["01_mist_harbor_noir"],
        packs_by_id["08_zombie_bunker_survival"],
        packs_by_id["10_interstellar_diplomacy"],
    ]

    output_dir = tmp_path / "summary_bench_out"
    summary = asyncio.run(
        run_benchmark(
            packs=selected,
            output_dir=output_dir,
            repo_id="test/model",
            model_filename="fake.gguf",
            max_inputs=2,
            dry_run=False,
        )
    )

    by_id = {p["pack_id"]: p for p in summary["packs"]}
    assert by_id["01_mist_harbor_noir"]["stats"]["summary_calls"] == 0
    assert by_id["08_zombie_bunker_survival"]["stats"]["summary_calls"] >= 1
    assert by_id["10_interstellar_diplomacy"]["stats"]["summary_calls"] >= 1
    assert summary["by_language"]["ko"]["total_summary_calls"] >= 1
    assert summary["by_language"]["en"]["total_summary_calls"] >= 1


def test_benchmark_runner_dry_run_all_10_packs(tmp_path: Path) -> None:
    output_dir = tmp_path / "dry_run_out"
    summary = asyncio.run(
        run_benchmark(
            packs=list(ALL_SCENARIO_PACKS),
            output_dir=output_dir,
            in_memory_db=True,
            dry_run=True,
        )
    )
    assert summary["overall_stats"]["pack_count"] == 10
    assert summary["by_language"]["ko"]["pack_count"] == 5
    assert summary["by_language"]["en"]["pack_count"] == 5
    assert summary["overall_stats"]["total_requests"] == sum(
        len(p.test_user_inputs) for p in ALL_SCENARIO_PACKS
    )
    assert (output_dir / "report.md").exists()
    assert len(list((output_dir / "packs").glob("*.json"))) == 10
