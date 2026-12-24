"""Real-world performance benchmark runner for NarrativeEngine.

Seeds 10 rich multi-character, multi-turn scenario packs, feeds 3-4 user inputs
into each pack, and records:
  - Every prompt sent to the LLM (story creation, retries, character updates, summaries)
  - Per-LLM-call and per-request latencies (TTFT, first content, foreground, background summary)
  - Raw and parsed model responses + streamed events
  - Exact before/after SQLite DB reflection results (turns, dialogues, memories, status, opinions, compaction)
  - Per-scenario-pack total timings and overall aggregate benchmark statistics

Usage:
    uv run python -m benchmarks.run_benchmark
    uv run python benchmarks/run_benchmark.py --packs 01_mist_harbor_noir 02_orbital_station_crisis
    uv run python benchmarks/run_benchmark.py --dry-run
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable

# Allow invoking directly via `python benchmarks/run_benchmark.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from openai.types.completion_usage import CompletionUsage

from narrative_engine.config import (
    CHARACTER_UPDATE_MAX_TOKENS_CAP,
    MAX_CONCURRENCY,
    MAX_TOKENS,
    N_CTX,
    SUMMARY_TARGET_CONTEXT_RATIO,
    SUMMARY_TRIGGER_CONTEXT_RATIO,
)
from narrative_engine.domain.models import DialogueType, SessionDialogue
from narrative_engine.domain.schemas.llm_io import StreamQueueItemType
from narrative_engine.engine import NarrativeEngine
from narrative_engine.prompts import PromptBuilder, PromptPack, resolve_prompt_pack

from benchmarks.scenarios import (
    ALL_SCENARIO_PACKS,
    SCENARIO_PACKS_BY_ID,
    ScenarioPack,
    validate_scenario_pack,
)

DEFAULT_MODEL_REPO_ID = "unsloth/gemma-4-E4B-it-GGUF"
DEFAULT_MODEL_FILENAME = "gemma-4-E4B-it-Q8_0.gguf"
DEFAULT_MODEL_REVISION = "main"
DEFAULT_RESULTS_ROOT = PROJECT_ROOT / "benchmarks" / "results"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _extract_schema_title(kwargs: dict[str, Any]) -> str:
    response_format = kwargs.get("response_format") or {}
    if not isinstance(response_format, dict):
        return "Unknown"
    json_schema = response_format.get("json_schema")
    if isinstance(json_schema, dict):
        schema = json_schema.get("schema")
        if isinstance(schema, dict) and schema.get("title"):
            return str(schema["title"])
        if json_schema.get("name"):
            return str(json_schema["name"])
    schema = response_format.get("schema")
    if isinstance(schema, dict) and schema.get("title"):
        return str(schema["title"])
    return "Unknown"


def _safe_parse_json(raw_text: str) -> tuple[Any | None, bool]:
    if not raw_text:
        return None, False
    try:
        return json.loads(raw_text), True
    except json.JSONDecodeError:
        return None, False


def _usage_to_dict(usage: Any) -> dict[str, Any] | None:
    if usage is None:
        return None
    if isinstance(usage, dict):
        return usage
    if hasattr(usage, "model_dump"):
        return usage.model_dump(mode="json")
    prompt_tokens = getattr(usage, "prompt_tokens", None)
    completion_tokens = getattr(usage, "completion_tokens", None)
    total_tokens = getattr(usage, "total_tokens", None)
    if prompt_tokens is None and completion_tokens is None and total_tokens is None:
        return None
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def _extract_completion_fields(response: Any) -> tuple[str, dict[str, Any] | None] | None:
    """Return ``(content, usage_dict)`` if ``response`` is a non-stream completion."""
    if isinstance(response, dict):
        choices = response.get("choices") or []
        message = choices[0].get("message", {}) if choices else {}
        return str(message.get("content") or ""), _usage_to_dict(response.get("usage"))
    choices = getattr(response, "choices", None)
    if choices is not None:
        raw_text = ""
        if choices:
            message = getattr(choices[0], "message", None)
            content = getattr(message, "content", None) if message is not None else None
            raw_text = str(content or "")
        return raw_text, _usage_to_dict(getattr(response, "usage", None))
    return None


def _extract_chunk_fields(
    chunk: Any,
) -> tuple[str | None, str | None, str | None, int | None, dict[str, Any] | None, str | None]:
    """Return ``(delta_content, id, model, created, usage_dict, finish_reason)`` for a stream chunk."""
    if isinstance(chunk, dict):
        choices = chunk.get("choices") or []
        delta_content = choices[0].get("delta", {}).get("content") if choices else None
        finish_reason = choices[0].get("finish_reason") if choices else None
        return (
            delta_content,
            str(chunk["id"]) if chunk.get("id") else None,
            str(chunk["model"]) if chunk.get("model") else None,
            chunk["created"] if isinstance(chunk.get("created"), int) else None,
            _usage_to_dict(chunk.get("usage")),
            str(finish_reason) if finish_reason else None,
        )

    choices = getattr(chunk, "choices", None) or []
    delta_content = None
    finish_reason = None
    if choices:
        delta = getattr(choices[0], "delta", None)
        delta_content = getattr(delta, "content", None) if delta is not None else None
        finish_reason = getattr(choices[0], "finish_reason", None)
    chunk_id = getattr(chunk, "id", None)
    chunk_model = getattr(chunk, "model", None)
    chunk_created = getattr(chunk, "created", None)
    return (
        delta_content,
        str(chunk_id) if chunk_id else None,
        str(chunk_model) if chunk_model else None,
        chunk_created if isinstance(chunk_created, int) else None,
        _usage_to_dict(getattr(chunk, "usage", None)),
        str(finish_reason) if finish_reason else None,
    )


def _make_token_counter(
    engine: NarrativeEngine,
    *,
    dry_run: bool = False,
) -> Callable[[str], int] | None:
    if dry_run:
        return None
    return engine.local_model_service.make_token_counter()


def _compute_union_wall_seconds(calls: list[dict[str, Any]]) -> float:
    """Compute non-overlapping wall-clock duration covered by possibly concurrent LLM calls."""
    intervals: list[tuple[float, float]] = []
    for call in calls:
        start = call.get("started_offset_seconds")
        end = call.get("finished_offset_seconds")
        if isinstance(start, (int, float)) and isinstance(end, (int, float)) and end >= start:
            intervals.append((float(start), float(end)))
        else:
            return sum(float(c.get("elapsed_seconds", 0.0)) for c in calls)

    if not intervals:
        return 0.0

    intervals.sort()
    merged_start, merged_end = intervals[0]
    total = 0.0
    for start, end in intervals[1:]:
        if start <= merged_end:
            if end > merged_end:
                merged_end = end
        else:
            total += merged_end - merged_start
            merged_start, merged_end = start, end
    total += merged_end - merged_start
    return total


class LLMCallRecorder:
    """Wrap ``client.chat.completions.create`` to capture prompts, timings, and responses."""

    def __init__(
        self,
        engine: NarrativeEngine,
        token_counter: Callable[[str], int] | None = None,
    ) -> None:
        self._engine = engine
        self._completions = engine.local_model_service.client.chat.completions
        self._token_counter = token_counter
        self._original_create = None
        self._lock = threading.Lock()
        self._active_calls: list[dict[str, Any]] = []
        self._current_phase: str = "foreground"
        self._global_call_index: int = 0
        self._request_call_index: int = 0
        self._request_started_perf: float = 0.0

    def attach(self) -> None:
        if self._completions is None or self._original_create is not None:
            return
        self._original_create = self._completions.create
        self._completions.create = self._wrapped_create  # type: ignore[method-assign]

    def detach(self) -> None:
        if self._completions is not None and self._original_create is not None:
            self._completions.create = self._original_create  # type: ignore[method-assign]
            self._original_create = None

    def begin_request(self, phase: str = "foreground") -> None:
        with self._lock:
            self._active_calls = []
            self._current_phase = phase
            self._request_call_index = 0
            self._request_started_perf = time.perf_counter()

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self._current_phase = phase

    def end_request(self) -> list[dict[str, Any]]:
        with self._lock:
            calls = sorted(
                self._active_calls,
                key=lambda item: int(item.get("request_call_index", 0)),
            )
            self._active_calls = []
            return calls

    def _count_tokens(self, text: str) -> int | None:
        if not text:
            return 0
        if self._token_counter is None:
            return None
        try:
            return self._token_counter(text)
        except Exception:
            return None

    async def _count_tokens_async(self, text: str) -> int | None:
        if not text:
            return 0
        if self._token_counter is None:
            return None
        return await asyncio.to_thread(self._count_tokens, text)

    async def _wrapped_create(self, *args: Any, **kwargs: Any) -> Any:
        assert self._original_create is not None
        messages = kwargs.get("messages")
        if messages is None and args:
            messages = args[0]
        messages_list = [
            {"role": str(m.get("role", "unknown")), "content": str(m.get("content", ""))}
            for m in (messages or [])
            if isinstance(m, dict)
        ]
        prompt_text = "\n\n".join(m["content"] for m in messages_list)
        schema_title = _extract_schema_title(kwargs)
        is_stream = bool(kwargs.get("stream", False))
        extra_body = kwargs.get("extra_body")
        repeat_penalty = (
            extra_body.get("repeat_penalty")
            if isinstance(extra_body, dict) and "repeat_penalty" in extra_body
            else kwargs.get("repeat_penalty")
        )

        with self._lock:
            self._global_call_index += 1
            self._request_call_index += 1
            global_idx = self._global_call_index
            request_idx = self._request_call_index
            phase = self._current_phase
            request_started_perf = self._request_started_perf

        prompt_tokens = await self._count_tokens_async(prompt_text)
        started_at_iso = _utc_now_iso()
        started_at = time.perf_counter()
        started_offset = max(0.0, started_at - request_started_perf)

        base_record: dict[str, Any] = {
            "global_call_index": global_idx,
            "request_call_index": request_idx,
            "phase": phase,
            "schema_title": schema_title,
            "stream": is_stream,
            "started_at": started_at_iso,
            "started_offset_seconds": round(started_offset, 6),
            "max_tokens": kwargs.get("max_tokens"),
            "temperature": kwargs.get("temperature"),
            "repeat_penalty": repeat_penalty,
            "messages": messages_list,
            "prompt_text": prompt_text,
            "prompt_chars": len(prompt_text),
            "prompt_tokens": prompt_tokens,
        }

        # For non-streaming calls (e.g. CharacterUpdateResponse, Summary), enable
        # streaming internally so we can measure exact TTFT (first_token_seconds)
        # while transparently returning a standard non-streaming ChatCompletion.
        call_kwargs = dict(kwargs)
        measure_non_stream_ttft = not is_stream
        if measure_non_stream_ttft:
            call_kwargs["stream"] = True

        try:
            response = await self._original_create(*args, **call_kwargs)
        except Exception as exc:
            finished_at = time.perf_counter()
            elapsed = finished_at - started_at
            base_record.update(
                {
                    "finished_offset_seconds": round(max(started_offset, finished_at - request_started_perf), 6),
                    "elapsed_seconds": round(elapsed, 6),
                    "first_token_seconds": None,
                    "raw_output": "",
                    "parsed_output": None,
                    "is_valid_json": False,
                    "output_chars": 0,
                    "output_tokens": 0,
                    "output_tokens_per_sec": None,
                    "usage": None,
                    "interrupted": True,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            with self._lock:
                self._active_calls.append(base_record)
            raise

        non_stream_fields = _extract_completion_fields(response)
        if non_stream_fields is not None:
            raw_text, usage = non_stream_fields
            finished_at = time.perf_counter()
            elapsed = finished_at - started_at
            parsed, is_valid_json = _safe_parse_json(raw_text)
            output_tokens = (
                int(usage["completion_tokens"])
                if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int)
                else await self._count_tokens_async(raw_text)
            )
            if (
                base_record["prompt_tokens"] is None
                and isinstance(usage, dict)
                and isinstance(usage.get("prompt_tokens"), int)
            ):
                base_record["prompt_tokens"] = int(usage["prompt_tokens"])

            tps = (
                round(output_tokens / elapsed, 3)
                if output_tokens is not None and elapsed > 0
                else None
            )
            base_record.update(
                {
                    "finished_offset_seconds": round(max(started_offset, finished_at - request_started_perf), 6),
                    "elapsed_seconds": round(elapsed, 6),
                    "first_token_seconds": None,
                    "raw_output": raw_text,
                    "parsed_output": parsed,
                    "is_valid_json": is_valid_json,
                    "output_chars": len(raw_text),
                    "output_tokens": output_tokens,
                    "output_tokens_per_sec": tps,
                    "usage": usage,
                    "interrupted": False,
                    "error": None,
                }
            )
            with self._lock:
                self._active_calls.append(base_record)
            return response

        if measure_non_stream_ttft:
            # Consume internal stream to measure exact TTFT, then return a ChatCompletion.
            chunks: list[str] = []
            first_token_seconds: float | None = None
            last_usage: dict[str, Any] | None = None
            last_finish_reason: str | None = None
            last_id: str | None = None
            last_model: str | None = None
            last_created: int | None = None
            stream_error: str | None = None
            try:
                async for chunk in response:
                    (
                        delta_content,
                        chunk_id,
                        chunk_model,
                        chunk_created,
                        chunk_usage,
                        chunk_finish_reason,
                    ) = _extract_chunk_fields(chunk)
                    if chunk_id:
                        last_id = chunk_id
                    if chunk_model:
                        last_model = chunk_model
                    if chunk_created is not None:
                        last_created = chunk_created
                    if chunk_usage is not None:
                        last_usage = chunk_usage
                    if chunk_finish_reason:
                        last_finish_reason = chunk_finish_reason
                    if delta_content:
                        if first_token_seconds is None:
                            first_token_seconds = time.perf_counter() - started_at
                        chunks.append(str(delta_content))
            except Exception as exc:
                stream_error = f"{type(exc).__name__}: {exc}"
                finished_at = time.perf_counter()
                elapsed = finished_at - started_at
                raw_text = "".join(chunks)
                parsed, is_valid_json = _safe_parse_json(raw_text)
                output_tokens = await self._count_tokens_async(raw_text)
                base_record.update(
                    {
                        "finished_offset_seconds": round(max(started_offset, finished_at - request_started_perf), 6),
                        "elapsed_seconds": round(elapsed, 6),
                        "first_token_seconds": (
                            round(first_token_seconds, 6)
                            if first_token_seconds is not None
                            else None
                        ),
                        "raw_output": raw_text,
                        "parsed_output": parsed,
                        "is_valid_json": is_valid_json,
                        "output_chars": len(raw_text),
                        "output_tokens": output_tokens,
                        "output_tokens_per_sec": (
                            round(output_tokens / elapsed, 3)
                            if output_tokens is not None and elapsed > 0
                            else None
                        ),
                        "usage": last_usage,
                        "interrupted": True,
                        "error": stream_error,
                    }
                )
                with self._lock:
                    self._active_calls.append(base_record)
                raise

            finished_at = time.perf_counter()
            elapsed = finished_at - started_at
            raw_text = "".join(chunks)
            parsed, is_valid_json = _safe_parse_json(raw_text)
            output_tokens = (
                int(last_usage["completion_tokens"])
                if isinstance(last_usage, dict)
                and isinstance(last_usage.get("completion_tokens"), int)
                else await self._count_tokens_async(raw_text)
            )
            if (
                base_record["prompt_tokens"] is None
                and isinstance(last_usage, dict)
                and isinstance(last_usage.get("prompt_tokens"), int)
            ):
                base_record["prompt_tokens"] = int(last_usage["prompt_tokens"])

            tps = (
                round(output_tokens / elapsed, 3)
                if output_tokens is not None and elapsed > 0
                else None
            )
            base_record.update(
                {
                    "finished_offset_seconds": round(max(started_offset, finished_at - request_started_perf), 6),
                    "elapsed_seconds": round(elapsed, 6),
                    "first_token_seconds": (
                        round(first_token_seconds, 6)
                        if first_token_seconds is not None
                        else None
                    ),
                    "raw_output": raw_text,
                    "parsed_output": parsed,
                    "is_valid_json": is_valid_json,
                    "output_chars": len(raw_text),
                    "output_tokens": output_tokens,
                    "output_tokens_per_sec": tps,
                    "usage": last_usage,
                    "interrupted": False,
                    "error": None,
                }
            )
            with self._lock:
                self._active_calls.append(base_record)

            usage_obj = None
            if (
                isinstance(last_usage, dict)
                and isinstance(last_usage.get("prompt_tokens"), int)
                and isinstance(last_usage.get("completion_tokens"), int)
            ):
                p_tok = last_usage["prompt_tokens"]
                c_tok = last_usage["completion_tokens"]
                usage_obj = CompletionUsage(
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    total_tokens=last_usage.get("total_tokens", p_tok + c_tok),
                )

            finish_reason = (
                last_finish_reason
                if last_finish_reason in {"stop", "length", "tool_calls", "content_filter", "function_call"}
                else "stop"
            )
            return ChatCompletion(
                id=last_id or f"chatcmpl-bench-{global_idx}",
                object="chat.completion",
                created=last_created if last_created is not None else int(time.time()),
                model=last_model or str(kwargs.get("model", "local-model")),
                choices=[
                    Choice(
                        index=0,
                        message=ChatCompletionMessage(role="assistant", content=raw_text),
                        finish_reason=finish_reason,  # type: ignore[arg-type]
                    )
                ],
                usage=usage_obj,
            )

        # Streaming async generator response
        async def stream_wrapper():
            chunks: list[str] = []
            first_token_seconds: float | None = None
            last_usage: dict[str, Any] | None = None
            completed_naturally = False
            stream_error: str | None = None
            try:
                async for chunk in response:
                    delta_content, _, _, _, chunk_usage, _ = _extract_chunk_fields(chunk)
                    if chunk_usage is not None:
                        last_usage = chunk_usage
                    if delta_content:
                        if first_token_seconds is None:
                            first_token_seconds = time.perf_counter() - started_at
                        chunks.append(str(delta_content))
                    yield chunk
                completed_naturally = True
            except GeneratorExit:
                # Caller stopped iterating early (e.g. StreamJsonParser raised on invalid item).
                raise
            except Exception as exc:
                stream_error = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                finished_at = time.perf_counter()
                elapsed = finished_at - started_at
                raw_text = "".join(chunks)
                parsed, is_valid_json = _safe_parse_json(raw_text)
                output_tokens = (
                    int(last_usage["completion_tokens"])
                    if isinstance(last_usage, dict)
                    and isinstance(last_usage.get("completion_tokens"), int)
                    else await self._count_tokens_async(raw_text)
                )
                if (
                    base_record["prompt_tokens"] is None
                    and isinstance(last_usage, dict)
                    and isinstance(last_usage.get("prompt_tokens"), int)
                ):
                    base_record["prompt_tokens"] = int(last_usage["prompt_tokens"])

                tps = (
                    round(output_tokens / elapsed, 3)
                    if output_tokens is not None and elapsed > 0
                    else None
                )
                base_record.update(
                    {
                        "finished_offset_seconds": round(max(started_offset, finished_at - request_started_perf), 6),
                        "elapsed_seconds": round(elapsed, 6),
                        "first_token_seconds": (
                            round(first_token_seconds, 6)
                            if first_token_seconds is not None
                            else None
                        ),
                        "raw_output": raw_text,
                        "parsed_output": parsed,
                        "is_valid_json": is_valid_json,
                        "output_chars": len(raw_text),
                        "output_tokens": output_tokens,
                        "output_tokens_per_sec": tps,
                        "usage": last_usage,
                        "interrupted": not completed_naturally,
                        "error": stream_error,
                    }
                )
                with self._lock:
                    self._active_calls.append(base_record)

        return stream_wrapper()


def set_engine_language(engine: NarrativeEngine, language: str) -> PromptPack:
    """Switch the active PromptPack on an idle NarrativeEngine without reloading the GGUF model."""
    resolved = resolve_prompt_pack(language=language)
    engine.prompt_pack = resolved
    engine.language = resolved.language
    engine.local_model_service.prompt_pack = resolved
    engine.local_model_service.llm_service.prompt_pack = resolved
    engine.local_model_service.llm_service.prompt_builder = PromptBuilder(resolved)
    return resolved


class SummaryRatioController:
    """Dynamically apply per-pack or global summary trigger/target ratios on ``LLMService``."""

    def __init__(self, engine: NarrativeEngine) -> None:
        self._llm_service = engine.local_model_service.llm_service
        self._orig_story = self._llm_service.find_target_story_cutoff_index
        self._orig_memory = self._llm_service.find_target_character_memory_cutoff_index
        self._story_trigger = SUMMARY_TRIGGER_CONTEXT_RATIO
        self._story_target = SUMMARY_TARGET_CONTEXT_RATIO
        self._memory_trigger = SUMMARY_TRIGGER_CONTEXT_RATIO
        self._memory_target = SUMMARY_TARGET_CONTEXT_RATIO
        self._attached = False

    def attach(self) -> None:
        if self._attached:
            return
        orig_story = self._orig_story
        orig_memory = self._orig_memory

        def wrapped_story(
            session_narrative_id: int,
            n_ctx: int,
            token_counter: Callable[[str], int],
            target_ratio: float | None = None,
            trigger_ratio: float | None = None,
            **kwargs: Any,
        ) -> int:
            return orig_story(
                session_narrative_id,
                n_ctx,
                token_counter,
                target_ratio=self._story_target if target_ratio is None else target_ratio,
                trigger_ratio=self._story_trigger if trigger_ratio is None else trigger_ratio,
                **kwargs,
            )

        def wrapped_memory(
            session_character_id: int,
            n_ctx: int,
            token_counter: Callable[[str], int],
            target_ratio: float | None = None,
            trigger_ratio: float | None = None,
            **kwargs: Any,
        ) -> int:
            return orig_memory(
                session_character_id,
                n_ctx,
                token_counter,
                target_ratio=self._memory_target if target_ratio is None else target_ratio,
                trigger_ratio=self._memory_trigger if trigger_ratio is None else trigger_ratio,
                **kwargs,
            )

        self._llm_service.find_target_story_cutoff_index = wrapped_story  # type: ignore[method-assign]
        self._llm_service.find_target_character_memory_cutoff_index = wrapped_memory  # type: ignore[method-assign]
        self._attached = True

    def configure(
        self,
        *,
        story_trigger: float,
        story_target: float,
        memory_trigger: float,
        memory_target: float,
    ) -> dict[str, float]:
        self._story_trigger = story_trigger
        self._story_target = story_target
        self._memory_trigger = memory_trigger
        self._memory_target = memory_target
        return {
            "story_trigger_ratio": story_trigger,
            "story_target_ratio": story_target,
            "memory_trigger_ratio": memory_trigger,
            "memory_target_ratio": memory_target,
        }

    def detach(self) -> None:
        if not self._attached:
            return
        self._llm_service.find_target_story_cutoff_index = self._orig_story  # type: ignore[method-assign]
        self._llm_service.find_target_character_memory_cutoff_index = self._orig_memory  # type: ignore[method-assign]
        self._attached = False


def resolve_pack_summary_ratios(
    pack: ScenarioPack,
    *,
    global_trigger_override: float | None = None,
    global_target_override: float | None = None,
) -> dict[str, float]:
    """Resolve effective story & memory summary trigger/target ratios for a pack."""
    story_trigger = (
        global_trigger_override
        if global_trigger_override is not None
        else (
            pack.story_summary_trigger_ratio
            if pack.story_summary_trigger_ratio is not None
            else SUMMARY_TRIGGER_CONTEXT_RATIO
        )
    )
    story_target = (
        global_target_override
        if global_target_override is not None
        else (
            pack.story_summary_target_ratio
            if pack.story_summary_target_ratio is not None
            else SUMMARY_TARGET_CONTEXT_RATIO
        )
    )
    memory_trigger = (
        global_trigger_override
        if global_trigger_override is not None
        else (
            pack.memory_summary_trigger_ratio
            if pack.memory_summary_trigger_ratio is not None
            else SUMMARY_TRIGGER_CONTEXT_RATIO
        )
    )
    memory_target = (
        global_target_override
        if global_target_override is not None
        else (
            pack.memory_summary_target_ratio
            if pack.memory_summary_target_ratio is not None
            else SUMMARY_TARGET_CONTEXT_RATIO
        )
    )
    return {
        "story_trigger_ratio": story_trigger,
        "story_target_ratio": story_target,
        "memory_trigger_ratio": memory_trigger,
        "memory_target_ratio": memory_target,
    }


def seed_scenario_pack(
    engine: NarrativeEngine,
    pack: ScenarioPack,
) -> tuple[int, dict[str, int], float]:
    """Validate and populate one ScenarioPack into SQLite via NarrativeEngine APIs."""
    validation_errors = validate_scenario_pack(pack, prompt_pack=engine.prompt_pack)
    if validation_errors:
        joined = "\n  - ".join(validation_errors)
        raise ValueError(f"ScenarioPack {pack.pack_id!r} failed validation:\n  - {joined}")

    started_at = time.perf_counter()

    template = engine.create_template_narrative_with_background(
        name=pack.title,
        initial_background=pack.world_description,
        initial_situation=pack.initial_situation,
        template_description=pack.template_description,
    )
    for char in pack.characters:
        engine.create_template_character_with_background(
            template_narrative_id=template.id,
            name=char.name,
            initial_background=char.background_description,
            initial_status=char.initial_status,
        )

    session_narrative = engine.create_session_narrative(
        template.id,
        title=pack.title,
        user_note=pack.user_note,
    )

    session_characters = engine.list_session_characters(
        session_narrative_id=session_narrative.id
    )
    char_id_by_name = {char.name: char.id for char in session_characters}

    # Create all directed pairwise opinions.
    for (src_name, dst_name), opinion_text in pack.opinions.items():
        engine.create_session_character_opinion(
            session_narrative_id=session_narrative.id,
            from_character_id=char_id_by_name[src_name],
            to_character_id=char_id_by_name[dst_name],
            opinion=opinion_text,
        )

    # Seed pre-populated turns, dialogues, and character memories.
    for turn_spec in pack.prior_turns:
        dialogues = [
            SessionDialogue(
                content=dlg.content,
                position=pos,
                kind=(
                    DialogueType.Dialogue
                    if dlg.kind == "Dialogue"
                    else DialogueType.Narration
                ),
                speaker_id=(
                    char_id_by_name[dlg.speaker_name]
                    if dlg.kind == "Dialogue" and dlg.speaker_name is not None
                    else None
                ),
            )
            for pos, dlg in enumerate(turn_spec.dialogues)
        ]
        created_turn = engine.create_session_turn(
            session_narrative_id=session_narrative.id,
            user_input=turn_spec.user_input,
            session_dialogues=dialogues,
            event_summary=turn_spec.event_summary,
        )
        for char_name, memory_text in turn_spec.memories.items():
            engine.create_session_character_memory(
                session_character_id=char_id_by_name[char_name],
                session_turn_id=created_turn.id,
                memory=memory_text,
            )

    # Reflect post-prior-turn world situation and character statuses.
    if pack.current_situation is not None:
        engine.update_session_narrative(
            session_narrative.id,
            situation=pack.current_situation,
        )
    for char in pack.characters:
        char_id = char_id_by_name[char.name]
        if char.current_status is not None:
            engine.update_session_character(char_id, status=char.current_status)
        if char.memory_cutoff_index > 0:
            engine.update_session_character_memory_compaction(
                char_id,
                memory_cutoff_index=char.memory_cutoff_index,
                pre_cutoff_memory_summary=char.pre_cutoff_memory_summary,
            )

    if pack.story_cutoff_index > 0:
        engine.update_session_narrative_story_compaction(
            session_narrative.id,
            story_cutoff_index=pack.story_cutoff_index,
            pre_cutoff_story_summary=pack.pre_cutoff_story_summary,
        )

    elapsed = time.perf_counter() - started_at
    return session_narrative.id, char_id_by_name, round(elapsed, 6)


def capture_db_snapshot(
    engine: NarrativeEngine,
    session_narrative_id: int,
) -> dict[str, Any]:
    """Read complete mutable session state from SQLite for before/after diffing."""
    narrative = engine.get_session_narrative(session_narrative_id)
    characters: dict[int, dict[str, Any]] = {}
    name_by_id: dict[int, str] = {}
    for char_summary in engine.list_session_characters(
        session_narrative_id=session_narrative_id
    ):
        char = engine.get_session_character(char_summary.id)
        memories = engine.list_session_character_memories_for_character(char.id)
        name_by_id[char.id] = char.name
        characters[char.id] = {
            "id": char.id,
            "name": char.name,
            "status": char.status,
            "memory_cutoff_index": char.memory_cutoff_index,
            "pre_cutoff_memory_summary": char.pre_cutoff_memory_summary,
            "memory_count": len(memories),
        }

    opinions: dict[tuple[int, int], dict[str, Any]] = {}
    for op in engine.list_session_character_opinions(
        session_narrative_id=session_narrative_id
    ):
        opinions[(op.from_character_id, op.to_character_id)] = {
            "id": op.id,
            "from_character_id": op.from_character_id,
            "from_character_name": name_by_id.get(op.from_character_id, "Unknown"),
            "to_character_id": op.to_character_id,
            "to_character_name": name_by_id.get(op.to_character_id, "Unknown"),
            "opinion": op.opinion,
        }

    turns = engine.list_session_turns(session_narrative_id=session_narrative_id)
    return {
        "narrative": {
            "id": narrative.id,
            "title": narrative.title,
            "situation": narrative.situation,
            "story_cutoff_index": narrative.story_cutoff_index,
            "pre_cutoff_story_summary": narrative.pre_cutoff_story_summary,
        },
        "turn_ids": [turn.id for turn in turns],
        "turn_count": len(turns),
        "characters": characters,
        "opinions": opinions,
    }


def build_db_reflection_result(
    engine: NarrativeEngine,
    session_narrative_id: int,
    before: dict[str, Any],
    after: dict[str, Any],
    committed_turn_id: int | None,
) -> dict[str, Any]:
    """Compare pre/post snapshots and fetch all newly persisted rows."""
    before_narr = before["narrative"]
    after_narr = after["narrative"]
    name_by_id = {cid: c["name"] for cid, c in after["characters"].items()}

    new_turn_ids = [
        tid for tid in after["turn_ids"] if tid not in set(before["turn_ids"])
    ]
    persisted = committed_turn_id is not None and committed_turn_id in set(after["turn_ids"])

    created_turn: dict[str, Any] | None = None
    created_dialogues: list[dict[str, Any]] = []
    created_memories: list[dict[str, Any]] = []
    memory_char_ids: set[int] = set()

    if persisted and committed_turn_id is not None:
        turn = engine.get_session_turn(committed_turn_id)
        created_turn = {
            "id": turn.id,
            "turn_index": turn.turn_index,
            "session_narrative_id": turn.session_narrative_id,
            "user_input": turn.user_input,
            "event_summary": turn.event_summary,
        }
        for dlg in turn.session_dialogues:
            created_dialogues.append(
                {
                    "id": dlg.id,
                    "position": dlg.position,
                    "kind": dlg.kind.value,
                    "speaker_id": dlg.speaker_id,
                    "speaker_name": (
                        name_by_id.get(dlg.speaker_id) if dlg.speaker_id is not None else None
                    ),
                    "content": dlg.content,
                }
            )
        for mem in engine.list_session_character_memories_for_turn(turn.id):
            memory_char_ids.add(mem.session_character_id)
            created_memories.append(
                {
                    "id": mem.id,
                    "session_character_id": mem.session_character_id,
                    "character_name": name_by_id.get(mem.session_character_id, "Unknown"),
                    "session_turn_id": mem.session_turn_id,
                    "memory": mem.memory,
                }
            )

    character_changes: list[dict[str, Any]] = []
    memory_compacted_ids: list[int] = []
    for cid, after_char in sorted(after["characters"].items()):
        before_char = before["characters"].get(cid, {})
        status_changed = before_char.get("status") != after_char["status"]
        memory_compacted = (
            before_char.get("memory_cutoff_index") != after_char["memory_cutoff_index"]
            or before_char.get("pre_cutoff_memory_summary")
            != after_char["pre_cutoff_memory_summary"]
        )
        if memory_compacted:
            memory_compacted_ids.append(cid)
        if cid in memory_char_ids or status_changed or memory_compacted:
            character_changes.append(
                {
                    "character_id": cid,
                    "name": after_char["name"],
                    "involved_in_turn": cid in memory_char_ids,
                    "status_changed": status_changed,
                    "before_status": before_char.get("status"),
                    "after_status": after_char["status"],
                    "memory_compacted": memory_compacted,
                    "before_memory_cutoff_index": before_char.get("memory_cutoff_index"),
                    "after_memory_cutoff_index": after_char["memory_cutoff_index"],
                    "before_pre_cutoff_memory_summary": before_char.get(
                        "pre_cutoff_memory_summary"
                    ),
                    "after_pre_cutoff_memory_summary": after_char[
                        "pre_cutoff_memory_summary"
                    ],
                    "before_memory_count": before_char.get("memory_count", 0),
                    "after_memory_count": after_char["memory_count"],
                }
            )

    opinion_changes: list[dict[str, Any]] = []
    for pair_key, after_op in sorted(after["opinions"].items()):
        before_op = before["opinions"].get(pair_key)
        if before_op is None:
            opinion_changes.append(
                {
                    "change_type": "created",
                    "id": after_op["id"],
                    "from_character_id": after_op["from_character_id"],
                    "from_character_name": after_op["from_character_name"],
                    "to_character_id": after_op["to_character_id"],
                    "to_character_name": after_op["to_character_name"],
                    "before_opinion": None,
                    "after_opinion": after_op["opinion"],
                }
            )
        elif before_op["opinion"] != after_op["opinion"]:
            opinion_changes.append(
                {
                    "change_type": "updated",
                    "id": after_op["id"],
                    "from_character_id": after_op["from_character_id"],
                    "from_character_name": after_op["from_character_name"],
                    "to_character_id": after_op["to_character_id"],
                    "to_character_name": after_op["to_character_name"],
                    "before_opinion": before_op["opinion"],
                    "after_opinion": after_op["opinion"],
                }
            )

    story_compacted = (
        before_narr["story_cutoff_index"] != after_narr["story_cutoff_index"]
        or before_narr["pre_cutoff_story_summary"] != after_narr["pre_cutoff_story_summary"]
    )
    situation_changed = before_narr["situation"] != after_narr["situation"]

    return {
        "persisted": persisted,
        "new_turn_ids": new_turn_ids,
        "total_turn_count_before": before["turn_count"],
        "total_turn_count_after": after["turn_count"],
        "narrative_changes": {
            "session_narrative_id": session_narrative_id,
            "situation_changed": situation_changed,
            "before_situation": before_narr["situation"],
            "after_situation": after_narr["situation"],
            "story_compacted": story_compacted,
            "before_story_cutoff_index": before_narr["story_cutoff_index"],
            "after_story_cutoff_index": after_narr["story_cutoff_index"],
            "before_pre_cutoff_story_summary": before_narr["pre_cutoff_story_summary"],
            "after_pre_cutoff_story_summary": after_narr["pre_cutoff_story_summary"],
        },
        "created_turn": created_turn,
        "created_dialogues": created_dialogues,
        "created_memories": created_memories,
        "character_changes": character_changes,
        "opinion_changes": opinion_changes,
        "counts": {
            "dialogue_count": len(created_dialogues),
            "memory_count": len(created_memories),
            "updated_character_count": len(character_changes),
            "changed_opinion_count": len(opinion_changes),
            "story_compacted": story_compacted,
            "memory_compacted_character_ids": memory_compacted_ids,
        },
    }


def collect_prompt_diagnostics(
    engine: NarrativeEngine,
    session_narrative_id: int,
    token_counter: Callable[[str], int] | None,
) -> dict[str, Any]:
    """Measure story and character-update prompt sizes before running requests."""
    llm_service = engine.local_model_service.llm_service
    builder = llm_service.prompt_builder
    n_ctx = engine.local_model_service.n_ctx
    story_max_output = engine.local_model_service.max_tokens
    char_max_output = min(story_max_output, CHARACTER_UPDATE_MAX_TOKENS_CAP)
    counter = token_counter if token_counter is not None else len
    unit = "tokens" if token_counter is not None else "chars"

    story_input = llm_service.load_story_prompt_input(session_narrative_id)
    story_size = builder.count_story_prompt_tokens(story_input, counter)
    story_projected = builder.estimate_story_projected_tokens(
        story_input,
        counter,
        n_ctx=n_ctx,
        max_output_tokens=story_max_output,
    )

    char_stats = []
    for char in story_input.characters:
        update_input = llm_service.load_character_update_prompt_input(char.id)
        char_size = builder.count_character_update_prompt_tokens(update_input, counter)
        char_projected = builder.estimate_character_update_projected_tokens(
            update_input,
            counter,
            n_ctx=n_ctx,
            max_output_tokens=char_max_output,
        )
        char_stats.append(
            {
                "character_id": char.id,
                "name": char.name,
                f"prompt_{unit}": char_size,
                f"projected_{unit}": char_projected,
                "memory_count": len(update_input.character.memories),
                "memory_cutoff_index": char.memory_cutoff_index,
            }
        )

    return {
        "unit": unit,
        "n_ctx": n_ctx,
        "story_prompt": {
            f"prompt_{unit}": story_size,
            f"projected_{unit}": story_projected,
            "projected_ratio": round(story_projected / n_ctx, 4) if unit == "tokens" else None,
            "turn_count": len(story_input.narrative.turns),
            "story_cutoff_index": story_input.narrative.story_cutoff_index,
        },
        "character_update_prompts": char_stats,
    }


async def run_single_request(
    engine: NarrativeEngine,
    recorder: LLMCallRecorder,
    session_narrative_id: int,
    request_index: int,
    user_input: str,
) -> dict[str, Any]:
    """Execute one story turn request and capture prompts, timings, responses, and DB diffs."""
    before_snapshot = capture_db_snapshot(engine, session_narrative_id)
    recorder.begin_request(phase="foreground")

    request_started_iso = _utc_now_iso()
    started_at = time.perf_counter()
    previous_event_at = started_at
    first_content_seconds: float | None = None
    stream_events: list[dict[str, Any]] = []
    streamed_contents: list[dict[str, Any]] = []
    retry_events = 0
    terminal_status = "unknown"
    committed_turn_id: int | None = None
    done_payload: dict[str, Any] | None = None

    async for event in engine.stream_story_creation(session_narrative_id, user_input):
        now = time.perf_counter()
        elapsed = now - started_at
        since_prev = now - previous_event_at
        previous_event_at = now

        event_payload = (
            event.content.model_dump(mode="json") if event.content is not None else None
        )
        stream_events.append(
            {
                "type": event.type.value,
                "elapsed_seconds": round(elapsed, 6),
                "since_previous_seconds": round(since_prev, 6),
                "content": event_payload,
            }
        )

        if event.type == StreamQueueItemType.content:
            if first_content_seconds is None:
                first_content_seconds = elapsed
            if event_payload is not None:
                streamed_contents.append(event_payload)
        elif event.type == StreamQueueItemType.error_retry:
            retry_events += 1
        elif event.type == StreamQueueItemType.done:
            terminal_status = "done"
            done_payload = event_payload
            if event.content is not None:
                committed_turn_id = event.content.id
        elif event.type == StreamQueueItemType.error_fail:
            terminal_status = "error_fail"

    foreground_seconds = time.perf_counter() - started_at

    # Wait for any scheduled background summary tasks so their prompts, timings,
    # and DB compaction effects are cleanly attributed to this request.
    recorder.set_phase("background_summary")
    bg_started_at = time.perf_counter()
    await engine.local_model_service.join_task_queue()
    background_summary_seconds = time.perf_counter() - bg_started_at
    total_request_seconds = foreground_seconds + background_summary_seconds

    llm_calls = recorder.end_request()
    after_snapshot = capture_db_snapshot(engine, session_narrative_id)
    db_reflection = build_db_reflection_result(
        engine,
        session_narrative_id,
        before_snapshot,
        after_snapshot,
        committed_turn_id,
    )

    story_calls = [c for c in llm_calls if c["schema_title"] == "StoryCreationResponse"]
    char_calls = [c for c in llm_calls if c["schema_title"] == "CharacterUpdateResponse"]
    summary_calls = [
        c
        for c in llm_calls
        if c["schema_title"] in {"StorySummaryResponse", "CharacterMemorySummaryResponse"}
    ]

    story_llm_seconds = sum(float(c["elapsed_seconds"]) for c in story_calls)
    char_llm_seconds = sum(float(c["elapsed_seconds"]) for c in char_calls)
    # Clamp union wall-clock durations to individual sums to prevent 6-decimal rounding inversions.
    char_wall_seconds = min(char_llm_seconds, _compute_union_wall_seconds(char_calls))
    summary_llm_seconds = sum(float(c["elapsed_seconds"]) for c in summary_calls)
    summary_wall_seconds = min(
        summary_llm_seconds, _compute_union_wall_seconds(summary_calls)
    )
    total_llm_seconds = sum(float(c["elapsed_seconds"]) for c in llm_calls)
    total_llm_wall_seconds = min(
        total_llm_seconds, _compute_union_wall_seconds(llm_calls)
    )
    non_llm_overhead = max(0.0, total_request_seconds - total_llm_wall_seconds)

    prompt_token_values = [c["prompt_tokens"] for c in llm_calls if c["prompt_tokens"] is not None]
    output_token_values = [c["output_tokens"] for c in llm_calls if c["output_tokens"] is not None]
    total_prompt_tokens = sum(prompt_token_values) if prompt_token_values else None
    total_output_tokens = sum(output_token_values) if output_token_values else None
    avg_output_tps = (
        round(total_output_tokens / total_llm_wall_seconds, 3)
        if total_output_tokens is not None and total_llm_wall_seconds > 0
        else None
    )

    first_story_ttft = next(
        (c["first_token_seconds"] for c in story_calls if c["first_token_seconds"] is not None),
        None,
    )
    char_ttfts = [
        float(c["first_token_seconds"])
        for c in char_calls
        if c["first_token_seconds"] is not None
    ]
    summary_ttfts = [
        float(c["first_token_seconds"])
        for c in summary_calls
        if c["first_token_seconds"] is not None
    ]
    all_ttfts = [
        float(c["first_token_seconds"])
        for c in llm_calls
        if c["first_token_seconds"] is not None
    ]

    return {
        "request_index": request_index,
        "started_at": request_started_iso,
        "user_input": user_input,
        "status": terminal_status,
        "committed_turn_id": committed_turn_id,
        "timings": {
            "total_request_seconds": round(total_request_seconds, 6),
            "foreground_seconds": round(foreground_seconds, 6),
            "background_summary_seconds": round(background_summary_seconds, 6),
            "first_content_seconds": (
                round(first_content_seconds, 6)
                if first_content_seconds is not None
                else None
            ),
            "story_ttft_seconds": first_story_ttft,
            "avg_char_update_ttft_seconds": (
                round(sum(char_ttfts) / len(char_ttfts), 6) if char_ttfts else None
            ),
            "avg_summary_ttft_seconds": (
                round(sum(summary_ttfts) / len(summary_ttfts), 6) if summary_ttfts else None
            ),
            "avg_llm_ttft_seconds": (
                round(sum(all_ttfts) / len(all_ttfts), 6) if all_ttfts else None
            ),
            "total_ttft_seconds": round(sum(all_ttfts), 6) if all_ttfts else None,
            "story_llm_seconds": round(story_llm_seconds, 6),
            "character_update_llm_seconds": round(char_llm_seconds, 6),
            "character_update_wall_seconds": round(char_wall_seconds, 6),
            "summary_llm_seconds": round(summary_llm_seconds, 6),
            "summary_wall_seconds": round(summary_wall_seconds, 6),
            "total_llm_seconds": round(total_llm_seconds, 6),
            "total_llm_wall_seconds": round(total_llm_wall_seconds, 6),
            "non_llm_overhead_seconds": round(non_llm_overhead, 6),
        },
        "llm_stats": {
            "total_calls": len(llm_calls),
            "story_calls": len(story_calls),
            "character_update_calls": len(char_calls),
            "summary_calls": len(summary_calls),
            "stream_retry_events": retry_events,
            "total_prompt_tokens": total_prompt_tokens,
            "total_output_tokens": total_output_tokens,
            "avg_output_tokens_per_sec": avg_output_tps,
        },
        "prompts_and_llm_calls": llm_calls,
        "response_result": {
            "streamed_contents": streamed_contents,
            "done_turn": done_payload,
            "stream_events": stream_events,
        },
        "db_reflection": db_reflection,
    }


def summarize_pack_report(pack_report: dict[str, Any]) -> dict[str, Any]:
    """Produce a compact pack summary (excluding bulky full prompt texts)."""
    compact_requests = []
    for req in pack_report["requests"]:
        compact_calls = [
            {
                "request_call_index": c["request_call_index"],
                "phase": c["phase"],
                "schema_title": c["schema_title"],
                "stream": c["stream"],
                "prompt_chars": c["prompt_chars"],
                "prompt_tokens": c["prompt_tokens"],
                "output_chars": c["output_chars"],
                "output_tokens": c["output_tokens"],
                "first_token_seconds": c["first_token_seconds"],
                "elapsed_seconds": c["elapsed_seconds"],
                "output_tokens_per_sec": c["output_tokens_per_sec"],
                "is_valid_json": c["is_valid_json"],
                "interrupted": c["interrupted"],
                "error": c["error"],
            }
            for c in req["prompts_and_llm_calls"]
        ]
        compact_requests.append(
            {
                "request_index": req["request_index"],
                "user_input": req["user_input"],
                "status": req["status"],
                "committed_turn_id": req["committed_turn_id"],
                "timings": req["timings"],
                "llm_stats": req["llm_stats"],
                "llm_calls_summary": compact_calls,
                "db_reflection_counts": req["db_reflection"]["counts"],
                "persisted": req["db_reflection"]["persisted"],
            }
        )

    return {
        "pack_id": pack_report["pack_id"],
        "title": pack_report["title"],
        "genre": pack_report["genre"],
        "language": pack_report["language"],
        "character_count": pack_report["character_count"],
        "initial_turn_count": pack_report["initial_turn_count"],
        "initial_story_cutoff_index": pack_report["initial_story_cutoff_index"],
        "input_count": pack_report["input_count"],
        "session_narrative_id": pack_report["session_narrative_id"],
        "summary_config": pack_report["summary_config"],
        "timings": pack_report["timings"],
        "stats": pack_report["stats"],
        "initial_prompt_diagnostics": pack_report["initial_prompt_diagnostics"],
        "requests": compact_requests,
    }


def compute_language_stats(pack_summaries: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate timing and token metrics grouped by scenario pack language."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for pack in pack_summaries:
        grouped.setdefault(str(pack.get("language", "unknown")), []).append(pack)

    result: dict[str, dict[str, Any]] = {}
    for lang, packs_in_lang in sorted(grouped.items()):
        reqs = [r for p in packs_in_lang for r in p["requests"]]
        req_durations = [float(r["timings"]["total_request_seconds"]) for r in reqs]
        fc_durations = [
            float(r["timings"]["first_content_seconds"])
            for r in reqs
            if r["timings"]["first_content_seconds"] is not None
        ]
        story_ttfts = [
            float(r["timings"]["story_ttft_seconds"])
            for r in reqs
            if r["timings"].get("story_ttft_seconds") is not None
        ]
        call_ttfts = [
            float(c["first_token_seconds"])
            for r in reqs
            for c in r.get("llm_calls_summary", [])
            if c.get("first_token_seconds") is not None
        ]
        total_llm_wall_seconds = sum(
            float(r["timings"].get("total_llm_wall_seconds", r["timings"]["total_llm_seconds"]))
            for r in reqs
        )
        prompt_toks = [
            int(r["llm_stats"]["total_prompt_tokens"])
            for r in reqs
            if r["llm_stats"]["total_prompt_tokens"] is not None
        ]
        output_toks = [
            int(r["llm_stats"]["total_output_tokens"])
            for r in reqs
            if r["llm_stats"]["total_output_tokens"] is not None
        ]
        total_prompt = sum(prompt_toks) if prompt_toks else None
        total_output = sum(output_toks) if output_toks else None
        avg_tps = (
            round(total_output / total_llm_wall_seconds, 3)
            if total_output is not None and total_llm_wall_seconds > 0
            else None
        )
        result[lang] = {
            "pack_count": len(packs_in_lang),
            "total_requests": len(reqs),
            "succeeded_requests": sum(1 for r in reqs if r["status"] == "done"),
            "failed_requests": sum(1 for r in reqs if r["status"] not in {"done", "dry_run"}),
            "total_stream_retries": sum(int(r["llm_stats"]["stream_retry_events"]) for r in reqs),
            "total_requests_seconds": round(sum(req_durations), 6),
            "avg_request_seconds": (
                round(sum(req_durations) / len(req_durations), 6) if req_durations else 0.0
            ),
            "avg_first_content_seconds": (
                round(sum(fc_durations) / len(fc_durations), 6) if fc_durations else None
            ),
            "avg_story_ttft_seconds": (
                round(sum(story_ttfts) / len(story_ttfts), 6) if story_ttfts else None
            ),
            "avg_llm_ttft_seconds": (
                round(sum(call_ttfts) / len(call_ttfts), 6) if call_ttfts else None
            ),
            "total_llm_calls": sum(int(r["llm_stats"]["total_calls"]) for r in reqs),
            "total_summary_calls": sum(int(r["llm_stats"]["summary_calls"]) for r in reqs),
            "total_prompt_tokens": total_prompt,
            "total_output_tokens": total_output,
            "avg_output_tokens_per_sec": avg_tps,
        }
    return result


def render_markdown_report(run_summary: dict[str, Any]) -> str:
    """Render a human-readable Markdown performance report from ``summary.json`` data."""
    meta = run_summary["metadata"]
    overall = run_summary["overall_stats"]
    lines = [
        "# Narrative Engine 성능 벤치마크 리포트",
        "",
        "## 실행 정보",
        f"- 실행 시각 (UTC): `{meta['started_at']}` ~ `{meta.get('finished_at', '진행 중')}`",
        f"- 모드: `{'DRY-RUN' if meta['dry_run'] else 'LIVE LLM'}`",
        f"- 모델: `{meta['repo_id']}` / `{meta['model_filename']}` (revision=`{meta['model_revision']}`)",
        f"- 설정: `languages={meta['languages']}`, `n_ctx={meta['n_ctx']}`, `max_tokens={meta['max_tokens']}`, `max_concurrency={meta.get('max_concurrency', MAX_CONCURRENCY)}`",
        f"- DB: `{meta['db_path']}`",
        f"- 시나리오 팩 수: `{overall['pack_count']}` / 총 요청 수: `{overall['total_requests']}`",
        "",
        "## 전체 요약",
        f"- 모델 초기화 시간: `{overall['engine_init_seconds']:.3f}s`",
        f"- 전체 벤치마크 소요 시간(시딩+요청): `{overall['benchmark_wall_seconds']:.3f}s`",
        f"- 전체 요청 순수 처리 시간 합계: `{overall['total_requests_seconds']:.3f}s`",
        f"- 요청당 평균 처리 시간: `{overall['avg_request_seconds']:.3f}s` (최소 `{overall['min_request_seconds']:.3f}s` / 최대 `{overall['max_request_seconds']:.3f}s`)",
        f"- 평균 첫 토큰 생성 시간(Story TTFT): `{overall['avg_story_ttft_seconds']:.3f}s` | 전체 LLM 호출 평균 TTFT: `{overall['avg_llm_ttft_seconds']:.3f}s`"
        if overall.get("avg_story_ttft_seconds") is not None
        and overall.get("avg_llm_ttft_seconds") is not None
        else "- 평균 첫 토큰 생성 시간(TTFT): `N/A`",
        f"- 평균 첫 콘텐츠 스트리밍(First Content): `{overall['avg_first_content_seconds']:.3f}s`"
        if overall["avg_first_content_seconds"] is not None
        else "- 평균 첫 콘텐츠 스트리밍(First Content): `N/A`",
        f"- 성공/실패 요청: `{overall['succeeded_requests']}` 성공 / `{overall['failed_requests']}` 실패 (스트림 재시도 `{overall['total_stream_retries']}`회)",
        f"- 총 LLM 호출 수: `{overall['total_llm_calls']}` (Story `{overall['total_story_calls']}`, CharacterUpdate `{overall['total_character_update_calls']}`, Summary `{overall['total_summary_calls']}`)",
        f"- 토큰 합계: 입력 `{overall['total_prompt_tokens']}` / 출력 `{overall['total_output_tokens']}` / 평균 출력 속도 `{overall['avg_output_tokens_per_sec']} tok/s`",
        "",
        "## 언어별 성능 요약",
        "",
        "| 언어 | 팩 수 | 요청수 | 요청합(s) | 요청평균(s) | Story TTFT(s) | 전체 LLM TTFT(s) | 평균 첫콘텐츠(s) | LLM호출 (Summary) | 성공/실패 | 입력/출력 tok | 출력속도(tok/s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for lang, ls in sorted(run_summary.get("by_language", {}).items()):
        fc = (
            f"{ls['avg_first_content_seconds']:.3f}"
            if ls["avg_first_content_seconds"] is not None
            else "-"
        )
        s_ttft = (
            f"{ls['avg_story_ttft_seconds']:.3f}"
            if ls.get("avg_story_ttft_seconds") is not None
            else "-"
        )
        c_ttft = (
            f"{ls['avg_llm_ttft_seconds']:.3f}"
            if ls.get("avg_llm_ttft_seconds") is not None
            else "-"
        )
        tok = (
            f"{ls['total_prompt_tokens']}/{ls['total_output_tokens']}"
            if ls["total_prompt_tokens"] is not None
            else "-"
        )
        tps = (
            f"{ls['avg_output_tokens_per_sec']:.2f}"
            if ls["avg_output_tokens_per_sec"] is not None
            else "-"
        )
        lines.append(
            f"| `{lang}` | {ls['pack_count']} | {ls['total_requests']} | "
            f"{ls['total_requests_seconds']:.3f} | {ls['avg_request_seconds']:.3f} | {s_ttft} | {c_ttft} | {fc} | "
            f"{ls['total_llm_calls']} ({ls['total_summary_calls']}) | {ls['succeeded_requests']}/{ls['failed_requests']} | {tok} | {tps} |"
        )

    lines.extend(
        [
            "",
            "## 시나리오 팩별 결과",
            "",
            "| Pack ID | 언어 | 제목 | 캐릭터 | 초기턴 (cutoff) | 요청수 | 팩 총시간(s) | 요청합(s) | 요청평균(s) | LLM호출 (Summary) | 성공/실패 | 출력속도(tok/s) |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for pack in run_summary["packs"]:
        t = pack["timings"]
        s = pack["stats"]
        tps = (
            f"{s['avg_output_tokens_per_sec']:.2f}"
            if s["avg_output_tokens_per_sec"] is not None
            else "-"
        )
        lines.append(
            f"| `{pack['pack_id']}` | `{pack['language']}` | {pack['title']} | {pack['character_count']} | "
            f"{pack['initial_turn_count']} ({pack['initial_story_cutoff_index']}) | "
            f"{pack['input_count']} | {t['pack_total_with_seed_seconds']:.3f} | "
            f"{t['pack_requests_total_seconds']:.3f} | {t['avg_request_seconds']:.3f} | "
            f"{s['total_llm_calls']} ({s['summary_calls']}) | {s['succeeded_requests']}/{s['failed_requests']} | {tps} |"
        )

    lines.extend(["", "## 시나리오별 요청 및 LLM 호출 상세 (첫 토큰 TTFT / 총 응답시간)", ""])
    for pack in run_summary["packs"]:
        lines.append(f"### `{pack['pack_id']}` [`{pack['language']}`] — {pack['title']}")
        lines.append("")
        lines.append("#### 1) 사용자 요청별 요약")
        lines.append("")
        lines.append(
            "| 요청 # | 상태 | 스토리 첫토큰 TTFT(s) | 첫콘텐츠(s) | 캐릭터 평균 TTFT(s) | 총 TTFT 합(s) | 총 응답시간(s) | 전경(s) | 요약대기(s) | LLM호출 (Summary) | 입력/출력 tok | DB반영(대사/기억/캐릭터/의견) |"
        )
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for req in pack["requests"]:
            rt = req["timings"]
            rs = req["llm_stats"]
            dc = req["db_reflection_counts"]
            sttft = (
                f"{rt['story_ttft_seconds']:.3f}"
                if rt.get("story_ttft_seconds") is not None
                else "-"
            )
            fc = (
                f"{rt['first_content_seconds']:.3f}"
                if rt["first_content_seconds"] is not None
                else "-"
            )
            cttft = (
                f"{rt['avg_char_update_ttft_seconds']:.3f}"
                if rt.get("avg_char_update_ttft_seconds") is not None
                else "-"
            )
            tot_ttft = (
                f"{rt['total_ttft_seconds']:.3f}"
                if rt.get("total_ttft_seconds") is not None
                else "-"
            )
            tok_str = (
                f"{rs['total_prompt_tokens']}/{rs['total_output_tokens']}"
                if rs["total_prompt_tokens"] is not None
                else "-"
            )
            db_str = (
                f"D:{dc['dialogue_count']} M:{dc['memory_count']} "
                f"C:{dc['updated_character_count']} O:{dc['changed_opinion_count']}"
            )
            if dc["story_compacted"] or dc["memory_compacted_character_ids"]:
                db_str += " [요약반영]"
            lines.append(
                f"| {req['request_index']} | `{req['status']}` | {sttft} | {fc} | {cttft} | {tot_ttft} | "
                f"{rt['total_request_seconds']:.3f} | {rt['foreground_seconds']:.3f} | "
                f"{rt['background_summary_seconds']:.3f} | {rs['total_calls']} ({rs['summary_calls']}) | "
                f"{tok_str} | {db_str} |"
            )

        lines.append("")
        lines.append("#### 2) 개별 LLM 요청별 첫 토큰 생성 시간(TTFT) 및 총 응답시간")
        lines.append("")
        lines.append(
            "| 요청 # | 호출 # | 단계 | 호출 유형 | 입력 tok | 출력 tok | 첫 토큰 TTFT(s) | 총 응답시간(s) | 출력속도(tok/s) |"
        )
        lines.append("|---:|---:|---|---|---:|---:|---:|---:|---:|")
        for req in pack["requests"]:
            for call in req.get("llm_calls_summary", []):
                ptok = str(call["prompt_tokens"]) if call.get("prompt_tokens") is not None else "-"
                otok = str(call["output_tokens"]) if call.get("output_tokens") is not None else "-"
                ttft = (
                    f"{call['first_token_seconds']:.3f}"
                    if call.get("first_token_seconds") is not None
                    else "-"
                )
                elapsed = f"{call['elapsed_seconds']:.3f}"
                tps = (
                    f"{call['output_tokens_per_sec']:.2f}"
                    if call.get("output_tokens_per_sec") is not None
                    else "-"
                )
                lines.append(
                    f"| {req['request_index']} | {call['request_call_index']} | `{call['phase']}` | "
                    f"`{call['schema_title']}` | {ptok} | {otok} | {ttft} | {elapsed} | {tps} |"
                )
        lines.append("")

    return "\n".join(lines) + "\n"


def compute_overall_stats(
    pack_summaries: list[dict[str, Any]],
    *,
    engine_init_seconds: float,
    benchmark_wall_seconds: float,
) -> dict[str, Any]:
    """Aggregate run-level benchmark statistics across completed scenario packs."""
    all_requests = [req for p in pack_summaries for req in p["requests"]]
    req_durations = [float(r["timings"]["total_request_seconds"]) for r in all_requests]
    fc_durations = [
        float(r["timings"]["first_content_seconds"])
        for r in all_requests
        if r["timings"]["first_content_seconds"] is not None
    ]
    story_ttfts = [
        float(r["timings"]["story_ttft_seconds"])
        for r in all_requests
        if r["timings"].get("story_ttft_seconds") is not None
    ]
    call_ttfts = [
        float(c["first_token_seconds"])
        for r in all_requests
        for c in r.get("llm_calls_summary", [])
        if c.get("first_token_seconds") is not None
    ]
    total_llm_seconds = sum(float(r["timings"]["total_llm_seconds"]) for r in all_requests)
    total_llm_wall_seconds = sum(
        float(r["timings"].get("total_llm_wall_seconds", r["timings"]["total_llm_seconds"]))
        for r in all_requests
    )
    prompt_tokens_list = [
        int(r["llm_stats"]["total_prompt_tokens"])
        for r in all_requests
        if r["llm_stats"]["total_prompt_tokens"] is not None
    ]
    output_tokens_list = [
        int(r["llm_stats"]["total_output_tokens"])
        for r in all_requests
        if r["llm_stats"]["total_output_tokens"] is not None
    ]
    total_prompt_tokens = sum(prompt_tokens_list) if prompt_tokens_list else None
    total_output_tokens = sum(output_tokens_list) if output_tokens_list else None
    avg_tps = (
        round(total_output_tokens / total_llm_wall_seconds, 3)
        if total_output_tokens is not None and total_llm_wall_seconds > 0
        else None
    )

    return {
        "pack_count": len(pack_summaries),
        "total_requests": len(all_requests),
        "succeeded_requests": sum(1 for r in all_requests if r["status"] == "done"),
        "failed_requests": sum(1 for r in all_requests if r["status"] != "done"),
        "total_stream_retries": sum(
            int(r["llm_stats"]["stream_retry_events"]) for r in all_requests
        ),
        "engine_init_seconds": round(engine_init_seconds, 6),
        "benchmark_wall_seconds": round(benchmark_wall_seconds, 6),
        "total_seed_seconds": round(
            sum(float(p["timings"]["seed_seconds"]) for p in pack_summaries), 6
        ),
        "total_requests_seconds": round(sum(req_durations), 6),
        "avg_request_seconds": round(
            sum(req_durations) / len(req_durations), 6
        )
        if req_durations
        else 0.0,
        "min_request_seconds": round(min(req_durations), 6) if req_durations else 0.0,
        "max_request_seconds": round(max(req_durations), 6) if req_durations else 0.0,
        "avg_first_content_seconds": (
            round(sum(fc_durations) / len(fc_durations), 6) if fc_durations else None
        ),
        "avg_story_ttft_seconds": (
            round(sum(story_ttfts) / len(story_ttfts), 6) if story_ttfts else None
        ),
        "avg_llm_ttft_seconds": (
            round(sum(call_ttfts) / len(call_ttfts), 6) if call_ttfts else None
        ),
        "total_llm_calls": sum(int(r["llm_stats"]["total_calls"]) for r in all_requests),
        "total_story_calls": sum(int(r["llm_stats"]["story_calls"]) for r in all_requests),
        "total_character_update_calls": sum(
            int(r["llm_stats"]["character_update_calls"]) for r in all_requests
        ),
        "total_summary_calls": sum(
            int(r["llm_stats"]["summary_calls"]) for r in all_requests
        ),
        "total_llm_seconds": round(total_llm_seconds, 6),
        "total_llm_wall_seconds": round(total_llm_wall_seconds, 6),
        "total_prompt_tokens": total_prompt_tokens,
        "total_output_tokens": total_output_tokens,
        "avg_output_tokens_per_sec": avg_tps,
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


async def run_scenario_pack(
    engine: NarrativeEngine,
    recorder: LLMCallRecorder,
    pack: ScenarioPack,
    *,
    summary_controller: SummaryRatioController | None = None,
    global_summary_trigger_ratio: float | None = None,
    global_summary_target_ratio: float | None = None,
    max_inputs: int | None = None,
    token_counter: Callable[[str], int] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Seed one scenario pack and run its user inputs, returning the full pack report."""
    pack_started_iso = _utc_now_iso()
    pack_wall_start = time.perf_counter()

    # Align PromptPack and validation limits with this scenario pack's language.
    set_engine_language(engine, pack.language)

    # Apply per-pack (or global CLI override) summary trigger/target ratios.
    effective_summary_config = resolve_pack_summary_ratios(
        pack,
        global_trigger_override=global_summary_trigger_ratio,
        global_target_override=global_summary_target_ratio,
    )
    if summary_controller is not None:
        summary_controller.configure(
            story_trigger=effective_summary_config["story_trigger_ratio"],
            story_target=effective_summary_config["story_target_ratio"],
            memory_trigger=effective_summary_config["memory_trigger_ratio"],
            memory_target=effective_summary_config["memory_target_ratio"],
        )

    session_narrative_id, char_id_by_name, seed_seconds = seed_scenario_pack(engine, pack)
    initial_diagnostics = collect_prompt_diagnostics(
        engine, session_narrative_id, token_counter
    )

    inputs_to_run = (
        pack.test_user_inputs[:max_inputs]
        if max_inputs is not None
        else pack.test_user_inputs
    )

    requests_reports: list[dict[str, Any]] = []
    requests_started = time.perf_counter()

    if dry_run:
        llm_service = engine.local_model_service.llm_service
        for idx, user_input in enumerate(inputs_to_run, start=1):
            t0 = time.perf_counter()
            _, story_prompt = llm_service.create_story_prompt(
                session_narrative_id,
                user_input,
                return_allowed_ids=True,
            )
            elapsed = time.perf_counter() - t0
            requests_reports.append(
                {
                    "request_index": idx,
                    "started_at": _utc_now_iso(),
                    "user_input": user_input,
                    "status": "dry_run",
                    "committed_turn_id": None,
                    "timings": {
                        "total_request_seconds": round(elapsed, 6),
                        "foreground_seconds": round(elapsed, 6),
                        "background_summary_seconds": 0.0,
                        "first_content_seconds": None,
                        "story_ttft_seconds": None,
                        "story_llm_seconds": 0.0,
                        "character_update_llm_seconds": 0.0,
                        "character_update_wall_seconds": 0.0,
                        "summary_llm_seconds": 0.0,
                        "summary_wall_seconds": 0.0,
                        "total_llm_seconds": 0.0,
                        "total_llm_wall_seconds": 0.0,
                        "non_llm_overhead_seconds": round(elapsed, 6),
                    },
                    "llm_stats": {
                        "total_calls": 0,
                        "story_calls": 0,
                        "character_update_calls": 0,
                        "summary_calls": 0,
                        "stream_retry_events": 0,
                        "total_prompt_tokens": None,
                        "total_output_tokens": None,
                        "avg_output_tokens_per_sec": None,
                    },
                    "prompts_and_llm_calls": [
                        {
                            "global_call_index": 0,
                            "request_call_index": 1,
                            "phase": "dry_run_preview",
                            "schema_title": "StoryCreationResponse",
                            "stream": True,
                            "started_at": _utc_now_iso(),
                            "messages": [{"role": "user", "content": story_prompt}],
                            "prompt_text": story_prompt,
                            "prompt_chars": len(story_prompt),
                            "prompt_tokens": (
                                token_counter(story_prompt)
                                if token_counter is not None
                                else None
                            ),
                            "elapsed_seconds": 0.0,
                            "first_token_seconds": None,
                            "raw_output": "",
                            "parsed_output": None,
                            "is_valid_json": False,
                            "output_chars": 0,
                            "output_tokens": 0,
                            "output_tokens_per_sec": None,
                            "usage": None,
                            "interrupted": False,
                            "error": None,
                        }
                    ],
                    "response_result": {
                        "streamed_contents": [],
                        "done_turn": None,
                        "stream_events": [],
                    },
                    "db_reflection": {
                        "persisted": False,
                        "new_turn_ids": [],
                        "total_turn_count_before": len(pack.prior_turns),
                        "total_turn_count_after": len(pack.prior_turns),
                        "narrative_changes": {},
                        "created_turn": None,
                        "created_dialogues": [],
                        "created_memories": [],
                        "character_changes": [],
                        "opinion_changes": [],
                        "counts": {
                            "dialogue_count": 0,
                            "memory_count": 0,
                            "updated_character_count": 0,
                            "changed_opinion_count": 0,
                            "story_compacted": False,
                            "memory_compacted_character_ids": [],
                        },
                    },
                }
            )
    else:
        for idx, user_input in enumerate(inputs_to_run, start=1):
            print(
                f"  [{pack.pack_id}] 요청 {idx}/{len(inputs_to_run)} 실행 중...",
                flush=True,
            )
            req_report = await run_single_request(
                engine,
                recorder,
                session_narrative_id,
                idx,
                user_input,
            )
            requests_reports.append(req_report)
            rt = req_report["timings"]
            rs = req_report["llm_stats"]
            dc = req_report["db_reflection"]["counts"]
            print(
                f"    -> status={req_report['status']} | total={rt['total_request_seconds']:.2f}s "
                f"(fg={rt['foreground_seconds']:.2f}s, bg={rt['background_summary_seconds']:.2f}s, "
                f"story_ttft={rt['story_ttft_seconds']}, avg_char_ttft={rt['avg_char_update_ttft_seconds']}, "
                f"first_content={rt['first_content_seconds']}) | "
                f"llm_calls={rs['total_calls']} (summary={rs['summary_calls']}, retries={rs['stream_retry_events']}) | "
                f"DB[D={dc['dialogue_count']}, M={dc['memory_count']}, C={dc['updated_character_count']}, O={dc['changed_opinion_count']}]",
                flush=True,
            )

    pack_requests_total_seconds = time.perf_counter() - requests_started
    pack_total_with_seed_seconds = time.perf_counter() - pack_wall_start

    req_totals = [float(r["timings"]["total_request_seconds"]) for r in requests_reports]
    fg_totals = [float(r["timings"]["foreground_seconds"]) for r in requests_reports]
    bg_totals = [float(r["timings"]["background_summary_seconds"]) for r in requests_reports]
    fc_totals = [
        float(r["timings"]["first_content_seconds"])
        for r in requests_reports
        if r["timings"]["first_content_seconds"] is not None
    ]
    total_llm_seconds = sum(float(r["timings"]["total_llm_seconds"]) for r in requests_reports)
    total_llm_wall_seconds = sum(
        float(r["timings"].get("total_llm_wall_seconds", r["timings"]["total_llm_seconds"]))
        for r in requests_reports
    )
    prompt_toks = [
        int(r["llm_stats"]["total_prompt_tokens"])
        for r in requests_reports
        if r["llm_stats"]["total_prompt_tokens"] is not None
    ]
    output_toks = [
        int(r["llm_stats"]["total_output_tokens"])
        for r in requests_reports
        if r["llm_stats"]["total_output_tokens"] is not None
    ]
    total_prompt_tokens = sum(prompt_toks) if prompt_toks else None
    total_output_tokens = sum(output_toks) if output_toks else None
    avg_tps = (
        round(total_output_tokens / total_llm_wall_seconds, 3)
        if total_output_tokens is not None and total_llm_wall_seconds > 0
        else None
    )

    return {
        "pack_id": pack.pack_id,
        "title": pack.title,
        "genre": pack.genre,
        "language": pack.language,
        "started_at": pack_started_iso,
        "finished_at": _utc_now_iso(),
        "session_narrative_id": session_narrative_id,
        "character_id_by_name": char_id_by_name,
        "character_count": len(pack.characters),
        "initial_turn_count": len(pack.prior_turns),
        "initial_story_cutoff_index": pack.story_cutoff_index,
        "input_count": len(inputs_to_run),
        "summary_config": effective_summary_config,
        "initial_prompt_diagnostics": initial_diagnostics,
        "timings": {
            "seed_seconds": seed_seconds,
            "pack_requests_total_seconds": round(pack_requests_total_seconds, 6),
            "pack_total_with_seed_seconds": round(pack_total_with_seed_seconds, 6),
            "sum_foreground_seconds": round(sum(fg_totals), 6),
            "sum_background_summary_seconds": round(sum(bg_totals), 6),
            "avg_request_seconds": (
                round(sum(req_totals) / len(req_totals), 6) if req_totals else 0.0
            ),
            "min_request_seconds": round(min(req_totals), 6) if req_totals else 0.0,
            "max_request_seconds": round(max(req_totals), 6) if req_totals else 0.0,
            "avg_first_content_seconds": (
                round(sum(fc_totals) / len(fc_totals), 6) if fc_totals else None
            ),
            "total_llm_seconds": round(total_llm_seconds, 6),
            "total_llm_wall_seconds": round(total_llm_wall_seconds, 6),
        },
        "stats": {
            "succeeded_requests": sum(1 for r in requests_reports if r["status"] == "done"),
            "failed_requests": sum(
                1 for r in requests_reports if r["status"] not in {"done", "dry_run"}
            ),
            "total_llm_calls": sum(int(r["llm_stats"]["total_calls"]) for r in requests_reports),
            "story_calls": sum(int(r["llm_stats"]["story_calls"]) for r in requests_reports),
            "character_update_calls": sum(
                int(r["llm_stats"]["character_update_calls"]) for r in requests_reports
            ),
            "summary_calls": sum(int(r["llm_stats"]["summary_calls"]) for r in requests_reports),
            "stream_retry_events": sum(
                int(r["llm_stats"]["stream_retry_events"]) for r in requests_reports
            ),
            "total_prompt_tokens": total_prompt_tokens,
            "total_output_tokens": total_output_tokens,
            "avg_output_tokens_per_sec": avg_tps,
        },
        "requests": requests_reports,
    }


async def run_benchmark(
    *,
    packs: list[ScenarioPack],
    output_dir: Path,
    repo_id: str = DEFAULT_MODEL_REPO_ID,
    model_filename: str | None = DEFAULT_MODEL_FILENAME,
    model_revision: str = DEFAULT_MODEL_REVISION,
    n_ctx: int = N_CTX,
    max_tokens: int = MAX_TOKENS,
    max_concurrency: int = MAX_CONCURRENCY,
    in_memory_db: bool = False,
    summary_trigger_ratio: float | None = None,
    summary_target_ratio: float | None = None,
    max_inputs: int | None = None,
    dry_run: bool = False,
    engine_override: NarrativeEngine | None = None,
) -> dict[str, Any]:
    """Run the full benchmark across ``packs`` and persist JSON/Markdown reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    packs_dir = output_dir / "packs"
    packs_dir.mkdir(parents=True, exist_ok=True)

    db_path = ":memory:" if in_memory_db else (output_dir / "benchmark.db").resolve().as_posix()
    started_at_iso = _utc_now_iso()

    # Validate all packs upfront against their respective language PromptPacks.
    for pack in packs:
        resolved_prompt_pack = resolve_prompt_pack(language=pack.language)
        errors = validate_scenario_pack(pack, prompt_pack=resolved_prompt_pack)
        if errors:
            joined = "\n  - ".join(errors)
            raise ValueError(f"ScenarioPack {pack.pack_id!r} validation failed:\n  - {joined}")

    initial_language = packs[0].language if packs else "en"
    languages_in_run = sorted({pack.language for pack in packs})

    # In dry-run mode without an explicit engine_override, avoid downloading models or starting llama-server.
    orig_resolve_model = None
    if dry_run and engine_override is None:
        import narrative_engine.engine as engine_module

        orig_resolve_model = engine_module.resolve_model_path
        engine_module.resolve_model_path = lambda **kwargs: "dry-run-model.gguf"  # type: ignore[assignment]

    try:
        init_started = time.perf_counter()
        if engine_override is not None:
            engine = engine_override
            owns_engine = False
        else:
            engine = NarrativeEngine(
                db_path=db_path,
                repo_id=repo_id,
                model_filename=model_filename,
                model_revision=model_revision,
                n_ctx=n_ctx,
                max_tokens=max_tokens,
                max_concurrency=max_concurrency,
                language=initial_language,
            )
            if dry_run:
                engine.database.migrate()
            else:
                await engine.initialize()
            owns_engine = True
        engine_init_seconds = time.perf_counter() - init_started
    finally:
        if orig_resolve_model is not None:
            import narrative_engine.engine as engine_module

            engine_module.resolve_model_path = orig_resolve_model

    summary_controller = SummaryRatioController(engine)
    summary_controller.attach()
    token_counter = _make_token_counter(
        engine,
        dry_run=dry_run and engine_override is None,
    )
    recorder = LLMCallRecorder(engine, token_counter=token_counter)
    recorder.attach()

    benchmark_started = time.perf_counter()
    pack_summaries: list[dict[str, Any]] = []

    metadata = {
        "started_at": started_at_iso,
        "finished_at": None,
        "dry_run": dry_run,
        "repo_id": repo_id,
        "model_filename": model_filename,
        "model_revision": model_revision,
        "n_ctx": n_ctx,
        "max_tokens": max_tokens,
        "max_concurrency": max_concurrency,
        "languages": languages_in_run,
        "db_path": db_path,
        "output_dir": str(output_dir),
        "summary_trigger_ratio": (
            SUMMARY_TRIGGER_CONTEXT_RATIO
            if summary_trigger_ratio is None
            else summary_trigger_ratio
        ),
        "summary_target_ratio": (
            SUMMARY_TARGET_CONTEXT_RATIO
            if summary_target_ratio is None
            else summary_target_ratio
        ),
        "selected_pack_ids": [p.pack_id for p in packs],
        "max_inputs_per_pack": max_inputs,
    }

    try:
        for pack_idx, pack in enumerate(packs, start=1):
            print(
                f"\n=== [{pack_idx}/{len(packs)}] 시나리오 팩: {pack.pack_id} [{pack.language}] "
                f"({pack.title} | 캐릭터 {len(pack.characters)}명 | 초기턴 {len(pack.prior_turns)}턴) ===",
                flush=True,
            )
            pack_report = await run_scenario_pack(
                engine,
                recorder,
                pack,
                summary_controller=summary_controller,
                global_summary_trigger_ratio=summary_trigger_ratio,
                global_summary_target_ratio=summary_target_ratio,
                max_inputs=max_inputs,
                token_counter=token_counter,
                dry_run=dry_run,
            )

            # Save full per-pack artifact immediately (contains full prompts, raw/parsed outputs, DB diffs).
            pack_file = packs_dir / f"{pack.pack_id}.json"
            _write_json(pack_file, pack_report)

            pack_summary = summarize_pack_report(pack_report)
            pack_summaries.append(pack_summary)

            pt = pack_report["timings"]
            print(
                f"  => 팩 완료: 총 {pt['pack_total_with_seed_seconds']:.2f}s "
                f"(시딩 {pt['seed_seconds']:.3f}s, 요청합 {pt['pack_requests_total_seconds']:.2f}s, "
                f"요청평균 {pt['avg_request_seconds']:.2f}s) | 저장: {pack_file}",
                flush=True,
            )

            # Persist incremental summary & markdown report after each pack.
            wall_so_far = time.perf_counter() - benchmark_started
            partial_summary = {
                "metadata": {**metadata, "finished_at": _utc_now_iso()},
                "overall_stats": compute_overall_stats(
                    pack_summaries,
                    engine_init_seconds=engine_init_seconds,
                    benchmark_wall_seconds=wall_so_far,
                ),
                "by_language": compute_language_stats(pack_summaries),
                "packs": pack_summaries,
            }
            _write_json(output_dir / "summary.json", partial_summary)
            (output_dir / "report.md").write_text(
                render_markdown_report(partial_summary),
                encoding="utf-8",
            )
    finally:
        recorder.detach()
        summary_controller.detach()
        if owns_engine:
            await engine.close()

    total_wall = time.perf_counter() - benchmark_started
    final_summary = {
        "metadata": {**metadata, "finished_at": _utc_now_iso()},
        "overall_stats": compute_overall_stats(
            pack_summaries,
            engine_init_seconds=engine_init_seconds,
            benchmark_wall_seconds=total_wall,
        ),
        "by_language": compute_language_stats(pack_summaries),
        "packs": pack_summaries,
    }
    _write_json(output_dir / "summary.json", final_summary)
    (output_dir / "report.md").write_text(
        render_markdown_report(final_summary),
        encoding="utf-8",
    )
    return final_summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run NarrativeEngine performance benchmarks across 10 pre-populated scenario packs."
    )
    parser.add_argument(
        "--list-packs",
        action="store_true",
        help="List all available scenario packs and exit.",
    )
    parser.add_argument(
        "--packs",
        nargs="+",
        default=None,
        help="Subset of scenario pack IDs to run (default: all 10 packs).",
    )
    parser.add_argument(
        "--max-inputs",
        type=int,
        default=None,
        help="Limit the number of user inputs executed per scenario pack.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write results (default: benchmarks/results/run_<timestamp>).",
    )
    parser.add_argument(
        "--in-memory-db",
        action="store_true",
        help="Use SQLite ':memory:' instead of saving benchmark.db in output_dir.",
    )
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_MODEL_REPO_ID,
        help=f"Hugging Face GGUF repository ID (default: {DEFAULT_MODEL_REPO_ID}).",
    )
    parser.add_argument(
        "--model-filename",
        default=DEFAULT_MODEL_FILENAME,
        help=f"GGUF filename inside repo (default: {DEFAULT_MODEL_FILENAME}).",
    )
    parser.add_argument(
        "--model-revision",
        default=DEFAULT_MODEL_REVISION,
        help=f"Hugging Face revision (default: {DEFAULT_MODEL_REVISION}).",
    )
    parser.add_argument(
        "--n-ctx",
        type=int,
        default=N_CTX,
        help=f"LLM context window size (default: {N_CTX}).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=MAX_TOKENS,
        help=f"Max output tokens per LLM call (default: {MAX_TOKENS}).",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=MAX_CONCURRENCY,
        help=f"Max concurrent character-update LLM calls / llama-server slots (default: {MAX_CONCURRENCY}).",
    )
    parser.add_argument(
        "--language-filter",
        choices=["ko", "en"],
        default=None,
        help="Run only scenario packs matching the given language ('ko' or 'en').",
    )
    parser.add_argument(
        "--summary-trigger-ratio",
        type=float,
        default=None,
        help=f"Override summary trigger context ratio (default: {SUMMARY_TRIGGER_CONTEXT_RATIO}).",
    )
    parser.add_argument(
        "--summary-target-ratio",
        type=float,
        default=None,
        help=f"Override summary target context ratio (default: {SUMMARY_TARGET_CONTEXT_RATIO}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and seed all packs and preview prompts without running LLM inference.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.list_packs:
        print(f"총 {len(ALL_SCENARIO_PACKS)}개 시나리오 팩:")
        for pack in ALL_SCENARIO_PACKS:
            summary_tag = ""
            if (
                pack.story_summary_trigger_ratio is not None
                or pack.memory_summary_trigger_ratio is not None
            ):
                summary_tag = (
                    f" | Summary(story={pack.story_summary_trigger_ratio}->{pack.story_summary_target_ratio}, "
                    f"mem={pack.memory_summary_trigger_ratio}->{pack.memory_summary_target_ratio})"
                )
            print(
                f"  - {pack.pack_id:30s} | [{pack.language}] {pack.title} ({pack.genre}) | "
                f"캐릭터 {len(pack.characters)}명 | 초기턴 {len(pack.prior_turns)}턴 "
                f"(cutoff={pack.story_cutoff_index}) | 입력 {len(pack.test_user_inputs)}개{summary_tag}"
            )
        return 0

    if args.packs:
        selected_packs: list[ScenarioPack] = []
        for pack_id in args.packs:
            if pack_id not in SCENARIO_PACKS_BY_ID:
                valid = ", ".join(SCENARIO_PACKS_BY_ID.keys())
                parser.error(f"Unknown pack_id {pack_id!r}. Available: {valid}")
            selected_packs.append(SCENARIO_PACKS_BY_ID[pack_id])
    else:
        selected_packs = list(ALL_SCENARIO_PACKS)

    if args.language_filter:
        selected_packs = [p for p in selected_packs if p.language == args.language_filter]
        if not selected_packs:
            parser.error(f"No scenario packs matched --language-filter={args.language_filter!r}.")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else DEFAULT_RESULTS_ROOT / f"run_{timestamp}"
    )

    summary = asyncio.run(
        run_benchmark(
            packs=selected_packs,
            output_dir=output_dir,
            repo_id=args.repo_id,
            model_filename=args.model_filename,
            model_revision=args.model_revision,
            n_ctx=args.n_ctx,
            max_tokens=args.max_tokens,
            max_concurrency=args.max_concurrency,
            in_memory_db=args.in_memory_db,
            summary_trigger_ratio=args.summary_trigger_ratio,
            summary_target_ratio=args.summary_target_ratio,
            max_inputs=args.max_inputs,
            dry_run=args.dry_run,
        )
    )

    overall = summary["overall_stats"]
    print("\n================ 벤치마크 완료 ================")
    print(f"시나리오 팩: {overall['pack_count']}개 | 총 요청: {overall['total_requests']}건")
    print(
        f"전체 소요 시간: {overall['benchmark_wall_seconds']:.2f}초 "
        f"(요청 합계 {overall['total_requests_seconds']:.2f}초, 요청 평균 {overall['avg_request_seconds']:.2f}초)"
    )
    print(
        f"성공: {overall['succeeded_requests']} | 실패: {overall['failed_requests']} | "
        f"LLM 호출: {overall['total_llm_calls']}회"
    )
    print(f"요약 리포트: {output_dir / 'report.md'}")
    print(f"요약 JSON:   {output_dir / 'summary.json'}")
    print(f"팩별 상세:   {output_dir / 'packs'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
