"""Run local-model story turns and inspect streaming, transitions, compaction, and DB state."""

import asyncio
from dataclasses import dataclass
import json
import re
import sys
import time

from narrative_engine.config import (
    CHARACTER_UPDATE_MAX_TOKENS_CAP,
    SUMMARY_TARGET_CONTEXT_RATIO,
    SUMMARY_TRIGGER_CONTEXT_RATIO,
)
from narrative_engine import (
    NarrativeEngine,
    TemplateCharacterBackgroundGraphSpec,
    TemplateNarrativeBackgroundGraphSpec,
)
from narrative_engine.domain.models import (
    DialogueType,
    SessionCharacter,
    SessionCharacterBackground,
    SessionCharacterMemory,
    SessionCharacterOpinion,
    SessionDialogue,
    SessionDialogue as SessionDialogueModel,
    SessionNarrative,
    SessionNarrativeBackground,
    SessionTurn,
)
from narrative_engine.domain.schemas.llm_io import (
    StreamQueueItemType,
)
from narrative_engine.exceptions import ResourceNotFoundError
from narrative_engine.prompts import (
    CharacterMemorySummaryInput,
    PromptBuilder,
    TurnMemoryPairInput,
    resolve_prompt_pack,
)

MODEL_REPO_ID = "unsloth/gemma-4-E4B-it-GGUF"
MODEL_FILENAME = "gemma-4-E4B-it-Q8_0.gguf"
MODEL_REVISION = "main"

# main.py 데모 세션에서도 요약 파이프라인이 실제로 트리거되도록 낮춘 비율
DEMO_SUMMARY_TRIGGER_RATIO = 0.05
DEMO_SUMMARY_TARGET_RATIO = 0.01

SUMMARY_SCHEMA_TITLES = frozenset(
    {"StorySummaryResponse", "CharacterMemorySummaryResponse"}
)
TRANSITION_SCHEMA_TITLE = "BackgroundTransitionResponse"


@dataclass(frozen=True)
class OutputConfig:
    """main.py의 모든 진단/디버그 출력 옵션을 한곳에서 켜고 끄기 위한 설정.

    True / False만 바꿔서 원하는 출력만 선택적으로 활성화할 수 있습니다.
    """

    # --- 1) Background Transition 진단 (기본 활성화) ---
    show_transition_observer: bool = True           # 전이 LLM 호출 결과, thinking 파라미터, 소요 시간 출력
    show_transition_prompts: bool = False           # 전이 판별 프롬프트 전문 출력 (show_transition_observer=True일 때 적용)
    show_transition_reasoning: bool = True          # 전이 판별 모델의 reasoning_content(사고 과정) 출력 (지원 시)
    show_transition_database_results: bool = True   # 턴 완료 후 DB 재조회로 전이 전/후 배경·마커 비교 출력

    # --- 2) 세션 초기 상태 그래프 ---
    show_narrative_background_graph: bool = False   # 세션에 복제된 Narrative Dynamic Background 그래프 출력
    show_character_background_graphs: bool = False  # 세션에 복제된 Character Dynamic Background 그래프 출력

    # --- 3) 전체 LLM 입출력 ---
    show_all_prompts: bool = False                  # 모든 LLM 호출(스토리/캐릭터/전이/요약)의 프롬프트 전문 출력
    show_all_raw_outputs: bool = False              # 모든 LLM 호출의 raw 출력 전문 출력

    # --- 4) 스토리/캐릭터 DB & 토큰 진단 ---
    show_turn_database_results: bool = False        # 턴별 DB 레코드 전체 재조회(턴/대사/기억/의견/캐릭터) 출력
    show_prompt_token_diagnostics: bool = False     # 다음 턴 프롬프트 토큰 수 및 압축 진단 출력

    # --- 5) 요약(Compaction) 데모 & 진단 ---
    enable_demo_summary_trigger: bool = True        # 데모 세션에서 요약이 트리거되도록 낮은 비율 적용
    show_demo_summary_config: bool = False          # 데모 요약 트리거/타깃 비율 안내 출력
    show_summary_observer: bool = False             # 요약 프롬프트, LLM 출력, DB 반영 실시간 출력
    show_summary_database_results: bool = False     # 요약 완료 후 DB 전/후 비교 출력
    show_character_memory_summary_preview: bool = False  # 미라 캐릭터 기억 요약 프롬프트 미리보기 출력


# ==============================================================================
# [출력 제어 센터] 아래 값들을 True / False로 바꿔 원하는 출력만 켜고 끄세요.
# ==============================================================================
OUTPUT_CONFIG = OutputConfig(
    # Background Transition 확인용
    show_transition_observer=True,
    show_transition_prompts=False,
    show_transition_reasoning=True,
    show_transition_database_results=True,
    # 초기 배경 그래프 확인용
    show_narrative_background_graph=False,
    show_character_background_graphs=False,
    # 전체 LLM 프롬프트 / Raw 출력 확인용
    show_all_prompts=False,
    show_all_raw_outputs=False,
    # 턴 DB 전체 레코드 / 토큰 진단 확인용
    show_turn_database_results=False,
    show_prompt_token_diagnostics=False,
    # 요약(Compaction) 진단 확인용
    enable_demo_summary_trigger=True,
    show_demo_summary_config=False,
    show_summary_observer=False,
    show_summary_database_results=False,
    show_character_memory_summary_preview=False,
)

# 데모에서 순차 실행할 사용자 입력 목록 (원하는 턴만 주석 처리/해제하여 조절 가능)
DEMO_USER_INPUTS: list[str] = [
    # [Turn 1] 배신 & 포위 -> harbor_investigation -> canal_betrayal,
    #          미라: harbor_cartographer -> betrayed_fugitive, 도윤: undercover_guard -> exposed_conspirator 전이 유도
    (
        "미라는 도윤이 밀수 조직과 한패이며 자신을 넘기려 했다는 사실을 방금 들었다. "
        "그때 지하 수로에서 무장한 선원들이 나타나고, 도윤은 미라에게 열쇠를 내놓으라며 "
        "그녀 앞을 막아선다. 미라는 한때 믿었던 동료의 배신과 맞닥뜨렸다."
    ),
    # [Turn 2] 전이된 새 배경(canal_betrayal / betrayed_fugitive / exposed_conspirator)이
    #          실제로 다음 턴에 반영되는지 + 아직 탈출 미완료 상태에서 stay가 유지되는지 확인
    (
        "미라는 품 안의 황동 열쇠를 움켜쥔 채 등불을 수로 물에 던져 시야를 가리고, "
        "안개 낀 비상 수로 입구 쪽으로 몸을 날려 도주를 시도한다. "
        "아직 포위망을 완전히 벗어나지는 못했고, 도윤과 선원들이 곧장 뒤를 쫓는다."
    ),
    # [Turn 3] (선택) 주석을 해제하면 엔딩 전이(ending_truth_exposed / truth_whistleblower / disgraced_traitor)까지 확인 가능
    # (
    #     "미라는 끝까지 황동 열쇠를 지켜낸 채 비상 수로로 포위망을 돌파해 탈출하는 데 성공한다. "
    #     "곧장 항구 왕실 경비 초소에 도착한 미라는 황동 열쇠와 밀수 증거를 내밀며 "
    #     "도윤과 밀수 조직의 결탁을 모두 폭로한다."
    # ),
]

def print_json_block(title: str, value: object) -> None:
    """Print a titled JSON value in a readable, Unicode-preserving format."""
    print(f"\n--- {title} ---")
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def print_database_record(
    engine: NarrativeEngine,
    model: type,
    record_id: int,
    description: str,
) -> None:
    """Read one database row and print its columns as a titled JSON object."""
    with engine.database.session() as session:
        record = session.get(model, record_id)
        if record is None:
            print(f"\n--- DB 조회 실패: {description} ---")
            print(f"테이블={model.__tablename__}, id={record_id}: 레코드를 찾지 못했습니다.")
            return

        row = {
            column.name: getattr(record, column.name)
            for column in model.__table__.columns
        }
        print_json_block(
            f"DB 저장 레코드: {description} "
            f"(table={model.__tablename__}, id={record_id})",
            row,
        )


async def stream_story_turn(
    engine: NarrativeEngine,
    session_narrative_id: int,
    user_input: str,
) -> tuple[int | None, float]:
    """Stream one turn through NarrativeEngine and report its completion time."""
    started_at = time.perf_counter()
    previous_event_at = started_at
    first_content_at: float | None = None
    turn_id: int | None = None
    content_index = 0

    print_json_block(
        "모델에 전달한 이야기 생성 입력",
        {
            "session_narrative_id": session_narrative_id,
            "user_input": user_input,
        },
    )

    async for event in engine.stream_story_creation(
        session_narrative_id,
        user_input,
    ):
        now = time.perf_counter()
        elapsed = now - started_at
        since_previous = now - previous_event_at
        previous_event_at = now

        if event.type == StreamQueueItemType.backdrop:
            if first_content_at is None:
                first_content_at = now
                print(
                    "[시간] 입력 시작 → 첫 스트리밍 결과: "
                    f"{first_content_at - started_at:.3f}초"
                )
            value = (
                event.content.model_dump(mode="json")
                if event.content is not None
                else None
            )
            bg_name = getattr(event.content, "background_name", None)
            bg_id = getattr(event.content, "background_id", None)
            print(
                f"\n[스트림 backdrop | background={bg_name}(id={bg_id}) | "
                f"입력 후 {elapsed:.3f}초 | 이전 이벤트 후 {since_previous:.3f}초]"
            )
            print(json.dumps(value, ensure_ascii=False, indent=2, default=str))

        elif event.type == StreamQueueItemType.content:
            content_index += 1
            if first_content_at is None:
                first_content_at = now
                print(
                    "[시간] 입력 시작 → 첫 스트리밍 결과: "
                    f"{first_content_at - started_at:.3f}초"
                )
            value = (
                event.content.model_dump(mode="json")
                if event.content is not None
                else None
            )
            kind = getattr(event.content, "kind", "알 수 없는 콘텐츠")
            if kind == "Dialogue":
                emotion = getattr(event.content, "emotion", None)
                emotion_suffix = f", emotion={emotion}" if emotion is not None else ""
                speaker_bg_id = getattr(event.content, "speaker_background_id", None)
                speaker_bg_name = getattr(event.content, "speaker_background_name", None)
                bg_suffix = (
                    f", bg={speaker_bg_name}(id={speaker_bg_id})"
                    if speaker_bg_id is not None
                    else ""
                )
                description = (
                    f"대사 #{content_index} "
                    f"(발화자={getattr(event.content, 'speaker_name', '미상')}, "
                    f"speaker_id={getattr(event.content, 'speaker_id', '미상')}"
                    f"{bg_suffix}{emotion_suffix})"
                )
            elif kind == "Narration":
                description = f"서술 #{content_index}"
            else:
                description = f"콘텐츠 #{content_index}"
            print(
                f"\n[스트림 content: {description} | 입력 후 {elapsed:.3f}초 | "
                f"이전 이벤트 후 {since_previous:.3f}초]"
            )
            print(json.dumps(value, ensure_ascii=False, indent=2, default=str))

        elif event.type == StreamQueueItemType.done:
            if event.content is not None:
                turn_id = event.content.id
                print_json_block(
                    f"스트림 done: 스토리와 캐릭터 상태 일괄 저장 완료 "
                    f"(SessionTurn id={turn_id}, 입력 후 {elapsed:.3f}초)",
                    event.content.model_dump(mode="json"),
                )
            else:
                print(
                    f"[스트림 done +{elapsed:.3f}초] "
                    "일괄 DB 반영 완료, content=None"
                )

        elif event.type == StreamQueueItemType.error_retry:
            print(
                f"[스트림 error_retry +{elapsed:.3f}초, "
                f"이전 이벤트 후 {since_previous:.3f}초] "
                "스토리 생성 응답 검증 실패로 재생성합니다."
            )

        elif event.type == StreamQueueItemType.error_fail:
            print(
                f"[스트림 error_fail +{elapsed:.3f}초, "
                f"이전 이벤트 후 {since_previous:.3f}초] "
                "작업 전체가 실패했습니다. 스토리와 캐릭터 상태는 DB에 반영되지 않았습니다."
            )

    finished_at = time.perf_counter()
    print(
        "[시간] 입력 시작 → 스토리 및 캐릭터 상태 일괄 반영 작업 완료: "
        f"{finished_at - started_at:.3f}초"
    )
    if first_content_at is None:
        print("[시간] 첫 스트리밍 결과를 받지 못했습니다.")
    return turn_id, finished_at - started_at


def print_database_results(
    engine: NarrativeEngine,
    session_narrative_id: int,
    turn_id: int,
    previous_opinions: dict[int, str],
) -> None:
    """Print the generated turn and character-update rows read back from DB."""
    turn = engine.get_session_turn(turn_id)
    session_narrative = engine.get_session_narrative(session_narrative_id)
    print(f"\n========== DB 재조회: 생성된 이야기 턴 id={turn_id} ==========")
    print_database_record(
        engine,
        SessionNarrative,
        session_narrative_id,
        "세션 이야기의 현재 설정 및 상황",
    )
    print_database_record(
        engine,
        SessionNarrativeBackground,
        session_narrative.background_id,
        "세션 이야기의 현재 활성 세계관 배경 (SessionNarrativeBackground)",
    )
    print_database_record(
        engine,
        SessionTurn,
        turn.id,
        "이번 요청으로 생성된 턴과 사용자 입력",
    )

    for dialogue in turn.session_dialogues:
        content_type = "대사" if dialogue.kind == DialogueType.Dialogue else "서술"
        print_database_record(
            engine,
            SessionDialogueModel,
            dialogue.id,
            f"생성 턴의 {content_type} (position={dialogue.position})",
        )

    memories = engine.list_session_character_memories_for_turn(turn.id)
    updated_character_ids = {memory.session_character_id for memory in memories}
    for memory in memories:
        print_database_record(
            engine,
            SessionCharacterMemory,
            memory.id,
            f"캐릭터 기억 (character_id={memory.session_character_id}, turn_id={turn.id})",
        )

    current_opinions = engine.list_session_character_opinions(
        session_narrative_id=session_narrative_id
    )
    changed_opinions = [
        opinion
        for opinion in current_opinions
        if opinion.from_character_id in updated_character_ids
    ]
    changed_opinion_count = 0
    for opinion in changed_opinions:
        if (
            opinion.id not in previous_opinions
            or previous_opinions[opinion.id] != opinion.opinion
        ):
            changed_opinion_count += 1
        print_database_record(
            engine,
            SessionCharacterOpinion,
            opinion.id,
            "캐릭터 간 의견 (from_character_id="
            f"{opinion.from_character_id}, to_character_id={opinion.to_character_id})",
        )

    for character_id in sorted(updated_character_ids):
        character = engine.get_session_character(character_id)
        print_database_record(
            engine,
            SessionCharacter,
            character.id,
            f"업데이트된 캐릭터 상태 ({character.name}, character_id={character.id})",
        )
        print_database_record(
            engine,
            SessionCharacterBackground,
            character.background_id,
            f"캐릭터의 현재 활성 배경 ({character.name}, SessionCharacterBackground)",
        )

    if not updated_character_ids:
        print("이번 턴의 캐릭터 기억 저장 결과가 없습니다.")
    else:
        accumulated_memories_by_character = {
            character_id: len(
                engine.list_session_character_memories_for_character(character_id)
            )
            for character_id in sorted(updated_character_ids)
        }
        print_json_block(
            "캐릭터 업데이트 DB 저장 요약",
            {
                "updated_character_count": len(updated_character_ids),
                "memory_rows_for_this_turn": len(memories),
                "accumulated_memory_counts_by_character_id": accumulated_memories_by_character,
                "new_or_changed_opinion_count": changed_opinion_count,
            },
        )


def make_token_counter(engine: NarrativeEngine):
    """Build a token counter backed by the running llama-server /tokenize endpoint."""
    return engine.local_model_service.make_token_counter()


def print_prompt_token_diagnostics(
    engine: NarrativeEngine,
    session_narrative_id: int,
    title: str = "다음 턴 프롬프트 토큰 크기 및 압축 진단",
) -> None:
    """Measure next-turn story and character-update prompt tokens via PromptBuilder helpers."""
    llm_service = engine.local_model_service.llm_service
    builder = llm_service.prompt_builder
    token_counter = make_token_counter(engine)
    n_ctx = engine.local_model_service.n_ctx
    story_max_output_tokens = engine.local_model_service.max_tokens
    character_max_output_tokens = min(
        engine.local_model_service.max_tokens,
        CHARACTER_UPDATE_MAX_TOKENS_CAP,
    )
    trigger_tokens = int(n_ctx * SUMMARY_TRIGGER_CONTEXT_RATIO)
    target_tokens = int(n_ctx * SUMMARY_TARGET_CONTEXT_RATIO)

    try:
        story_input = llm_service.load_story_prompt_input(session_narrative_id)
    except ResourceNotFoundError:
        print(f"\n--- 프롬프트 토큰 진단 실패: SessionNarrative id={session_narrative_id} 없음 ---")
        return

    current_story_cutoff_index = story_input.narrative.story_cutoff_index
    story_prompt_tokens = builder.count_story_prompt_tokens(
        story_input,
        token_counter,
    )
    story_projected_tokens = builder.estimate_story_projected_tokens(
        story_input,
        token_counter,
        n_ctx=n_ctx,
        max_output_tokens=story_max_output_tokens,
    )
    target_story_cutoff = builder.find_target_story_cutoff_index(
        story_input,
        token_counter,
        target_context_ratio=SUMMARY_TARGET_CONTEXT_RATIO,
        n_ctx=n_ctx,
        max_output_tokens=story_max_output_tokens,
    )

    character_reports = []
    for character in story_input.characters:
        update_input = llm_service.load_character_update_prompt_input(character.id)
        char_prompt_tokens = builder.count_character_update_prompt_tokens(
            update_input,
            token_counter,
        )
        char_projected_tokens = builder.estimate_character_update_projected_tokens(
            update_input,
            token_counter,
            n_ctx=n_ctx,
            max_output_tokens=character_max_output_tokens,
        )
        target_memory_cutoff = builder.find_target_character_memory_cutoff_index(
            update_input,
            token_counter,
            target_context_ratio=SUMMARY_TARGET_CONTEXT_RATIO,
            n_ctx=n_ctx,
            max_output_tokens=character_max_output_tokens,
        )
        character_reports.append(
            {
                "character_id": character.id,
                "name": character.name,
                "prompt_tokens": char_prompt_tokens,
                "projected_tokens": char_projected_tokens,
                "projected_ratio": round(char_projected_tokens / n_ctx, 4),
                "exceeds_trigger": char_projected_tokens >= trigger_tokens,
                "current_memory_cutoff_index": character.memory_cutoff_index,
                "target_memory_cutoff_index": target_memory_cutoff,
            }
        )

    print_json_block(
        title,
        {
            "n_ctx": n_ctx,
            "trigger_context_ratio": SUMMARY_TRIGGER_CONTEXT_RATIO,
            "trigger_tokens": trigger_tokens,
            "target_context_ratio": SUMMARY_TARGET_CONTEXT_RATIO,
            "target_tokens": target_tokens,
            "story_prompt": {
                "prompt_tokens": story_prompt_tokens,
                "projected_tokens": story_projected_tokens,
                "projected_ratio": round(story_projected_tokens / n_ctx, 4),
                "exceeds_trigger": story_projected_tokens >= trigger_tokens,
                "current_story_cutoff_index": current_story_cutoff_index,
                "target_story_cutoff_index": target_story_cutoff,
            },
            "character_update_prompts": character_reports,
        },
    )


def print_character_memory_summary_prompt_preview(
    engine: NarrativeEngine,
    session_character_id: int,
    target_turn_index: int,
    *,
    n_ctx_override: int | None = None,
    max_output_tokens: int | None = None,
    title: str = "캐릭터 기억 요약 프롬프트 미리보기",
) -> None:
    """Build and print a character memory summary prompt using the engine's DB and tokenizer."""
    llm_service = engine.local_model_service.llm_service
    token_counter = make_token_counter(engine)
    effective_n_ctx = (
        engine.local_model_service.n_ctx
        if n_ctx_override is None
        else n_ctx_override
    )
    effective_max_output = (
        min(engine.local_model_service.max_tokens, CHARACTER_UPDATE_MAX_TOKENS_CAP)
        if max_output_tokens is None
        else max_output_tokens
    )
    prompt = llm_service.create_character_memory_summary_prompt(
        session_character_id,
        target_turn_index=target_turn_index,
        token_counter=token_counter,
        n_ctx=effective_n_ctx,
        max_output_tokens=effective_max_output,
    )
    prompt_tokens = token_counter(prompt)
    print(
        f"\n========== [{title} | character_id={session_character_id} | "
        f"target_turn={target_turn_index} | {prompt_tokens} tokens / n_ctx={effective_n_ctx}] =========="
    )
    print(prompt)
    print("=" * 72)


def test_character_memory_summary_prompt(language: str = "ko") -> None:
    """Print assembled character memory summary prompts (normal & n_ctx-overflow) without loading a GGUF model."""
    pack = resolve_prompt_pack(language=language)
    builder = PromptBuilder(pack)

    sample_input = CharacterMemorySummaryInput(
        character_id=1,
        character_name="미라",
        background_description="항구에서 자란 지도 제작자. 사라진 항로를 추적하고 있다.",
        memory_cutoff_index=3,
        pre_cutoff_memory_summary=(
            "사흘째 꺼진 등대와 정체불명의 배 때문에 불안하던 차에 왕실 경비대원 도윤이 "
            "동행을 제안해 안도감을 느꼈고, 옛 북부 항로 문양이 새겨진 황동 열쇠를 발견하며 "
            "도윤을 든든한 동료로 신뢰하게 되었다."
        ),
        turn_pairs=(
            TurnMemoryPairInput(
                turn_index=0,
                event_summary="북쪽 선착장에 깃발 없는 배가 정박했고, 미라와 도윤이 합류해 등대 쪽을 함께 조사하기로 했다.",
                memory="사흘째 꺼진 등대 때문에 불안했는데, 왕실 경비대원인 도윤이 먼저 합류를 제안해 큰 안도감을 느꼈다.",
            ),
            TurnMemoryPairInput(
                turn_index=1,
                event_summary="미라가 등대 계단 아래에서 항로 문양이 새겨진 황동 열쇠를 발견해 챙겼고, 도윤이 그 문양을 확인했다.",
                memory="옛 항로 문양이 새겨진 황동 열쇠를 손에 쥐자 등대 아래 숨겨진 진실에 가까워진 기분이 들었다. 도윤도 수사에 진심인 듯 보였다.",
            ),
            TurnMemoryPairInput(
                turn_index=2,
                event_summary="미라가 황동 열쇠를 꺼내 보였고, 도윤은 입구의 젖은 발자국을 살핀 뒤 아래쪽 통로를 확인하자고 제안했다.",
                memory="도윤이 젖은 발자국과 밀물 시간까지 챙겨주어, 함께 밀수꾼의 흔적을 쫓는 든든한 동료라고 확신했다.",
            ),
            TurnMemoryPairInput(
                turn_index=3,
                event_summary="미라와 도윤이 등대 지하 계단으로 내려갔고, 지하 수로 너머에서 낯선 사람들의 목소리가 들렸다.",
                memory="어두운 지하 수로에서 낯선 목소리가 들려 등골이 서늘했지만, 도윤이 앞장서서 나를 보호하려 한다고 느껴 열쇠를 더 단단히 쥐었다.",
            ),
            TurnMemoryPairInput(
                turn_index=4,
                event_summary="수로 너머 선원들이 도윤의 이름을 부르며 열쇠 인계를 요구했고, 도윤이 미라 앞을 막아서며 열쇠를 내놓으라 했다.",
                memory="믿었던 도윤이 밀수 조직과 한패였다는 사실에 큰 배신감과 충격을 받았고, 이제 누구도 쉽게 믿어선 안 된다고 깨달았다.",
            ),
            TurnMemoryPairInput(
                turn_index=5,
                event_summary="미라가 안개 낀 비상 수로 쪽으로 몸을 던져 도주했고, 떨어뜨린 지도 조각 하나가 선원들의 손에 넘어갔다.",
                memory="간신히 빠져나왔지만 북부 항로 일부가 적힌 지도 조각을 잃어버려 불안하다. 열쇠를 지키며 도윤보다 먼저 지하 수로의 끝을 찾아야 한다.",
            ),
        ),
    )

    full_prompt = builder.build_character_memory_summary_prompt(
        sample_input,
        target_turn_index=5,
        token_counter=len,
        n_ctx=32768,
    )
    print(f"\n========== [CASE 1: 기본 (전체 턴 포함) | {len(full_prompt)} chars] ==========")
    print(full_prompt)

    tight_n_ctx = len(full_prompt) + builder.calculate_context_safety_margin(len(full_prompt)) - 10
    overflow_prompt = builder.build_character_memory_summary_prompt(
        sample_input,
        target_turn_index=5,
        token_counter=len,
        n_ctx=tight_n_ctx,
        max_output_tokens=0,
    )
    print(
        f"\n========== [CASE 2: N_CTX 초과 폴백 (기존 요약 + 최근 턴 최대 포함) | "
        f"{len(overflow_prompt)} chars / tight_n_ctx={tight_n_ctx}] =========="
    )
    print(overflow_prompt)
    print("=" * 72)


def format_raw_model_output(raw_text: str) -> tuple[str, bool]:
    """Pretty-print raw JSON text, returning ``(text, is_valid_json)``."""
    if not raw_text:
        return "(빈 응답)", False

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        return raw_text, False

    return json.dumps(parsed, ensure_ascii=False, indent=2), True


def _extract_schema_title(kwargs: dict) -> str:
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


def _extract_completion_text(response: object) -> str | None:
    """Extract assistant content from an OpenAI ChatCompletion or dict response."""
    if isinstance(response, dict):
        choices = response.get("choices") or []
        message = choices[0].get("message", {}) if choices else {}
        return str(message.get("content") or "")
    choices = getattr(response, "choices", None)
    if choices is not None:
        if not choices:
            return ""
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None) if message is not None else None
        return str(content or "")
    return None


def _extract_chunk_delta_content(chunk: object) -> str | None:
    """Extract delta content from an OpenAI ChatCompletionChunk or dict chunk."""
    if isinstance(chunk, dict):
        choices = chunk.get("choices") or []
        if not choices:
            return None
        return choices[0].get("delta", {}).get("content")
    choices = getattr(chunk, "choices", None) or []
    if not choices:
        return None
    delta = getattr(choices[0], "delta", None)
    return getattr(delta, "content", None) if delta is not None else None


def _extract_completion_reasoning(response: object) -> str | None:
    """Extract optional reasoning_content from an OpenAI ChatCompletion or dict response."""
    if isinstance(response, dict):
        choices = response.get("choices") or []
        message = choices[0].get("message", {}) if choices else {}
        reasoning = message.get("reasoning_content")
        return str(reasoning) if reasoning else None
    choices = getattr(response, "choices", None)
    if not choices:
        return None
    message = getattr(choices[0], "message", None)
    if message is None:
        return None
    reasoning = getattr(message, "reasoning_content", None)
    if not reasoning:
        model_extra = getattr(message, "model_extra", None)
        if isinstance(model_extra, dict):
            reasoning = model_extra.get("reasoning_content")
    return str(reasoning) if reasoning else None


def _identify_transition_target_label(prompt: str) -> str:
    """Identify whether a transition prompt targets the world or a specific character."""
    char_match = re.search(r"==(?:등장인물|Character)\s+([^\n=]+?)(?:\s+정보)?==", prompt)
    if char_match is not None:
        return f"등장인물 배경 ({char_match.group(1).strip()})"
    return "세계관 배경 (SessionNarrative)"


def attach_transition_observer(
    engine: NarrativeEngine,
    *,
    show_prompts: bool = False,
    show_reasoning: bool = True,
) -> None:
    """Log background transition LLM calls, thinking parameters, reasoning, and decisions."""
    completions = engine.local_model_service.client.chat.completions
    token_counter = make_token_counter(engine)
    original_create = completions.create
    transition_call_count = 0

    async def wrapped_create(*args, **kwargs):
        nonlocal transition_call_count
        schema_title = _extract_schema_title(kwargs)
        if schema_title != TRANSITION_SCHEMA_TITLE:
            return await original_create(*args, **kwargs)

        transition_call_count += 1
        current_call = transition_call_count

        messages = kwargs.get("messages")
        if messages is None and args:
            messages = args[0]
        prompt_text = "\n".join(
            message.get("content", "") for message in (messages or [])
        )
        target_label = _identify_transition_target_label(prompt_text)

        prompt_tokens = await asyncio.to_thread(token_counter, prompt_text)
        extra_body = kwargs.get("extra_body") or {}
        chat_kwargs = extra_body.get("chat_template_kwargs") or {}
        enable_thinking = chat_kwargs.get("enable_thinking", False)
        thinking_budget = extra_body.get("thinking_budget_tokens")
        temperature = kwargs.get("temperature")
        max_tokens = kwargs.get("max_tokens")

        if show_prompts:
            print(
                f"\n========== [배경 전이 프롬프트 #{current_call} | {target_label} | "
                f"{prompt_tokens} tokens | thinking={enable_thinking} "
                f"(budget={thinking_budget}) | temp={temperature}] =========="
            )
            print(prompt_text)
            print("=" * 72)

        started_at = time.perf_counter()
        response = await original_create(*args, **kwargs)
        elapsed = time.perf_counter() - started_at

        reasoning_text = _extract_completion_reasoning(response)
        raw_text = _extract_completion_text(response) or ""
        formatted_text, is_valid_json = format_raw_model_output(raw_text)
        output_tokens = (
            await asyncio.to_thread(token_counter, raw_text) if raw_text else 0
        )
        format_note = "" if is_valid_json else " | raw (invalid JSON)"

        print(
            f"\n========== [배경 전이 판별 #{current_call} | {target_label} | "
            f"prompt={prompt_tokens}t, out={output_tokens}t, max={max_tokens} | "
            f"thinking={enable_thinking}(budget={thinking_budget}), temp={temperature} | "
            f"{elapsed:.3f}초{format_note}] =========="
        )
        if show_reasoning and reasoning_text:
            print("[Thinking / Reasoning]")
            print(reasoning_text.strip())
            print("--- Decision JSON ---")
        print(formatted_text)
        print("=" * 72)

        return response

    completions.create = wrapped_create


def snapshot_background_state(
    engine: NarrativeEngine,
    session_narrative_id: int,
) -> dict[str, object]:
    """Capture active narrative and character backgrounds/markers before a turn."""
    narrative = engine.get_session_narrative(session_narrative_id)
    characters: dict[int, dict[str, object]] = {}
    for char_item in engine.list_session_characters(
        session_narrative_id=session_narrative_id
    ):
        char = engine.get_session_character(char_item.id)
        characters[char.id] = {
            "name": char.name,
            "background_id": char.background_id,
            "background_name": char.background.name,
            "current_emotion": char.current_emotion,
            "available_emotions": list(char.background.available_emotions),
        }
    return {
        "narrative": {
            "background_id": narrative.background_id,
            "background_name": narrative.background.name,
            "current_backdrop": narrative.current_backdrop,
            "available_backdrops": list(narrative.background.available_backdrops),
        },
        "characters": characters,
    }


def print_background_transition_results(
    engine: NarrativeEngine,
    session_narrative_id: int,
    turn_id: int,
    before_state: dict[str, object],
) -> None:
    """Compare pre/post-turn active backgrounds and verify pre-transition turn snapshots."""
    after_state = snapshot_background_state(engine, session_narrative_id)
    narrative = engine.get_session_narrative(session_narrative_id)
    turn = engine.get_session_turn(turn_id)

    before_nar = before_state["narrative"]
    after_nar = after_state["narrative"]
    next_nar_transitions = engine.list_session_narrative_background_transitions(
        session_narrative_id=session_narrative_id,
        from_background_id=narrative.background_id,
    )
    nar_bg_names = {
        bg.id: bg.name
        for bg in engine.list_session_narrative_backgrounds(
            session_narrative_id=session_narrative_id
        )
    }

    character_reports = []
    for char_id, after_char in sorted(after_state["characters"].items()):
        before_char = before_state["characters"].get(char_id, {})
        char_full = engine.get_session_character(char_id)
        next_char_transitions = engine.list_session_character_background_transitions(
            session_character_id=char_id,
            from_background_id=char_full.background_id,
        )
        char_bg_names = {
            bg.id: bg.name
            for bg in engine.list_session_character_backgrounds(
                session_character_id=char_id
            )
        }
        character_reports.append(
            {
                "character_id": char_id,
                "name": after_char["name"],
                "transitioned": before_char.get("background_id") != after_char["background_id"],
                "before_background": f"{before_char.get('background_name')}(id:{before_char.get('background_id')})",
                "after_background": f"{after_char['background_name']}(id:{after_char['background_id']})",
                "before_emotion": before_char.get("current_emotion"),
                "after_emotion": after_char["current_emotion"],
                "after_available_emotions": after_char["available_emotions"],
                "active_background_text": char_full.background.background,
                "next_possible_transitions": [
                    f"{char_bg_names.get(tr.to_background_id, '?')}(id:{tr.to_background_id})"
                    for tr in next_char_transitions
                ],
            }
        )

    print_json_block(
        f"Dynamic Background 전이 결과 (Turn index={turn.turn_index}, turn_id={turn.id})",
        {
            "turn_recorded_pre_transition_snapshot": {
                "turn_background": f"{turn.background_name}(id:{turn.background_id})",
                "turn_backdrop": turn.backdrop,
                "dialogue_speaker_backgrounds": [
                    {
                        "position": d.position,
                        "speaker_id": d.speaker_id,
                        "speaker_background": f"{d.speaker_background_name}(id:{d.speaker_background_id})",
                        "emotion": d.emotion,
                    }
                    for d in turn.session_dialogues
                    if d.kind == DialogueType.Dialogue
                ],
            },
            "narrative": {
                "transitioned": before_nar["background_id"] != after_nar["background_id"],
                "before_background": f"{before_nar['background_name']}(id:{before_nar['background_id']})",
                "after_background": f"{after_nar['background_name']}(id:{after_nar['background_id']})",
                "before_backdrop": before_nar["current_backdrop"],
                "after_backdrop": after_nar["current_backdrop"],
                "after_available_backdrops": after_nar["available_backdrops"],
                "active_background_text": narrative.background.background,
                "next_possible_transitions": [
                    f"{nar_bg_names.get(tr.to_background_id, '?')}(id:{tr.to_background_id})"
                    for tr in next_nar_transitions
                ],
            },
            "characters": character_reports,
        },
    )


def configure_debug_observers(
    engine: NarrativeEngine,
    config: OutputConfig,
) -> None:
    """OUTPUT_CONFIG 설정에 따라 실시간 LLM/요약/전이 옵저버를 일괄 연결합니다."""
    if config.show_all_prompts:
        attach_prompt_printer(engine)
    if config.show_all_raw_outputs:
        attach_raw_output_printer(engine)
    if config.show_transition_observer:
        attach_transition_observer(
            engine,
            show_prompts=config.show_transition_prompts,
            show_reasoning=config.show_transition_reasoning,
        )
    if config.enable_demo_summary_trigger:
        enable_demo_summary_trigger(engine)
    if config.show_summary_observer:
        attach_summary_observer(engine)
    if config.show_demo_summary_config:
        print_demo_summary_config()


def run_initial_session_outputs(
    engine: NarrativeEngine,
    session_narrative_id: int,
    config: OutputConfig,
) -> None:
    """OUTPUT_CONFIG 설정에 따라 세션 생성 직후 그래프 출력 함수들을 실행합니다."""
    if config.show_narrative_background_graph:
        print_session_narrative_background_graph(engine, session_narrative_id)
    if config.show_character_background_graphs:
        print_session_character_background_graphs(engine, session_narrative_id)


def run_post_turn_outputs(
    engine: NarrativeEngine,
    session_narrative_id: int,
    turn_id: int,
    *,
    previous_opinions: dict[int, str],
    before_background_state: dict[str, object],
    before_compaction_state: dict[str, object],
    preview_character_id: int,
    config: OutputConfig,
) -> None:
    """OUTPUT_CONFIG 설정에 따라 턴 완료 후 DB/전이/요약/토큰 진단 출력을 일괄 실행합니다."""
    if config.show_transition_database_results:
        print_background_transition_results(
            engine,
            session_narrative_id,
            turn_id,
            before_background_state,
        )
    if config.show_summary_database_results:
        print_summary_database_results(
            engine,
            session_narrative_id,
            before_compaction_state,
        )
    if config.show_turn_database_results:
        print_database_results(
            engine,
            session_narrative_id,
            turn_id,
            previous_opinions,
        )
    if config.show_prompt_token_diagnostics:
        print_prompt_token_diagnostics(engine, session_narrative_id)
    if config.show_character_memory_summary_preview:
        turn = engine.get_session_turn(turn_id)
        print_character_memory_summary_prompt_preview(
            engine,
            preview_character_id,
            target_turn_index=turn.turn_index,
        )


def attach_prompt_printer(engine: NarrativeEngine) -> None:
    """Wrap the local LLM call so every prompt sent to the model is printed."""
    completions = engine.local_model_service.client.chat.completions
    token_counter = make_token_counter(engine)
    original_create = completions.create
    call_count = 0

    async def wrapped_create(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        current_call = call_count
        messages = kwargs.get("messages")
        if messages is None and args:
            messages = args[0]

        schema_title = _extract_schema_title(kwargs)
        total_prompt_tokens = await asyncio.to_thread(
            lambda: sum(
                token_counter(message.get("content", ""))
                for message in (messages or [])
            )
        )

        print(
            f"\n========== [LLM 프롬프트 #{current_call} | {schema_title} | "
            f"{total_prompt_tokens} tokens] =========="
        )
        for message in messages or []:
            role = message.get("role", "unknown")
            content = message.get("content", "")
            print(f"[role={role}]\n{content}")
        print("=" * 64)

        return await original_create(*args, **kwargs)

    completions.create = wrapped_create


def attach_raw_output_printer(engine: NarrativeEngine) -> None:
    """Wrap the local LLM call so every raw model output is formatted and printed."""
    completions = engine.local_model_service.client.chat.completions
    token_counter = make_token_counter(engine)
    original_create = completions.create
    call_count = 0

    async def print_raw_output(
        call_index: int,
        schema_title: str,
        mode: str,
        raw_text: str,
    ) -> None:
        formatted_text, is_valid_json = format_raw_model_output(raw_text)
        output_tokens = (
            await asyncio.to_thread(token_counter, raw_text) if raw_text else 0
        )
        format_note = "" if is_valid_json else " | raw (invalid JSON)"
        print(
            f"\n========== [LLM Raw 출력 #{call_index} | {schema_title} | "
            f"{mode} | {output_tokens} tokens{format_note}] =========="
        )
        print(formatted_text)
        print("=" * 64)

    async def wrapped_create(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        current_call = call_count
        schema_title = _extract_schema_title(kwargs)

        response = await original_create(*args, **kwargs)

        raw_text = _extract_completion_text(response)
        if raw_text is not None:
            await print_raw_output(current_call, schema_title, "non-stream", raw_text)
            return response

        async def stream_wrapper():
            chunks: list[str] = []
            try:
                async for chunk in response:
                    content = _extract_chunk_delta_content(chunk)
                    if content is not None:
                        chunks.append(content)
                    yield chunk
            finally:
                await print_raw_output(
                    current_call,
                    schema_title,
                    "stream",
                    "".join(chunks),
                )

        return stream_wrapper()

    completions.create = wrapped_create


def enable_demo_summary_trigger(
    engine: NarrativeEngine,
    *,
    trigger_ratio: float = DEMO_SUMMARY_TRIGGER_RATIO,
    target_ratio: float = DEMO_SUMMARY_TARGET_RATIO,
) -> None:
    """Lower summary trigger/target ratios so the short demo session triggers compaction."""
    llm_service = engine.local_model_service.llm_service
    original_find_story_cutoff = llm_service.find_target_story_cutoff_index
    original_find_memory_cutoff = llm_service.find_target_character_memory_cutoff_index

    def wrapped_find_story_cutoff(
        session_narrative_id,
        n_ctx,
        token_counter,
        target_ratio_arg=target_ratio,
        trigger_ratio_arg=trigger_ratio,
        **kwargs,
    ):
        return original_find_story_cutoff(
            session_narrative_id,
            n_ctx,
            token_counter,
            target_ratio=target_ratio_arg,
            trigger_ratio=trigger_ratio_arg,
            **kwargs,
        )

    def wrapped_find_memory_cutoff(
        session_character_id,
        n_ctx,
        token_counter,
        target_ratio_arg=target_ratio,
        trigger_ratio_arg=trigger_ratio,
        **kwargs,
    ):
        return original_find_memory_cutoff(
            session_character_id,
            n_ctx,
            token_counter,
            target_ratio=target_ratio_arg,
            trigger_ratio=trigger_ratio_arg,
            **kwargs,
        )

    llm_service.find_target_story_cutoff_index = wrapped_find_story_cutoff
    llm_service.find_target_character_memory_cutoff_index = wrapped_find_memory_cutoff


def attach_summary_observer(engine: NarrativeEngine) -> None:
    """Log summary prompts, raw LLM outputs, and DB persistence results as summaries run."""
    completions = engine.local_model_service.client.chat.completions
    llm_service = engine.local_model_service.llm_service
    token_counter = make_token_counter(engine)

    original_create = completions.create
    original_push_story_summary = llm_service.push_story_summary_result
    original_push_memory_summary = llm_service.push_character_memory_summary_result
    summary_call_count = 0

    async def wrapped_create(*args, **kwargs):
        nonlocal summary_call_count
        schema_title = _extract_schema_title(kwargs)
        if schema_title not in SUMMARY_SCHEMA_TITLES:
            return await original_create(*args, **kwargs)

        summary_call_count += 1
        current_call = summary_call_count
        summary_label = (
            "스토리 요약"
            if schema_title == "StorySummaryResponse"
            else "캐릭터 기억 요약"
        )

        messages = kwargs.get("messages")
        if messages is None and args:
            messages = args[0]

        prompt_tokens = await asyncio.to_thread(
            lambda: sum(
                token_counter(message.get("content", ""))
                for message in (messages or [])
            )
        )
        print(
            f"\n========== [요약 프롬프트 #{current_call} | {summary_label} "
            f"({schema_title}) | {prompt_tokens} tokens] =========="
        )
        for message in messages or []:
            role = message.get("role", "unknown")
            content = message.get("content", "")
            print(f"[role={role}]\n{content}")
        print("=" * 72)

        started_at = time.perf_counter()
        response = await original_create(*args, **kwargs)
        elapsed = time.perf_counter() - started_at

        raw_text = _extract_completion_text(response)
        if raw_text is not None:
            formatted_text, is_valid_json = format_raw_model_output(raw_text)
            output_tokens = (
                await asyncio.to_thread(token_counter, raw_text) if raw_text else 0
            )
            char_len_note = ""
            if is_valid_json:
                parsed = json.loads(raw_text)
                if isinstance(parsed, dict) and isinstance(parsed.get("new_summary"), str):
                    char_len_note = f" | new_summary={len(parsed['new_summary'])} chars"
            format_note = "" if is_valid_json else " | raw (invalid JSON)"
            print(
                f"\n========== [요약 LLM 생성 값 #{current_call} | {summary_label} "
                f"({schema_title}) | {output_tokens} tokens{char_len_note} | "
                f"{elapsed:.3f}초{format_note}] =========="
            )
            print(formatted_text)
            print("=" * 72)

        return response

    def wrapped_push_story_summary(
        session_narrative_id: int,
        story_cutoff_index: int,
        summary_result,
    ):
        persisted = original_push_story_summary(
            session_narrative_id,
            story_cutoff_index,
            summary_result,
        )
        print_json_block(
            f"스토리 요약 검증 통과 및 DB 저장 완료 "
            f"(SessionNarrative id={session_narrative_id})",
            {
                "session_narrative_id": persisted.id,
                "story_cutoff_index": persisted.story_cutoff_index,
                "summary_length": len(persisted.pre_cutoff_story_summary or ""),
                "pre_cutoff_story_summary": persisted.pre_cutoff_story_summary,
            },
        )
        return persisted

    def wrapped_push_memory_summary(
        character_id: int,
        memory_cutoff_index: int,
        summary_result,
    ):
        persisted = original_push_memory_summary(
            character_id,
            memory_cutoff_index,
            summary_result,
        )
        print_json_block(
            f"캐릭터 기억 요약 검증 통과 및 DB 저장 완료 "
            f"(SessionCharacter id={character_id}, name={persisted.name})",
            {
                "character_id": persisted.id,
                "character_name": persisted.name,
                "memory_cutoff_index": persisted.memory_cutoff_index,
                "summary_length": len(persisted.pre_cutoff_memory_summary or ""),
                "pre_cutoff_memory_summary": persisted.pre_cutoff_memory_summary,
            },
        )
        return persisted

    completions.create = wrapped_create
    llm_service.push_story_summary_result = wrapped_push_story_summary
    llm_service.push_character_memory_summary_result = wrapped_push_memory_summary


def snapshot_compaction_state(
    engine: NarrativeEngine,
    session_narrative_id: int,
) -> dict[str, object]:
    """Capture current story/character cutoff indices and pre-cutoff summaries from DB."""
    narrative = engine.get_session_narrative(session_narrative_id)
    characters = {}
    for char_item in engine.list_session_characters(
        session_narrative_id=session_narrative_id
    ):
        character = engine.get_session_character(char_item.id)
        characters[character.id] = {
            "name": character.name,
            "memory_cutoff_index": character.memory_cutoff_index,
            "pre_cutoff_memory_summary": character.pre_cutoff_memory_summary,
        }
    return {
        "story_cutoff_index": narrative.story_cutoff_index,
        "pre_cutoff_story_summary": narrative.pre_cutoff_story_summary,
        "characters": characters,
    }


def print_summary_database_results(
    engine: NarrativeEngine,
    session_narrative_id: int,
    before_state: dict[str, object],
) -> None:
    """Re-query DB after summary tasks finish and print before/after summary records."""
    after_state = snapshot_compaction_state(engine, session_narrative_id)
    before_characters = before_state["characters"]
    after_characters = after_state["characters"]

    story_changed = (
        before_state["story_cutoff_index"] != after_state["story_cutoff_index"]
        or before_state["pre_cutoff_story_summary"] != after_state["pre_cutoff_story_summary"]
    )

    character_diffs = []
    for char_id, after_char in sorted(after_characters.items()):
        before_char = before_characters.get(char_id, {})
        changed = (
            before_char.get("memory_cutoff_index") != after_char["memory_cutoff_index"]
            or before_char.get("pre_cutoff_memory_summary")
            != after_char["pre_cutoff_memory_summary"]
        )
        character_diffs.append(
            {
                "character_id": char_id,
                "name": after_char["name"],
                "updated": changed,
                "before_memory_cutoff_index": before_char.get("memory_cutoff_index"),
                "after_memory_cutoff_index": after_char["memory_cutoff_index"],
                "before_summary": before_char.get("pre_cutoff_memory_summary"),
                "after_summary": after_char["pre_cutoff_memory_summary"],
                "after_summary_length": len(after_char["pre_cutoff_memory_summary"] or ""),
            }
        )

    print("\n========== DB 재조회: 요약 전/후 비교 및 저장 결과 ==========")
    print_json_block(
        "스토리 요약 DB 반영 비교",
        {
            "session_narrative_id": session_narrative_id,
            "updated": story_changed,
            "before_story_cutoff_index": before_state["story_cutoff_index"],
            "after_story_cutoff_index": after_state["story_cutoff_index"],
            "before_summary": before_state["pre_cutoff_story_summary"],
            "after_summary": after_state["pre_cutoff_story_summary"],
            "after_summary_length": len(after_state["pre_cutoff_story_summary"] or ""),
        },
    )
    print_database_record(
        engine,
        SessionNarrative,
        session_narrative_id,
        "요약 반영 후 SessionNarrative 레코드",
    )

    print_json_block("캐릭터 기억 요약 DB 반영 비교", character_diffs)
    for diff in character_diffs:
        print_database_record(
            engine,
            SessionCharacter,
            diff["character_id"],
            f"요약 반영 후 SessionCharacter 레코드 ({diff['name']})",
        )


def print_demo_summary_config() -> None:
    """Print the default and demo summary trigger/target context ratios."""
    print_json_block(
        "요약 데모 설정 안내",
        {
            "default_trigger_ratio": SUMMARY_TRIGGER_CONTEXT_RATIO,
            "default_target_ratio": SUMMARY_TARGET_CONTEXT_RATIO,
            "demo_trigger_ratio": DEMO_SUMMARY_TRIGGER_RATIO,
            "demo_target_ratio": DEMO_SUMMARY_TARGET_RATIO,
            "note": (
                "짧은 5턴 데모 세션에서도 스토리/캐릭터 기억 요약이 실제로 실행되도록 "
                "트리거·타깃 비율을 낮춰 적용했습니다."
            ),
        },
    )


def print_session_narrative_background_graph(
    engine: NarrativeEngine,
    session_narrative_id: int,
) -> None:
    """Print the narrative dynamic background graph cloned into the session."""
    story = engine.get_session_narrative(session_narrative_id)
    print_json_block(
        "세션에 복제된 Dynamic Background 상태 그래프",
        {
            "active_background_id": story.background_id,
            "active_background": story.background.background,
            "backgrounds": [
                bg.model_dump(mode="json")
                for bg in engine.list_session_narrative_backgrounds(
                    session_narrative_id=story.id
                )
            ],
            "transitions": [
                tr.model_dump(mode="json")
                for tr in engine.list_session_narrative_background_transitions(
                    session_narrative_id=story.id
                )
            ],
        },
    )


def print_session_character_background_graphs(
    engine: NarrativeEngine,
    session_narrative_id: int,
) -> None:
    """Print the character dynamic background graphs cloned into the session."""
    characters = engine.list_session_characters(
        session_narrative_id=session_narrative_id
    )
    print_json_block(
        "세션에 복제된 캐릭터 Dynamic Background 상태 그래프",
        [
            {
                "character_id": char.id,
                "name": char.name,
                "active_background_id": char.background_id,
                "active_background": char.background.background,
                "backgrounds": [
                    bg.model_dump(mode="json")
                    for bg in engine.list_session_character_backgrounds(
                        session_character_id=char.id
                    )
                ],
                "transitions": [
                    tr.model_dump(mode="json")
                    for tr in engine.list_session_character_background_transitions(
                        session_character_id=char.id
                    )
                ],
            }
            for char in characters
        ],
    )


async def main(
    repo_id: str = MODEL_REPO_ID,
    model_filename: str = MODEL_FILENAME,
    model_revision: str = MODEL_REVISION,
    output_config: OutputConfig = OUTPUT_CONFIG,
) -> None:
    # An in-memory database keeps this diagnostic example repeatable.
    async with NarrativeEngine(
        ":memory:",
        repo_id=repo_id,
        model_filename=model_filename,
        model_revision=model_revision,
        language="ko",
    ) as engine:
        await engine.initialize()

        # 모든 실시간 출력 옵저버(프롬프트/raw/전이/요약)는 상단 OUTPUT_CONFIG에서 일괄 제어
        configure_debug_observers(engine, output_config)

        template = engine.create_template_narrative(
            name="안개 낀 항구의 비밀",
            initial_situation=(
                "등대의 불빛이 사흘째 꺼져 있고, 항구에 정체불명의 배가 들어왔다. "
                "미라는 도윤이 밀수 조직의 거래를 막으려 한다고 믿고 함께 움직인다."
            ),
        )
        background_graph = (
            TemplateNarrativeBackgroundGraphSpec.builder()
            .add_background(
                "harbor_investigation",
                (
                    "마법이 사라져가는 왕국의 북쪽 항구 도시. "
                    "도시에는 오래된 등대와 봉인된 지하 수로가 있으며, "
                    "사흘 전 등대 불빛이 꺼진 뒤 항구에 정체불명의 밀수 조직이 암약하고 있다."
                ),
                available_backdrops=[
                    "harbor_pier_fog",
                    "lighthouse_steps",
                    "lighthouse_entrance",
                    "underground_canal",
                    "canal_ambush",
                ],
                is_initial=True,
            )
            .add_background(
                "canal_betrayal",
                (
                    "왕실 경비대원 도윤이 밀수 조직과 결탁해 있었음이 드러났다. "
                    "등대 아래 봉인된 지하 수로는 이제 밀수 조직의 비밀 접선 거점이자 "
                    "무장한 선원들이 포위한 막다른 전장으로 변모했다."
                ),
                available_backdrops=[
                    "underground_canal",
                    "canal_ambush",
                ],
            )
            .add_background(
                "ending_truth_exposed",
                (
                    "미라가 황동 열쇠와 밀수 증거를 지켜낸 채 비상 수로로 탈출하는 데 성공했다. "
                    "도윤과 밀수 조직의 결탁이 왕실에 폭로되고, 등대의 불빛이 다시 켜지며 "
                    "북쪽 항구 도시에 서서히 질서가 돌아오기 시작한다."
                ),
                available_backdrops=["harbor_pier_fog", "lighthouse_entrance"],
            )
            .add_background(
                "ending_smuggler_shadow",
                (
                    "황동 열쇠가 도윤과 밀수 조직의 손에 넘어가 지하 수로의 봉인이 완전히 열렸다. "
                    "등대는 끝내 꺼진 채로 남고, 북쪽 항구 도시는 밀수 조직과 부패한 경비대의 "
                    "그림자 아래 완전히 잠식된다."
                ),
                available_backdrops=["harbor_pier_fog", "underground_canal"],
            )
            .add_transition(
                "harbor_investigation",
                "canal_betrayal",
                (
                    "도윤이 밀수 조직과 한패라는 사실이 드러나고, "
                    "지하 수로에서 무장한 선원들과 함께 미라를 포위해 황동 열쇠를 요구할 때"
                ),
            )
            .add_transition(
                "canal_betrayal",
                "ending_truth_exposed",
                (
                    "미라가 황동 열쇠를 끝까지 지켜내며 지하 수로의 포위망을 돌파해 탈출하고 "
                    "밀수 거래의 진실을 외부에 알릴 때"
                ),
            )
            .add_transition(
                "canal_betrayal",
                "ending_smuggler_shadow",
                (
                    "미라가 황동 열쇠를 도윤과 밀수 조직에게 빼앗기거나 "
                    "지하 수로 포위망에서 붙잡혀 탈출에 실패할 때"
                ),
            )
            .build()
        )
        engine.create_template_narrative_background_graph(
            template.id,
            graph=background_graph,
        )
        mira_template = engine.create_template_character(
            template_narrative_id=template.id,
            name="미라",
            initial_status="등대 아래에서 젖은 발자국과 낡은 황동 열쇠를 발견했다.",
        )
        engine.create_template_character_background_graph(
            mira_template.id,
            graph=(
                TemplateCharacterBackgroundGraphSpec.builder()
                .add_background(
                    "harbor_cartographer",
                    (
                        "항구에서 자란 지도 제작자. 사라진 항로를 추적하고 있으며, "
                        "왕실 경비대원 도윤을 밀수 사건을 함께 풀 믿음직한 동료로 여기고 있다."
                    ),
                    available_emotions=[
                        "neutral",
                        "anxious",
                        "curious",
                        "shocked",
                        "angry",
                        "determined",
                    ],
                    is_initial=True,
                )
                .add_background(
                    "betrayed_fugitive",
                    (
                        "믿었던 도윤이 밀수 조직과 한패였음을 목격한 뒤 홀로 진실을 쫓게 된 지도 제작자. "
                        "황동 열쇠를 지켜내며 지하 수로의 포위망을 뚫어야 한다는 절박한 각오로 움직인다."
                    ),
                    available_emotions=["anxious", "shocked", "angry", "determined"],
                )
                .add_background(
                    "truth_whistleblower",
                    (
                        "지하 수로의 포위망을 뚫고 황동 열쇠와 밀수 증거를 외부에 폭로한 항구의 증인. "
                        "꺼져 있던 등대의 불빛을 되살리고 항구의 진실을 세상에 알린다."
                    ),
                    available_emotions=["neutral", "determined"],
                )
                .add_transition(
                    "harbor_cartographer",
                    "betrayed_fugitive",
                    "도윤이 밀수 조직과 결탁해 있다는 사실을 알고 지하 수로에서 배신당했을 때",
                )
                .add_transition(
                    "betrayed_fugitive",
                    "truth_whistleblower",
                    "황동 열쇠를 지켜낸 채 비상 수로로 탈출해 밀수 조직의 음모를 왕실에 알렸을 때",
                )
                .build()
            ),
        )
        doyoon_template = engine.create_template_character(
            template_narrative_id=template.id,
            name="도윤",
            initial_status=(
                "정체불명의 배를 감시 중이다. 미라가 자신을 믿고 있다는 사실을 이용해 "
                "그녀가 찾은 황동 열쇠를 손에 넣으려 한다."
            ),
        )
        engine.create_template_character_background_graph(
            doyoon_template.id,
            graph=(
                TemplateCharacterBackgroundGraphSpec.builder()
                .add_background(
                    "undercover_guard",
                    (
                        "왕실에서 파견된 경비대원. 겉으로는 항구의 밀수 조직을 조사하지만, "
                        "실은 조직과 거래해 왕실의 추적을 피하고 있다."
                    ),
                    available_emotions=[
                        "calm",
                        "watchful",
                        "cold",
                        "threatening",
                        "smirk",
                    ],
                    is_initial=True,
                )
                .add_background(
                    "exposed_conspirator",
                    (
                        "가면을 벗어 던지고 밀수 조직의 공모자 본색을 드러낸 부패 경비대원. "
                        "자신의 죄가 드러나기 전에 미라에게서 황동 열쇠를 빼앗고 입을 막으려 한다."
                    ),
                    available_emotions=["cold", "threatening", "smirk"],
                )
                .add_background(
                    "disgraced_traitor",
                    (
                        "미라의 탈출로 밀수 조직과의 결탁이 왕실에 폭로되어 지명수배된 전직 경비대원."
                    ),
                    available_emotions=["cold", "watchful"],
                )
                .add_transition(
                    "undercover_guard",
                    "exposed_conspirator",
                    "지하 수로에서 밀수 조직 선원들과 합류하며 미라 앞에서 정체를 드러냈을 때",
                )
                .add_transition(
                    "exposed_conspirator",
                    "disgraced_traitor",
                    "미라를 놓치고 밀수 조직과의 거래 증거가 왕실에 넘어가 정체가 탄로 났을 때",
                )
                .build()
            ),
        )

        story = engine.create_session_narrative(
            template.id,
            user_note=(
                "누아르 스릴러 분위기를 유지하고, 인물들의 대사는 짧고 긴장감 있게 작성하라. "
                "항구의 안개와 파도 소리 같은 감각적 묘사를 적절히 활용하라."
            ),
            current_backdrop="underground_canal",
        )
        mira, doyoon = engine.list_session_characters(
            session_narrative_id=story.id
        )
        run_initial_session_outputs(engine, story.id, output_config)
        engine.update_session_character(mira.id, current_emotion="anxious")
        engine.update_session_character(doyoon.id, current_emotion="watchful")
        engine.create_session_character_opinion(
            session_narrative_id=story.id,
            from_character_id=mira.id,
            to_character_id=doyoon.id,
            opinion="경계심이 강해도 약속은 지키는 사람이라고 믿으며, 등을 맡길 수 있다고 생각한다.",
        )
        engine.create_session_character_opinion(
            session_narrative_id=story.id,
            from_character_id=doyoon.id,
            to_character_id=mira.id,
            opinion="항구의 사정을 잘 알지만 위험을 무릅쓰는 성격이라고 본다.",
        )

        # Seed 4 prior turns (turn_index 0-3). Turn 0 is compacted behind
        # cutoff_index = 1 via pre_cutoff_*_summary, while in character-update
        # prompts turn 1 becomes an event_summary entry and turns 2-3 remain
        # verbatim (RECENT_FULL_TURNS_COUNT = 2).
        prior_turns_data = [
            {
                "user_input": "항구 선착장에서 정체불명의 배를 발견하고 도윤과 합류한다.",
                "backdrop": "harbor_pier_fog",
                "event_summary": (
                    "북쪽 선착장에 깃발 없는 배가 정박했고, 미라와 도윤이 합류해 "
                    "불빛이 꺼진 등대 쪽을 함께 조사하기로 했다."
                ),
                "dialogues": [
                    SessionDialogue(
                        content="짙은 안개 너머 북쪽 선착장에 깃발 없는 검은 배가 소리 없이 닻을 내렸다.",
                        position=0,
                        kind=DialogueType.Narration,
                    ),
                    SessionDialogue(
                        content="미라 씨, 혼자 움직이긴 위험합니다. 등대 쪽부터 같이 확인하죠.",
                        position=1,
                        kind=DialogueType.Dialogue,
                        speaker_id=doyoon.id,
                        emotion="calm",
                    ),
                    SessionDialogue(
                        content="마침 잘 왔어. 등대 불빛이 꺼진 시점이랑 저 배가 들어온 시점이 겹쳐.",
                        position=2,
                        kind=DialogueType.Dialogue,
                        speaker_id=mira.id,
                        emotion="anxious",
                    ),
                ],
                "mira_memory": (
                    "사흘째 꺼진 등대 때문에 불안했는데, 왕실 경비대원인 도윤이 먼저 합류를 제안해 "
                    "큰 안도감을 느꼈다. 혼자 감당하기 버거운 밀수 사건을 믿음직한 동료와 함께 풀 수 있을 거라 믿었다."
                ),
                "doyoon_memory": (
                    "미라가 북쪽 선착장의 밀수선을 눈치챈 것을 확인했다. 그녀가 혼자 돌아다니며 거래를 "
                    "방해하지 못하도록 동행을 자청해 가까이에서 감시하기로 마음먹었다."
                ),
            },
            {
                "user_input": "등대 주변을 수색하다가 낡은 황동 열쇠를 주워 챙긴다.",
                "backdrop": "lighthouse_steps",
                "event_summary": (
                    "미라가 등대 계단 아래에서 항로 문양이 새겨진 황동 열쇠를 발견해 챙겼고, "
                    "도윤이 그 문양을 확인했다."
                ),
                "dialogues": [
                    SessionDialogue(
                        content="미라는 등대 돌계단 틈새에서 바닷물에 녹슨 황동 열쇠를 집어 들었다.",
                        position=0,
                        kind=DialogueType.Narration,
                    ),
                    SessionDialogue(
                        content="이 문양... 옛 북부 항로 지도에만 쓰이던 표식이야.",
                        position=1,
                        kind=DialogueType.Dialogue,
                        speaker_id=mira.id,
                        emotion="curious",
                    ),
                    SessionDialogue(
                        content="쉽게 볼 수 없는 물건이군요. 잃어버리지 않게 잘 챙겨 두시죠.",
                        position=2,
                        kind=DialogueType.Dialogue,
                        speaker_id=doyoon.id,
                        emotion="watchful",
                    ),
                ],
                "mira_memory": (
                    "옛 항로 문양이 새겨진 황동 열쇠를 손에 쥐자 등대 아래 숨겨진 진실에 가까워진 기분이 들었다. "
                    "도윤이 열쇠 문양을 유심히 살필 때도 그저 수사에 진심인 경비대원이라고만 여겼다."
                ),
                "doyoon_memory": (
                    "미라가 주운 황동 열쇠가 밀수 조직이 찾던 지하 수로 봉인 열쇠임을 단번에 알아봤다. "
                    "당장 빼앗으면 의심을 살 테니, 등대 안쪽으로 유인한 뒤 회수할 기회를 노려야겠다고 계산했다."
                ),
            },
            {
                "user_input": "등대 입구에서 젖은 발자국을 발견하고 문을 열 방법을 의논한다.",
                "backdrop": "lighthouse_entrance",
                "event_summary": (
                    "미라가 등대 문에 맞을 황동 열쇠를 꺼내 보였고, 도윤은 입구의 젖은 발자국을 살핀 뒤 "
                    "밀물이 차기 전에 아래쪽 통로를 확인하자고 제안했다."
                ),
                "dialogues": [
                    SessionDialogue(
                        content="이 열쇠가 등대 문에 맞을지도 몰라.",
                        position=0,
                        kind=DialogueType.Dialogue,
                        speaker_id=mira.id,
                        emotion="curious",
                    ),
                    SessionDialogue(
                        content="도윤은 등대 입구의 젖은 발자국을 살폈다.",
                        position=1,
                        kind=DialogueType.Narration,
                    ),
                    SessionDialogue(
                        content="방금 누군가 안으로 들어간 흔적입니다. 밀물이 차기 전에 아래 통로부터 내려가죠.",
                        position=2,
                        kind=DialogueType.Dialogue,
                        speaker_id=doyoon.id,
                        emotion="calm",
                    ),
                ],
                "mira_memory": (
                    "등대 앞에서 황동 열쇠 이야기를 꺼냈을 때 도윤이 젖은 발자국을 꼼꼼히 살피고 "
                    "밀물 시간까지 챙겨주어, 함께 밀수꾼의 흔적을 쫓는 든든한 동료라고 확신했다."
                ),
                "doyoon_memory": (
                    "미라가 순순히 황동 열쇠를 꺼내 보여준 덕에 위치를 정확히 파악했다. "
                    "젖은 발자국을 살피는 척하며 지하 수로의 선원들에게 보낼 신호 시점을 계산했다."
                ),
            },
            {
                "user_input": "등대 지하 계단으로 내려가자 수로 너머에서 낯선 속삭임이 들려온다.",
                "backdrop": "underground_canal",
                "event_summary": (
                    "미라와 도윤이 등대 지하 계단으로 내려갔고, 지하 수로 너머에서 낯선 사람들의 목소리가 들렸다. "
                    "도윤은 미라에게 자기 뒤에 있으라고 말했다."
                ),
                "dialogues": [
                    SessionDialogue(
                        content="등대 문을 열고 습한 지하 계단을 내려가자, 어두운 수로 너머에서 낮은 목소리와 노 젓는 소리가 울렸다.",
                        position=0,
                        kind=DialogueType.Narration,
                    ),
                    SessionDialogue(
                        content="도윤, 저기 아래에 이미 누군가 와 있어.",
                        position=1,
                        kind=DialogueType.Dialogue,
                        speaker_id=mira.id,
                        emotion="anxious",
                    ),
                    SessionDialogue(
                        content="목소리 낮추고 내 뒤에 서세요. 곧 정체가 드러날 겁니다.",
                        position=2,
                        kind=DialogueType.Dialogue,
                        speaker_id=doyoon.id,
                        emotion="watchful",
                    ),
                ],
                "mira_memory": (
                    "어두운 지하 수로에서 낯선 목소리가 들려 등골이 서늘했지만, 도윤이 앞장서서 나를 "
                    "보호하려 한다고 느껴 두려움을 억누른 채 품 안의 열쇠를 더 단단히 쥐었다."
                ),
                "doyoon_memory": (
                    "수로 너머 선원들이 약속한 시간에 맞춰 도착했음을 확인했다. 미라는 여전히 나를 "
                    "지켜주는 동료로 믿고 있으니, 이제 막다른 길에서 가면을 벗고 열쇠만 회수하면 거래가 끝난다고 생각했다."
                ),
            },
        ]

        for turn_data in prior_turns_data:
            prior_turn = engine.create_session_turn(
                session_narrative_id=story.id,
                user_input=turn_data["user_input"],
                session_dialogues=turn_data["dialogues"],
                event_summary=turn_data["event_summary"],
                backdrop=turn_data["backdrop"],
            )
            engine.create_session_character_memory(
                session_character_id=mira.id,
                session_turn_id=prior_turn.id,
                memory=turn_data["mira_memory"],
            )
            engine.create_session_character_memory(
                session_character_id=doyoon.id,
                session_turn_id=prior_turn.id,
                memory=turn_data["doyoon_memory"],
            )

        engine.update_session_narrative_story_compaction(
            story.id,
            story_cutoff_index=1,
            pre_cutoff_story_summary=(
                "짙은 안개 속 북쪽 선착장에 깃발 없는 검은 배가 정박하자, 미라는 등대 불빛이 "
                "꺼진 시점과 배의 입항이 겹친다고 의심했다. 이때 도윤이 혼자 움직이면 위험하다며 "
                "합류를 제안했고, 두 사람은 함께 등대 쪽을 조사하기로 했다."
            ),
        )
        engine.update_session_character_memory_compaction(
            mira.id,
            memory_cutoff_index=1,
            pre_cutoff_memory_summary=(
                "사흘째 꺼진 등대와 정체불명의 배 때문에 불안하던 차에 왕실 경비대원 도윤이 "
                "먼저 동행을 제안해 큰 안도감을 느꼈으며, 그를 믿고 밀수 사건을 함께 해결할 "
                "동료로 여기게 되었다."
            ),
        )
        engine.update_session_character_memory_compaction(
            doyoon.id,
            memory_cutoff_index=1,
            pre_cutoff_memory_summary=(
                "미라가 북쪽 선착장의 밀수선을 눈치챈 것을 확인하고, 그녀가 혼자 움직여 "
                "거래를 방해하지 못하도록 동행을 자청해 가까이에서 감시하기로 마음먹었다."
            ),
        )

        for demo_idx, user_input in enumerate(DEMO_USER_INPUTS, start=1):
            print(f"\n==================== [데모 턴 #{demo_idx} 시작] ====================")
            previous_opinions = {
                opinion.id: opinion.opinion
                for opinion in engine.list_session_character_opinions(
                    session_narrative_id=story.id
                )
            }
            before_background_state = snapshot_background_state(engine, story.id)
            before_compaction_state = snapshot_compaction_state(engine, story.id)

            turn_id, total_seconds = await stream_story_turn(
                engine,
                story.id,
                user_input,
            )
            if turn_id is None:
                print("\nDB 저장 결과: 생성된 이야기가 없어 확인할 SessionTurn이 없습니다.")
                return

            print("\n========== 백그라운드 요약 태스크 실행 (완료 대기 중...) ==========")
            summary_wait_started = time.perf_counter()
            await engine.local_model_service.join_task_queue()
            summary_seconds = time.perf_counter() - summary_wait_started
            print(f"[시간] 백그라운드 요약 태스크 완료 대기: {summary_seconds:.3f}초")

            run_post_turn_outputs(
                engine,
                story.id,
                turn_id,
                previous_opinions=previous_opinions,
                before_background_state=before_background_state,
                before_compaction_state=before_compaction_state,
                preview_character_id=mira.id,
                config=output_config,
            )
            print(
                f"\n[데모 턴 #{demo_idx} 처리 시간] 입력 시작 → 스토리·캐릭터·배경 전이 완료: "
                f"{total_seconds:.3f}초 | 백그라운드 요약 대기: {summary_seconds:.3f}초"
            )


if __name__ == "__main__":
    if "--test-memory-summary" in sys.argv:
        test_character_memory_summary_prompt(language="ko")
    else:
        asyncio.run(main())
