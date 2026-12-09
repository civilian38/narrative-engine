"""Run one local-model story turn and report streaming and persistence timings."""

import asyncio
import json
import time

from narrative_engine.domain.models import (
    DialogueType,
    SessionCharacter,
    SessionCharacterMemory,
    SessionCharacterOpinion,
    SessionDialogue,
    SessionDialogue as SessionDialogueModel,
    SessionNarrative,
    SessionTurn,
)
from narrative_engine.services.local_model_service import (
    StreamQueueItemType,
)
from narrative_engine.engine import NarrativeEngine

MODEL_REPO_ID = "unsloth/gemma-4-E4B-it-GGUF"
MODEL_FILENAME = "gemma-4-E4B-it-Q8_0.gguf"
MODEL_REVISION = "main"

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

        if event.type == StreamQueueItemType.content:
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
                description = (
                    f"대사 #{content_index} "
                    f"(발화자={getattr(event.content, 'speaker_name', '미상')}, "
                    f"speaker_id={getattr(event.content, 'speaker_id', '미상')})"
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
    print(f"\n========== DB 재조회: 생성된 이야기 턴 id={turn_id} ==========")
    print_database_record(
        engine,
        SessionNarrative,
        session_narrative_id,
        "세션 이야기의 현재 설정 및 상황",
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


def attach_prompt_printer(engine: NarrativeEngine) -> None:
    """Wrap the local LLM call so every prompt sent to the model is printed."""
    llm = engine.local_model_service.llm
    original_create_chat_completion = llm.create_chat_completion
    call_count = 0

    def wrapped_create_chat_completion(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        messages = kwargs.get("messages")
        if messages is None and args:
            messages = args[0]

        response_format = kwargs.get("response_format") or {}
        schema = response_format.get("schema") if isinstance(response_format, dict) else None
        schema_title = (
            schema.get("title", "Unknown")
            if isinstance(schema, dict)
            else "Unknown"
        )

        print(
            f"\n========== [LLM 프롬프트 #{call_count} | {schema_title}] =========="
        )
        for message in messages or []:
            role = message.get("role", "unknown")
            content = message.get("content", "")
            print(f"[role={role}]\n{content}")
        print("=" * 64)

        return original_create_chat_completion(*args, **kwargs)

    llm.create_chat_completion = wrapped_create_chat_completion


def main(
    repo_id: str = MODEL_REPO_ID,
    model_filename: str = MODEL_FILENAME,
    model_revision: str = MODEL_REVISION,
) -> None:
    # An in-memory database keeps this diagnostic example repeatable.
    with NarrativeEngine(
        ":memory:",
        repo_id=repo_id,
        model_filename=model_filename,
        model_revision=model_revision,
        language="ko",
    ) as engine:
        engine.initialize()

        #uncomment to see prompt
        # attach_prompt_printer(engine)

        template = engine.create_template_narrative(
            name="안개 낀 항구의 비밀",
            world_description=(
                "마법이 사라져가는 왕국의 북쪽 항구 도시. "
                "도시에는 오래된 등대와 봉인된 지하 수로가 있다."
            ),
            initial_situation=(
                "등대의 불빛이 사흘째 꺼져 있고, 항구에 정체불명의 배가 들어왔다. "
                "미라는 도윤이 밀수 조직의 거래를 막으려 한다고 믿고 함께 움직인다."
            ),
        )
        engine.create_template_character(
            template_narrative_id=template.id,
            name="미라",
            background_description="항구에서 자란 지도 제작자. 사라진 항로를 추적하고 있다.",
            initial_status="등대 아래에서 젖은 발자국과 낡은 황동 열쇠를 발견했다.",
        )
        engine.create_template_character(
            template_narrative_id=template.id,
            name="도윤",
            background_description=(
                "왕실에서 파견된 경비대원. 겉으로는 항구의 밀수 조직을 조사하지만, "
                "실은 조직과 거래해 왕실의 추적을 피하고 있다."
            ),
            initial_status=(
                "정체불명의 배를 감시 중이다. 미라가 자신을 믿고 있다는 사실을 이용해 "
                "그녀가 찾은 황동 열쇠를 손에 넣으려 한다."
            ),
        )

        story = engine.create_session_narrative(
            template.id,
            user_note=(
                "누아르 스릴러 분위기를 유지하고, 인물들의 대사는 짧고 긴장감 있게 작성하라. "
                "항구의 안개와 파도 소리 같은 감각적 묘사를 적절히 활용하라."
            ),
        )
        mira, doyoon = engine.list_session_characters(
            session_narrative_id=story.id
        )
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

        # Add a short prior turn so the generated turn has story context.
        prior_turn = engine.create_session_turn(
            session_narrative_id=story.id,
            user_input="등대 안에서 누군가의 흔적을 발견한다.",
            session_dialogues=[
                SessionDialogue(
                    content="이 열쇠가 등대 문에 맞을지도 몰라.",
                    position=0,
                    kind=DialogueType.Dialogue,
                    speaker_id=mira.id,
                ),
                SessionDialogue(
                    content="도윤은 등대 입구의 젖은 발자국을 살폈다.",
                    position=1,
                    kind=DialogueType.Narration,
                ),
            ],
        )

        # Seed subjective per-character memories for the prior turn so both
        # story-generation and character-update prompts exercise memory injection.
        engine.create_session_character_memory(
            session_character_id=mira.id,
            session_turn_id=prior_turn.id,
            memory=(
                "등대 앞에서 황동 열쇠 이야기를 꺼냈을 때 도윤이 젖은 발자국을 꼼꼼히 "
                "살펴주어, 함께 밀수꾼의 흔적을 쫓는 든든한 동료라고 느꼈다."
            ),
        )
        engine.create_session_character_memory(
            session_character_id=doyoon.id,
            session_turn_id=prior_turn.id,
            memory=(
                "미라가 등대 문에 맞을 황동 열쇠를 가지고 있음을 확인했다. "
                "젖은 발자국을 살피는 척하며 지하 수로의 선원들에게 보낼 신호 시점을 계산했다."
            ),
        )

        user_input = (
            "미라는 도윤이 밀수 조직과 한패이며 자신을 넘기려 했다는 사실을 방금 들었다. "
            "그때 지하 수로에서 무장한 선원들이 나타나고, 도윤은 미라에게 열쇠를 내놓으라며 "
            "그녀 앞을 막아선다. 미라는 한때 믿었던 동료의 배신과 맞닥뜨렸다."
        )
        previous_opinions = {
            opinion.id: opinion.opinion
            for opinion in engine.list_session_character_opinions(
                session_narrative_id=story.id
            )
        }

        turn_id, total_seconds = asyncio.run(
            stream_story_turn(engine, story.id, user_input)
        )
        if turn_id is None:
            print("\nDB 저장 결과: 생성된 이야기가 없어 확인할 SessionTurn이 없습니다.")
            return

        print_database_results(engine, story.id, turn_id, previous_opinions)
        print(f"\n전체 처리 시간(입력 시작부터 캐릭터 업데이트 완료까지): {total_seconds:.3f}초")


if __name__ == "__main__":
    main()
