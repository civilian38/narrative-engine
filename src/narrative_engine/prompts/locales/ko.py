"""Korean built-in prompt pack."""

from narrative_engine.prompts.base import PromptPack

KO_PROMPT_PACK = PromptPack(
    language="ko",
    # World / narrative formatting
    world_header_template="===세계관 [{title}] 정보===",
    world_description_label="세계관 설정",
    world_situation_label="현재 상황",
    user_note_header="===유저 노트===",
    # Character formatting
    character_header_template="===등장인물 {name_id} 정보===",
    character_background_label="배경설정",
    character_status_label="현재 상태",
    opinions_to_others_header="===다른 인물들에 대한 의견===",
    opinions_from_others_header="===이 인물에 대한 다른 인물들의 의견===",
    opinion_to_someone_template="{name_id}에 대한 의견: {opinion}",
    opinion_from_someone_template="{name_id}의 의견: {opinion}",
    memories_header="===현재까지의 기억===",
    memory_entry_template="Turn {turn_index}: {memory}",
    # Story turn / dialogue formatting
    turn_header_template="==Turn {turn_index}==",
    narration_entry_template="[{content}]",
    dialogue_entry_template="[{name_id}] {content}",
    no_previous_story="(이전 이야기 없음)",
    # Story creation prompt
    story_intro=(
        "아래 세계관의 현재 상태와 등장인물 정보, 각 인물의 기억, 이전 이야기를 바탕으로 이야기를 이어서 생성하라.\n"
        "세계관의 '현재 상황'은 이전 턴 이후 다음 이야기를 만들 때 참고해야 할 세계의 상태이며, "
        "각 등장인물의 '현재 상태'는 해당 인물의 현재 기분, 말투, 다음 행동 양식 등 "
        "이번 턴에서 인물이 어떻게 행동할지를 강하게 디렉팅하는 지침으로 반영하고, "
        "각 등장인물의 '현재까지의 기억'은 해당 인물이 이전 턴들을 자신의 관점에서 어떻게 기억하고 있는지 반영하라.\n"
        "유저 노트가 제공된 경우, 해당 지침과 방향을 함께 반영하라."
    ),
    story_characters_header="===등장인물 현재 상태===",
    story_history_header="===이전 이야기===",
    story_user_input_header="===사용자 입력===",
    story_output_instructions_template=(
        "출력은 JSON 객체로 작성하며 다음 필드를 포함하라:\n"
        "- `contents`: 순서대로 배열된 이야기 항목 목록.\n"
        '  - 대사 형식: {{"kind": "Dialogue", "speaker_name": 이름, "speaker_id": ID, "content": 내용}}\n'
        '  - 서술 형식: {{"kind": "Narration", "content": 내용}}\n'
        "  - Dialogue는 허용된 ID 목록에 있는 발화자의 이름과 ID를 정확히 사용하고, "
        "인물의 발화가 아닌 서술이나 허용된 ID 목록에 없는 인물의 대사는 Narration으로 작성하라.\n"
        "- `new_world_situation`: 공백 포함 {max_world_situation_length}자 이내의 문자열로, "
        "다음 이야기를 만들 때 참고해야 할 이번 턴 이후 세계관의 상태를 정리하라.\n"
        "- `involved_character_ids`: 이번 이야기에 연관된 인물들의 중복 없는 허용 ID 배열.\n"
        "모든 서술, 대사, `new_world_situation`은 한국어로 작성하라."
    ),
    # Character update prompt (shared context first, target character last for batch prefix sharing)
    character_update_intro=(
        "아래 세계관과 이야기의 흐름을 고려하여, 지정된 인물의 관점에서 현재 상태를 갱신하고 "
        "이번 사건을 이 인물이 어떻게 기억할지를 기록하라.\n"
        "유저 노트가 제공된 경우, 해당 지침과 방향을 함께 반영하라."
    ),
    character_update_history_header="===지금까지의 이야기===",
    character_update_current_turn_header="===이 시점을 기준으로 캐릭터의 상태를 변경하라===",
    character_update_rules_and_output_instructions_template=(
        "관점 제한: 이 인물이 직접 보고 듣거나 알 수 있는 정보만 사용하라. "
        "다른 인물들의 현재 상태나 이 인물에 대한 그들의 의견은 입력에 포함되어 있지 않으며 "
        "추측하여 상태에 추가하지 말라.\n"
        "출력은 JSON 객체로 작성하며 다음 필드를 포함하라:\n"
        "- `new_status`: 공백 포함 {max_character_status_length}자 이내의 문자열로, "
        "다음 이야기를 만들 때 참고해야 할 이번 턴 이후 이 인물의 상태를 작성하라. "
        "특히 현재 캐릭터의 기분, 말투, 다음 행동 양식과 의도 등 다음 턴에서 이 인물이 "
        "어떻게 행동할지를 강하게 디렉팅할 수 있도록 구체적으로 서술하라.\n"
        "- `new_memory`: 공백 포함 1자 이상 {max_memory_length}자 이내의 문자열로, "
        "이번 사건을 이 인물이 자신의 관점에서 어떻게 기억할지 기록하라.\n"
        "- `opinion_alter`: `alter_data` 배열을 포함하는 객체. 배열에는 바뀐 의견만 "
        '{{"target_character_name": 이름, "target_character_id": ID, "new_opinion": 의견}} '
        "형식으로 넣고, `new_opinion`은 공백 포함 1자 이상 {max_opinion_length}자 이내로 작성하라. "
        "바뀐 의견이 없으면 빈 배열을 사용하라.\n"
        "`new_status`, `new_memory`, `new_opinion`은 한국어로 작성하라."
    ),
    character_update_target_header="===상태를 갱신할 등장인물===",
    # Shared labels & retry feedback
    allowed_ids_label="사용할 수 있는 ID 목록",
    validation_retry_feedback_template=(
        "=====\n"
        "이전 JSON 응답이 스키마 검증에 실패했다.\n"
        "검증 오류: {error_summary}\n"
        "오류를 수정하여 전체 응답을 다시 생성하라.\n"
        "반드시 JSON 객체만 반환하라."
    ),
)
