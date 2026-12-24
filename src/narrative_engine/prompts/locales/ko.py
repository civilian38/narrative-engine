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
    character_header_template="==등장인물 {name_id} 정보==",
    character_background_label="배경설정",
    character_status_label="현재 상태",
    opinions_to_others_header="===다른 인물들에 대한 의견===",
    opinions_from_others_header="===이 인물에 대한 다른 인물들의 의견===",
    opinion_to_someone_template="{name_id}에 대한 의견: {opinion}",
    opinion_from_someone_template="{name_id}의 의견: {opinion}",
    memories_header="===현재 상태를 형성한 기억===",
    pre_cutoff_memory_summary_header_template="==이전 기억 요약 (Turn {cutoff_index} 이전)==",
    pre_cutoff_memory_summary_end_template="==Turn {cutoff_index} 이후==",
    memory_entry_template="Turn {turn_index}: {memory}",
    # Story turn / dialogue formatting
    turn_header_template="=Turn {turn_index}=",
    turn_summary_entry_template="Turn {turn_index}: {event_summary}",
    pre_cutoff_story_summary_header_template="==이전 이야기 요약 (Turn {cutoff_index} 이전)==",
    earlier_events_summary_header="==과거 사건 요약==",
    recent_turns_header="==최근 이야기==",
    narration_entry_template="[{content}]",
    dialogue_entry_template="[{name_id}] {content}",
    no_previous_story="(이전 이야기 없음)",
    # Story creation prompt
    story_intro=(
        "아래 세계관의 현재 상태와 등장인물들의 현재 상태, 이전 이야기를 바탕으로 이야기를 이어서 생성하라.\n"
        "세계관의 '현재 상황'은 이전 턴 이후 다음 이야기를 만들 때 참고해야 할 세계의 상태이다.\n"
        "각 등장인물의 '현재 상태'와 '다른 인물들에 대한 의견'은 그 인물이 지금까지의 경험과 기억을 거쳐 "
        "독립적으로 도달한 현재 내면과 행동 지침이다. 이번 턴에서 각 인물의 기분, 말투, 행동 양식을 "
        "이 현재 상태에 충실하게 반영하여 이야기를 전개하라.\n"
        "각 인물은 자신이 직접 겪거나 들은 사실만 알고 있으며, 현장에 없었던 장면의 대화나 비밀은 모르는 상태로 연출하라.\n"
        "유저 노트가 제공된 경우, 해당 지침과 방향을 함께 반영하라."
    ),
    story_characters_header="===등장인물 현재 상태===",
    story_history_header="===이전 이야기===",
    story_user_input_header="===사용자 입력===",
    story_output_instructions_template=(
        "출력은 JSON 객체로 작성하며 다음 필드를 순서대로 포함하라:\n"
        "- `backdrop`: 화면의 뒷배경 이미지를 지정하기 위한 단순 시각 마커 태그(긴 묘사나 서술이 아님). "
        "하단의 사용할 수 있는 배경 마커 목록 중 하나를 임의로 생성·번역·변형하지 말고 원문 그대로 선택하라. "
        "허용된 배경 마커 목록이 없으면 `null`을 반환하라.\n"
        "- `contents`: 순서대로 배열된 이야기 항목 목록.\n"
        '  - 대사 형식: {{"kind": "Dialogue", "speaker_name": 이름, "speaker_id": ID, "emotion": 마커_또는_null, "content": 내용}}\n'
        '  - 서술 형식: {{"kind": "Narration", "content": 내용}}\n'
        "  - Dialogue는 허용된 ID 목록에 있는 발화자의 이름과 ID를 정확히 사용하고, "
        "인물의 발화가 아닌 서술이나 허용된 ID 목록에 없는 인물의 대사는 Narration으로 작성하라.\n"
        "  - `emotion`은 대사 순간 발화자의 표정/감정 이미지를 지정하기 위한 단순 시각 마커 태그(긴 감정 설명이 아님). "
        "해당 발화자의 사용할 수 있는 감정 마커 목록 중 하나를 임의로 생성·번역·변형하지 말고 원문 그대로 선택하라. "
        "해당 발화자에게 허용된 감정 마커 목록이 없으면 `null`을 반환하라.\n"
        "- `event_summary`: 공백 포함 1자 이상 {max_turn_event_summary_length}자 이내의 문자열로, "
        "이번 턴에 실제로 벌어진 사건만 객관적이고 건조한 톤으로 간결하게 기록하라. "
        "문학적 수사, 감정 묘사, 인물의 내면 추측은 배제하고 누가 어디서 무엇을 했고 "
        "어떤 사실이 드러났는지만 사실 중심으로 서술하라.\n"
        "- `new_world_situation`: 공백 포함 {max_world_situation_length}자 이내의 문자열로, "
        "다음 이야기를 만들 때 참고해야 할 이번 턴 이후 세계관의 상태를 정리하라.\n"
        "- `involved_character_ids`: 이번 이야기에 연관된 인물들의 중복 없는 허용 ID 배열.\n"
        "모든 서술, 대사, `event_summary`, `new_world_situation`은 한국어로 작성하라 "
        "(단, `backdrop`과 `emotion` 마커는 허용 목록의 원문을 그대로 사용하라)."
    ),
    # Character update prompt (shared context first, target character last for batch prefix sharing)
    character_update_intro=(
        "아래 세계관과 이야기의 흐름을 바탕으로, 지정된 인물의 고유한 관점에서 이번 사건을 소화하라.\n"
        "이 인물의 '현재 상태를 형성한 기억'은 단순한 참고 자료가 아니라, 지금의 인물을 만들어 온 "
        "주관적 경험의 축적이다. 기존의 기억과 성격에 비추어 이번 사건을 어떻게 받아들였는지 새 기억을 "
        "형성하고, 그 결과로 타인에 대한 의견과 현재 상태를 갱신하라.\n"
        "유저 노트가 제공된 경우, 해당 지침과 방향을 함께 반영하라."
    ),
    character_update_history_header="===지금까지의 이야기===",
    character_update_current_turn_header="===이 시점을 기준으로 캐릭터의 상태를 변경하라===",
    character_update_rules_and_output_instructions_template=(
        "관점 제한: 이 인물이 직접 보고 듣거나 알 수 있는 정보만 사용하라. "
        "과거 사건 요약이나 다른 장면에 이 인물이 현장에 없었거나 알 수 없는 내용이 포함되어 있더라도 "
        "이를 알지 못하며, 다른 인물들의 현재 상태나 이 인물에 대한 그들의 의견도 추측하여 상태에 추가하지 말라.\n"
        "출력은 JSON 객체로 작성하며 다음 필드를 순서대로 포함하라:\n"
        "- `new_memory`: 공백 포함 1자 이상 {max_memory_length}자 이내의 문자열로, "
        "이번 사건을 이 인물이 자신의 관점에서 어떻게 받아들였는지 기록하라. "
        "객관적 사건을 건조하게 반복하지 말고, 기존 기억과 성격에 비추어 이 사건이 갖는 개인적 의미, "
        "감정적 반응, 의심, 깨달음이나 내면의 변화를 중심으로 서술하라.\n"
        "- `opinion_alter`: `alter_data` 배열을 포함하는 객체. 방금 형성된 기억과 이번 사건으로 인해 "
        "바뀐 의견만 "
        '{{"target_character_name": 이름, "target_character_id": ID, "new_opinion": 의견}} '
        "형식으로 넣고, `new_opinion`은 공백 포함 1자 이상 {max_opinion_length}자 이내로 작성하라. "
        "바뀐 의견이 없으면 빈 배열을 사용하라.\n"
        "- `new_status`: 공백 포함 {max_character_status_length}자 이내의 문자열로, "
        "지금까지 축적된 기억과 방금 형성된 `new_memory`, 그리고 변화한 관계의 귀결로서 "
        "이번 턴 이후 이 인물의 상태를 작성하라. 다음 이야기 생성은 이 상태와 의견만을 보고 인물을 연출하므로, "
        "현재 기분, 말투, 당장 의식하고 있는 핵심 단서나 동기, 다음 행동 양식과 의도를 "
        "구체적이고 강하게 디렉팅할 수 있도록 서술하라.\n"
        "`new_memory`, `new_opinion`, `new_status`는 한국어로 작성하라."
    ),
    character_update_target_header="===상태를 갱신할 등장인물===",
    # Story summary prompt (context compaction)
    story_summary_intro_template=(
        "아래 세계관과 Turn {target_turn_index}까지의 이야기 전개를 "
        "하나의 압축된 이야기 요약으로 정리하라.\n"
        "이 요약은 향후 프롬프트 컨텍스트 크기를 관리하면서도 이야기의 일관된 흐름과 "
        "세계관의 연속성을 유지하기 위해 사용된다."
    ),
    story_summary_world_header="===요약 대상 세계관===",
    story_summary_existing_summary_header_template=(
        "===기존 이전 이야기 요약 (Turn {cutoff_index} 이전 / Turn {last_summarized_turn_index}까지)==="
    ),
    story_summary_existing_summary_guidance_template=(
        "아래 내용은 Turn {last_summarized_turn_index}까지(Turn {cutoff_index} 이전)의 이야기를 "
        "기존에 요약해 둔 기록이다. 이 요약에 담긴 세계관의 변화와 핵심 서사 흐름, 복선·떡밥을 이어받아 "
        "이어지는 턴별 이야기와 시간순으로 통합하라. "
        "턴별 기록과 겹치는 구간이 있다면 턴별 기록의 구체적 내용을 우선하되 중복 서술하지 말라."
    ),
    story_summary_turns_header="===턴별 이야기 기록===",
    story_summary_no_turn_content="(이야기 내용 없음)",
    story_summary_output_instructions_template=(
        "요약 작성 지침:\n"
        "- 단순한 사실 나열이나 건조한 사건 목록이 아니라, 이야기가 진행되면서 세계관의 국면과 질서"
        "(세력 구도, 장소와 환경, 인물 간 관계와 갈등 구도, 공개된 진실 등)가 어떤 사건과 선택을 거쳐 "
        "어떻게 변화해 왔는지를 인과적 흐름 중심으로 압축하여 서술하라.\n"
        "- 향후 이야기의 복선이나 떡밥이 될 만한 단서, 비밀, 미해결 갈등, 약속, 주요 물건, "
        "중대한 전환점과 여파는 생략하지 말고 반드시 남겨라.\n"
        "- 주어진 이야기 기록과 세계관 설정에 근거한 내용만 정리하고, "
        "등장하지 않은 사건이나 확인되지 않은 사실을 임의로 지어내지 말라.\n"
        "- Turn {target_turn_index}까지의 이야기를 공백 포함 1자 이상 "
        "{max_story_summary_length}자 이내의 한국어 요약문으로 작성하라."
    ),
    # Character memory summary prompt (context compaction)
    memory_summary_intro_template=(
        "아래 등장인물의 Turn {target_turn_index}까지의 과거 사건과 주관적 기억을 "
        "하나의 압축된 기억 요약으로 정리하라.\n"
        "이 요약은 향후 프롬프트 컨텍스트 크기를 관리하면서도 이 인물의 일관된 서사와 "
        "성격을 유지하기 위해 사용된다."
    ),
    memory_summary_character_header="===요약 대상 등장인물===",
    memory_summary_existing_summary_header_template=(
        "===기존 이전 기억 요약 (Turn {cutoff_index} 이전 / Turn {last_summarized_turn_index}까지)==="
    ),
    memory_summary_existing_summary_guidance_template=(
        "아래 내용은 Turn {last_summarized_turn_index}까지(Turn {cutoff_index} 이전)의 기억을 "
        "기존에 요약해 둔 기록이다. 이 요약에 담긴 내면의 변화와 핵심 복선·떡밥을 이어받아 "
        "이어지는 턴별 사건·기억 기록과 시간순으로 통합하라. "
        "턴별 기록과 겹치는 구간이 있다면 턴별 기록의 구체적 내용을 우선하되 중복 서술하지 말라."
    ),
    memory_summary_turn_pairs_header="===턴별 사건 요약 및 인물의 기억===",
    memory_summary_turn_pair_template=(
        "=Turn {turn_index}=\n"
        "사건 요약: {event_summary}\n"
        "인물의 기억: {memory}"
    ),
    memory_summary_no_event_summary="(사건 요약 없음)",
    memory_summary_output_instructions_template=(
        "요약 작성 지침:\n"
        "- 단순한 사건 나열이 아니라, 과거의 어떤 사건으로 인해 이 인물의 내면"
        "(감정, 신념, 타인에 대한 신뢰나 의심, 동기, 태도 등)이 어떻게 변화해 왔는지를 "
        "인과적 흐름 중심으로 압축하여 서술하라.\n"
        "- 향후 이야기의 복선이나 떡밥이 될 만한 단서, 비밀, 미해결 의문, 약속, 주요 물건, "
        "의심스러운 정황 등은 생략하지 말고 반드시 남겨라.\n"
        "- 이 인물이 직접 보고 듣거나 겪은 관점만 반영하고, 알 수 없는 외부 사실이나 "
        "타인의 속마음을 임의로 추측해 덧붙이지 말라.\n"
        "- Turn {target_turn_index}까지의 기억을 공백 포함 1자 이상 "
        "{max_memory_summary_length}자 이내의 한국어 요약문으로 작성하라."
    ),
    # Shared labels & retry feedback
    allowed_ids_label="사용할 수 있는 ID 목록",
    validation_retry_feedback_template=(
        "=====\n"
        "이전 JSON 응답이 스키마 검증에 실패했다.\n"
        "검증 오류: {error_summary}\n"
        "오류를 수정하여 전체 응답을 다시 생성하라.\n"
        "반드시 JSON 객체만 반환하라."
    ),
    # Per-language LLM output character limits (tighter for Korean token density)
    max_world_situation_length=600,
    max_character_status_length=300,
    max_opinion_length=150,
    max_turn_event_summary_length=200,
    max_memory_length=250,
    max_story_summary_length=700,
    max_memory_summary_length=500,
    summary_placeholder_sample=(
        "사건 요약: 인물 행동, 단서 발견, 대화 내용, 갈등 변화, 이동 경로, 핵심 결과."
    ),
    world_backdrop_label="현재 배경 마커",
    allowed_backdrops_label="사용할 수 있는 배경 마커 목록",
    character_emotion_label="현재 감정 마커",
    character_allowed_emotions_label="사용할 수 있는 감정 마커 목록",
    no_allowed_markers_label="(없음 - null 반환)",
    # Dynamic background transition evaluation prompts (shared prefix first, target last)
    background_transition_intro=(
        "아래 세계관 정보, 지금까지의 이야기, 그리고 이번 턴의 전개 결과를 바탕으로 "
        "제시된 배경 전이 조건 중 엄격하게 충족된 것이 있는지 판별하라.\n"
        "기본 원칙: 대부분의 턴에서는 배경 전이가 일어나지 않으며, action='stay'를 반환하는 것이 "
        "정상적인 기본 응답이다. 배경 전이는 중대한 국면 전환이므로, 후보 조건의 충족이 명백하게 "
        "입증되지 않는 한 반드시 action='stay'를 선택하라.\n"
        "엄격한 검증 규칙:\n"
        "- 아직 시도 중이거나 계획·의도·임박·암시 단계인 경우, 또는 관련 키워드·장소·인물만 언급된 경우는 "
        "미충족으로 간주하고 반드시 'stay'를 선택하라.\n"
        "- 복합 조건(예: A 그리고 B)은 모든 요건이 이미 완료되고 확정된 경우에만 충족으로 인정한다.\n"
        "- 주어진 기록과 갱신된 상태의 확정된 사실에만 근거해 판단하며, 다음 턴의 전개나 미확인 사실을 추측하지 말라.\n"
        "판별 절차:\n"
        "1. 각 후보의 전이 조건을 핵심 필수 요건으로 분해하라.\n"
        "2. 스토리 기록(특히 이번 턴)과 갱신된 상태에서 각 요건이 이미 완료·확정되었는지 직접 증거를 대조하라.\n"
        "3. 모든 요건이 명백히 충족된 후보가 없으면 즉시 action='stay'를 선택하라.\n"
        "4. 만약 복수의 후보가 모두 명백히 충족되었다면, 이번 턴의 결정적 사건과 가장 직접적으로 부합하는 단일 후보 1개만 선택하라."
    ),
    background_transition_history_header="===지금까지의 이야기===",
    background_transition_current_turn_header="===이번 턴의 전개===",
    background_transition_turn_event_summary_label="이번 턴 사건 요약",
    background_transition_new_world_situation_label="이번 턴 이후 세계관 상황",
    narrative_transition_target_header="===판별 대상: 세계관 배경===",
    character_transition_target_header="===판별 대상: 등장인물 배경===",
    background_transition_current_name_label="현재 배경 이름",
    character_transition_perspective_rule=(
        "인물 관점 규칙: 이 인물이 알고 있는 사실, 믿음, 감정, 결심 등 내면에 관한 조건은 "
        "반드시 이 인물의 기억, 갱신된 현재 상태, 갱신된 의견을 기준으로만 판정하며, "
        "직접 보거나 듣지 못한 비밀을 안다고 가정하지 말라."
    ),
    background_transition_candidates_header="===전이 후보 목록===",
    background_transition_candidate_template=(
        "- 전이 대상: {target_name_id}\n"
        "  전이 조건: {condition}"
    ),
    background_transition_allowed_targets_label="허용된 전이 대상 목록",
    background_transition_output_instructions=(
        "출력은 `decision` 필드 하나를 가진 JSON 객체로 작성하라:\n"
        '- 명백히 충족된 조건이 없을 때(기본값): {"decision": {"action": "stay"}}\n'
        '- 명백히 충족된 조건이 있을 때: '
        '{"decision": {"action": "transition", "target_background_name": 이름, "target_background_id": ID}}\n'
        "'transition'을 선택할 때는 하단의 허용된 전이 대상 목록에서 `target_background_name`과 "
        "`target_background_id`를 원문 그대로 정확히 일치시켜 작성하라."
    ),
)
