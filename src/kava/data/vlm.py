"""LLaVA를 따른 VLM 데이터: (이미지 + 대화): EXAONE 챗 템플릿 인코딩 + 시각 자리표시."""

from __future__ import annotations

import json
import os
import re

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from kava.tooling import TOOL_SCHEMAS

# 특수 토큰
IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = -200
IMAGE_PLACEHOLDER = "<image>"
# EXAONE-4.5의 <vision>…</vision>와 <|tool_declare|>에 해당하는 표지. EXAONE-4.0 어휘의 예약 토큰을 쓴다
# (kava.data.tokenizer.KLAVA_MARKER_TOKENS와 같은 값). 데이터 텍스트에 섞인 리터럴 표지는 지운다.
VISION_START = "[unused0]"
VISION_END = "[unused1]"
TOOL_DECLARE = "[unused2]"
# 학습 좌표 척도: 데이터는 0~1 비율로 저장하고, 로더가 EXAONE-4.5와 같은 0~1000 정수로 바꾼다.
BOX_SCALE = 1000

# LLaVA 계열 원천의 [x1, y1, x2, y2] 좌표는 이미지를 긴 변 기준 정사각형으로 패딩한 좌표계의 0~1 비율이다
# (COCO, VG, GQA 정답 주석과 대조해 확인). 비전 타워(NaFlex)는 패딩 없는 이미지를 보므로, 로더가 학습 직전에
# 원본 이미지 기준 0~1 비율로 바꾼다. 하네스가 수정한 행은 source가 바뀌므로 box_frame 표시로 대상을 고른다.
PADDED_BOX_SOURCES = ("coco", "vg", "en_replay")
PADDED_BOX_FRAME = "padded_square"
_BOX = re.compile(r"\[\s*(\d*\.?\d+)\s*,\s*(\d*\.?\d+)\s*,\s*(\d*\.?\d+)\s*,\s*(\d*\.?\d+)\s*\]")

# VLM 전용 시스템 프롬프트
SYS_VLM = (
    "당신은 이미지와 텍스트를 이해하는 AI 어시스턴트입니다. "
    "이미지가 함께 주어지면 이미지에 실제로 보이는 내용에 근거해 사실대로 답하고, "
    "이미지가 없으면 주어진 텍스트에 근거해 답합니다. "
    "질문이 한국어이면 한국어로, 영어이면 영어로 답합니다."
)

# stage 1 정렬용 캡션 지시들. 아래의 지시들 중 하나를 랜덤으로 선택
CAPTION_INSTRUCTIONS = [
    "이 이미지를 한국어로 설명해 주세요.",
    "사진에 무엇이 보이는지 자세히 설명해 주세요.",
    "이미지의 내용을 묘사해 주세요.",
    "이 장면에서 일어나는 일을 설명해 주세요.",
    "사진 속 모습을 구체적으로 알려 주세요.",
    "이미지를 보고 보이는 것을 서술해 주세요.",
]


def tokenizer_image_token(text: str, tokenizer) -> list[int]:
    """<image>로 분할해 각 조각을 인코딩하고 사이에 IMAGE_TOKEN_INDEX를 끼워 넣는다.

    LLaVA의 tokenizer_image_token과 동일하게 마커가 특정 토큰 ID로 분해되는 것에 의존하지 않아 토크나이저와 무관하게 정확히 마커 개수만큼의 시각 자리표시를 만든다.
    """
    parts = text.split(IMAGE_PLACEHOLDER)
    out: list[int] = []
    for i, part in enumerate(parts):
        if i > 0:
            out.append(IMAGE_TOKEN_INDEX)
        if part:
            out.extend(tokenizer(part, add_special_tokens=False)["input_ids"])
    return out

def _common_prefix_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i

def _render(tokenizer, messages, add_generation_prompt: bool,
            enable_thinking: bool = False, tools: list[dict] | None = None) -> list[int]:
    """KLaVA 챗 템플릿(EXAONE-4.0 토큰 + EXAONE-4.5 규칙)으로 렌더하고 <image>를 IMAGE_TOKEN_INDEX로 치환한다.

    skip_think=False로 고정한다. 템플릿은 마지막 사용자 질문 이후의 assistant 턴에만 think를 채우므로,
    그런 턴을 타깃으로 삼을 때만 프리픽스를 enable_thinking=True로 끊어야 supervise 구간이 추론부터 시작한다.
    """
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt,
        skip_think=False, enable_thinking=enable_thinking,
        tools=tools,
    )
    return tokenizer_image_token(text, tokenizer)

def last_query_index(messages: list[dict]) -> int:
    """템플릿과 같은 기준의 마지막 사용자 질문 위치(문자열 content의 user). 없으면 마지막 메시지 위치다."""
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user" and isinstance(messages[i].get("content"), str):
            return i
    return len(messages) - 1


def encode_vlm_conversation(
    tokenizer, messages: list[dict], max_len: int = 2048,
    add_default_system: bool = False, default_system: str | None = None,
    expect_image: bool = True,
    tools: list[dict] | None = None,
    supervise_last_only: bool = False,
) -> dict | None:
    """대화를 이미지 자리표시가 포함된 토큰과 학습 label로 변환.

    EXAONE-4.5 규칙: think는 마지막 사용자 질문 이후의 assistant 턴에만 렌더된다. 그 턴들(도구 호출 턴과
    최종 답)은 think까지 학습한다. 앞선 질문 루프의 답은 빈 think 블록 뒤의 답으로 렌더되는데, 그 루프에
    think가 없으면 think를 끈 모드의 답으로 학습하고, think가 있으면 그 루프 끝에서 자른 표본이 따로
    학습하므로 여기서는 건너뛴다. supervise_last_only면 마지막 질문 이후의 턴만 학습한다(그 잘린 표본).
    """
    if add_default_system and (not messages or messages[0]["role"] != "system"):
        messages = [{"role": "system", "content": default_system or SYS_VLM}, *messages]

    seq = _render(tokenizer, messages, add_generation_prompt=False, tools=tools)
    sup = [False] * len(seq)
    query = last_query_index(messages)
    loop_of, loop_thinks, current = {}, set(), -1
    for i, msg in enumerate(messages):
        if msg["role"] == "user" and isinstance(msg.get("content"), str):
            current = i
        elif msg["role"] == "assistant":
            loop_of[i] = current
            if msg.get("reasoning_content"):
                loop_thinks.add(current)
    for i, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        after = i > query
        if (supervise_last_only and not after) or (not after and loop_of[i] in loop_thinks):
            continue
        has_think = after and bool(msg.get("reasoning_content"))
        prefix = _render(tokenizer, messages[:i], add_generation_prompt=True,
                         enable_thinking=has_think, tools=tools)
        start = _common_prefix_len(prefix, seq)
        end = len(_render(tokenizer, messages[: i + 1], add_generation_prompt=False, tools=tools))
        for k in range(start, min(end, len(seq))):
            sup[k] = True

    labels = [seq[t] if sup[t] else IGNORE_INDEX for t in range(len(seq))]

    if max_len is not None and len(seq) > max_len:
        seq, labels = seq[:max_len], labels[:max_len]

    if expect_image and IMAGE_TOKEN_INDEX not in seq:
        return None # 절단으로 이미지 자리표시가 사라진 데이터는 제외한다
    if all(l == IGNORE_INDEX for l in labels):
        return None # 학습할 토큰이 없으면 제외한다
    return {"input_ids": seq, "labels": labels}

def wrap_image() -> str:
    """시각 입력 하나의 자리: EXAONE-4.5의 <vision>…</vision>처럼 시작과 끝 표지로 감싼다."""
    return f"{VISION_START}{IMAGE_PLACEHOLDER}{VISION_END}"


# 템플릿 구조를 이루는 특수 토큰의 리터럴(역할, 턴 끝, think, 도구 태그, 예약 토큰). 데이터 텍스트에 남으면 진짜 특수
# 토큰으로 인코딩되어 답 중간의 턴 끝을 학습하거나 역할을 위조한다.
_SPECIAL_LITERALS = re.compile(r"\[\|[a-z_]+\|\]|</?think>|</?tool_call>|</?tool_result>|\[unused\d+\]")


def strip_markers(text: str) -> str:
    """데이터 텍스트에 섞인 리터럴 이미지 자리표시와 특수 토큰을 지운다(가짜 시각 자리, 표지, 역할을 막는다)."""
    return _SPECIAL_LITERALS.sub("", text.replace(IMAGE_PLACEHOLDER, ""))


def _prepend_image(content: str) -> str:
    """user 콘텐츠 맨 앞에 감싼 시각 자리 하나를 붙인다."""
    content = strip_markers(content or "")
    return f"{wrap_image()}\n{content}".strip()


def caption_messages(row: dict, instruction: str) -> list[dict]:
    """stage 1: {caption}: 1턴 (user=<image>+캡션지시, assistant=caption)."""
    return [
        {"role": "user", "content": _prepend_image(instruction)},
        {"role": "assistant", "content": row["caption"].strip()},
    ]


def _normalize_tool_calls(calls):
    if not isinstance(calls, list) or not calls:
        return None
    result = []
    for call in calls:
        if not isinstance(call, dict):
            return None
        function = call.get("function", call)
        if not isinstance(function, dict) or not isinstance(function.get("name"), str) or not function["name"]:
            return None
        arguments = function.get("arguments", function.get("parameters"))
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                return None
        if not isinstance(arguments, dict):
            return None
        value = {"name": function["name"], "arguments": arguments}
        if call.get("id"):
            if not isinstance(call["id"], str):
                return None
            value["id"] = call["id"]
        else:
            return None
        result.append(value)
    return result


def conversation_messages(row: dict) -> list[dict]:
    """stage 2의 LLaVA 대화를 message 목록으로 변환.

    모든 턴에서 리터럴 <image>를 먼저 제거한 뒤 멀티모달 행의 첫 user 턴에만 1개를 주입한다.
    2번째 human 턴이나 gpt 답변 안에 남은 마커가 여분의 시각 토큰을 만드는 것을 막는다.

    role_map에 tool 계열을 포함한다. 없으면 도구 결과 턴이 조용히 사라져 "도구를 부른 뒤
    결과를 보지 않고 답을 지어내는" 대화가 만들어진다. 매핑에 없는 role을 만나면 그 턴만
    건너뛰지 않고 행 전체를 드롭한다(조용한 구조 오염보다 조용한 드롭이 안전하다).

    turn의 think는 해당 assistant 메시지의 reasoning_content로 옮긴다. 템플릿이 이 값을
    <think> 블록으로 렌더하고 encode_vlm_conversation이 그 구간까지 supervise한다.
    """
    role_map = {
        "human": "user", "user": "user",
        "gpt": "assistant", "assistant": "assistant",
        "system": "system",
        "tool": "tool", "function": "tool", "observation": "tool",
    }
    if invalid_images(row):
        return [] # 잘못된 images 목록은 이미지 없이 학습되지 않도록 행 전체를 버린다
    inputs = input_images(row)
    has_image = bool(inputs)
    msgs, injected, pending = [], False, []
    tools = row.get("tools") or []
    if not isinstance(tools, list):
        return []
    names = set()
    for tool in tools:
        if not isinstance(tool, dict):
            return []
        function = tool.get("function", tool)
        if not isinstance(function, dict) or not isinstance(function.get("name"), str):
            return []
        names.add(function["name"])
        if strip_markers(json.dumps(tool, ensure_ascii=False)) != json.dumps(tool, ensure_ascii=False):
            return [] # 도구 정의 안의 리터럴 자리표시나 특수 토큰은 가짜 시각 자리나 표지를 만든다
    for t in row.get("conversations", []):
        if not isinstance(t, dict):
            return []
        role = role_map.get(str(t.get("from", "")).lower())
        if role is None:
            return [] # 알 수 없는 role: 행 전체 드롭
        content = strip_markers(t.get("value") or "").strip()
        if has_image and role == "user" and not injected:
            # 입력 이미지가 여러 장이면 EXAONE-4.5의 add_vision_id 표기("Picture 1: <vision>…</vision>")를 따라
            # "Picture k: "를 붙여 차례대로 감싼 자리를 넣는다. 한 장이면 번호 없이 넣는다.
            if len(inputs) == 1:
                head = wrap_image()
            else:
                head = "\n".join(f"Picture {k}: {wrap_image()}" for k in range(1, len(inputs) + 1))
            content = f"{head}\n{content}".strip()
            injected = True
        if role == "tool" and t.get("image"):
            # 이미지 관측(예: zoom_in 확대본)은 결과 맨 앞에 번호 없이 감싼 자리로 넣는다.
            # 첫 user 이미지 다음부터 등장 순서대로 row_image_paths와 1:1로 대응한다.
            if has_image and not injected:
                return [] # 원본 자리표시보다 관측이 먼저 오면 이미지 순서가 어긋난다
            content = f"{wrap_image()}\n{content}".strip()
        msg = {"role": role, "content": content}
        if t.get("tool_calls"):
            calls = _normalize_tool_calls(t["tool_calls"])
            if role != "assistant" or calls is None or pending or any(c["name"] not in names for c in calls):
                return []
            # 인자에 남은 리터럴 <image>나 표지는 학습 구간 안에 가짜 시각 자리나 표지를 만든다.
            if strip_markers(json.dumps([c["arguments"] for c in calls], ensure_ascii=False)) != json.dumps(
                    [c["arguments"] for c in calls], ensure_ascii=False):
                return []
            # zoom_in의 image 번호는 실제 입력 이미지 수를 넘을 수 없다.
            if any(c["name"] == "zoom_in" and not (1 <= c["arguments"].get("image", 1) <= max(1, len(inputs)))
                   for c in calls if isinstance(c["arguments"].get("image", 1), int)):
                return []
            msg["tool_calls"] = calls
            pending = list(calls)
        elif role == "tool":
            if not pending:
                return []
            # EXAONE renders results in order; refuse ambiguous reordering.
            expected = pending.pop(0)
            if t.get("name") != expected["name"]:
                return []
            if t.get("tool_call_id") != expected.get("id"):
                return []
            for key in ("name", "tool_call_id"):
                if t.get(key):
                    msg[key] = t[key]
        elif pending:
            return []
        # think 안의 리터럴 <image>와 표지도 제거한다. 남기면 tokenizer_image_token이 진짜 마커로
        # 오인해 IMAGE_TOKEN_INDEX를 하나 더 만들고, _merge는 첫 자리만 치환하므로 두 번째가
        # 어휘 범위 밖 타깃으로 남아 손실 계산이 죽는다.
        think = strip_markers(t.get("think") or "").strip()
        if role == "assistant" and think:
            msg["reasoning_content"] = think
        msgs.append(msg)
    if pending or (has_image and not injected):
        return []
    return msgs


def unpad_boxes(row: dict) -> dict:
    """패딩 좌표계 0~1 박스를 원본 이미지 기준 0~1 박스로 바꾼 행 사본. 대상이 아니면 행을 그대로 돌려준다.

    대상: source가 PADDED_BOX_SOURCES이거나 box_frame이 PADDED_BOX_FRAME인 단일 이미지 행의 value와 think.
    값이 0~1 밖인 목록(픽셀 좌표 등)은 박스가 아니므로 건드리지 않는다.
    """
    if row.get("source") not in PADDED_BOX_SOURCES and row.get("box_frame") != PADDED_BOX_FRAME:
        return row
    if not row.get("image") or len(row.get("images") or []) > 1:
        return row
    turns = row.get("conversations") or []
    if not any(isinstance(t, dict) and _BOX.search(str(t.get("value") or "") + str(t.get("think") or "")) for t in turns):
        return row
    from PIL import Image
    try:
        with Image.open(row["image"]) as im:
            w, h = im.size # siglip2 전처리와 같이 EXIF 회전 없이 저장된 픽셀 크기를 쓴다
    except Exception: # OSError, DecompressionBombError 등
        return row # 열 수 없는 이미지는 뒤의 시각 전처리에서 표본째 건너뛴다
    if w == h:
        return row
    side = max(w, h)
    dx, dy = (side - w) / 2, (side - h) / 2

    def convert(match):
        x1, y1, x2, y2 = (float(v) for v in match.groups())
        # scale_boxes와 같은 기준: 네 값이 0~1이고 소수점이 있는 목록만 좌표다.
        if not all(0 <= v <= 1 for v in (x1, y1, x2, y2)) or "." not in match.group(0):
            return match.group(0)
        box = ((x1 * side - dx) / w, (y1 * side - dy) / h, (x2 * side - dx) / w, (y2 * side - dy) / h)
        # 0~1000 정수로 바꿀 때 해상도를 잃지 않도록 세 자리로 쓴다.
        return "[" + ", ".join(f"{min(1.0, max(0.0, v)):.3f}" for v in box) + "]"

    def unpad(turn):
        if not isinstance(turn, dict):
            return turn
        # think의 좌표도 같은 이미지의 좌표라서 같은 좌표계로 바꾼다.
        return {**turn, **{field: _BOX.sub(convert, turn[field]) for field in ("value", "think")
                           if isinstance(turn.get(field), str)}}

    return {**row, "conversations": [unpad(t) for t in turns]}


def row_to_messages(row: dict, stage: str, rng_idx: int = 0) -> list[dict]:
    if stage == "align":
        if invalid_images(row) or len(row.get("images") or []) > 1:
            return [] # 캡션 정렬은 이미지 1장 계약이다
        instr = CAPTION_INSTRUCTIONS[rng_idx % len(CAPTION_INSTRUCTIONS)]
        return caption_messages(row, instr)
    return conversation_messages(scale_boxes(unpad_boxes(row)))


# 한 행에 넣을 수 있는 이미지 수(입력 + 확대 관측 합계). 이미지마다 시각 토큰이 수백 개라 3장으로 제한한다.
MAX_IMAGES_PER_ROW = 3


def invalid_images(row: dict) -> bool:
    """`images` 키가 있는데 목록이 아니거나, 비었거나, 첫 항목이 `image`와 다르면 잘못된 행이다."""
    if "images" not in row:
        return False
    images = row["images"]
    return (not isinstance(images, list) or not images or not all(isinstance(p, str) and p for p in images)
            or (bool(row.get("image")) and row["image"] != images[0]))


def input_images(row: dict) -> list[str]:
    """사용자가 준 입력 이미지들. `images` 목록이 있으면 그것이 기준이고(첫 항목은 `image`와 같아야 한다),
    없으면 단일 `image`다."""
    images = row.get("images")
    if isinstance(images, list) and images:
        if not all(isinstance(p, str) and p for p in images) or (row.get("image") and row["image"] != images[0]):
            return []
        return list(images)
    return [row["image"]] if row.get("image") else []


def row_image_paths(row: dict, stage: str) -> list[str]:
    """자리표시 등장 순서와 같은 이미지 경로 목록: 입력 이미지들, 그다음 도구 결과 턴의 관측 이미지."""
    if invalid_images(row):
        return []
    paths = input_images(row) if stage != "align" else ([row["image"]] if row.get("image") else [])
    if stage != "align":
        paths += [t["image"] for t in row.get("conversations", [])
                  if isinstance(t, dict) and t.get("image")
                  and str(t.get("from", "")).lower() in ("tool", "function", "observation")]
    return paths


def has_tool_calls(row: dict) -> bool:
    return any(isinstance(t, dict) and t.get("tool_calls") for t in row.get("conversations", []) or [])


def loop_samples(row: dict) -> list[int | None]:
    """학습 표본 목록: 앞선 질문 루프 가운데 think가 있는 루프마다 그 루프의 마지막 assistant 턴에서 자른
    표본(정수 위치), 그리고 대화 전체(None).

    EXAONE-4.5 규칙에서 think는 마지막 사용자 질문 이후에만 렌더되므로, 앞선 루프의 think를 학습하려면
    그 루프가 마지막 질문이 되도록 잘라야 한다. 추론 때도 매 질문이 그때의 마지막 질문이라 학습과 같은 모양이다.
    """
    cuts, think, last = [], False, None
    for i, t in enumerate(row.get("conversations", []) or []):
        if not isinstance(t, dict):
            continue
        role = str(t.get("from", "")).lower()
        if role in ("human", "user"):
            if think and last is not None:
                cuts.append(last)
            think, last = False, None
        elif role in ("gpt", "assistant"):
            last = i
            think = think or bool(strip_markers(str(t.get("think") or "")).strip())
    return [*cuts, None]


def _scale_box(values):
    return [int(round(min(1.0, max(0.0, float(v))) * BOX_SCALE)) for v in values]


def current_tool_schema(schema: dict) -> dict:
    """도구 정의의 설명을 같은 이름의 현재 정의(kava.tooling.TOOL_SCHEMAS)의 설명으로 바꾼 사본.

    행마다 합성한 시점의 설명 문구가 기록되어 있어도, 학습은 추론 때 쓰는 현재 문구로 통일한다. 이름과 매개변수는
    행에 기록된 것을 그대로 두고, 현재 정의에 없는 도구는 바꾸지 않는다."""
    function = schema.get("function", schema) if isinstance(schema, dict) else None
    if not isinstance(function, dict):
        return schema
    current = next((t["function"]["description"] for t in TOOL_SCHEMAS if t["function"]["name"] == function.get("name")), None)
    if current is None or function.get("description") == current:
        return schema
    function = {**function, "description": current}
    return {**schema, "function": function} if "function" in schema else function


def scale_tool_schema(schema: dict) -> dict:
    """zoom_in 스키마의 bbox 설명을 학습 좌표 척도(0~1000 정수)로 바꾼 사본. 다른 도구는 그대로다."""
    function = schema.get("function", schema) if isinstance(schema, dict) else None
    if not isinstance(function, dict) or function.get("name") != "zoom_in":
        return schema
    function = json.loads(json.dumps(function))
    text = str(function.get("description") or "")
    if f"정수 좌표(0~{BOX_SCALE})" in text:
        return schema  # already on the training scale
    old = "비율(0~1)"
    function["description"] = (text.replace(old, f"정수 좌표(0~{BOX_SCALE})") if old in text
                               else f"{text} bbox는 [x1, y1, x2, y2] 정수 좌표(0~{BOX_SCALE})다.".strip())
    bbox = ((function.get("parameters") or {}).get("properties") or {}).get("bbox")
    if isinstance(bbox, dict):
        bbox["items"] = {"type": "integer", "minimum": 0, "maximum": BOX_SCALE}
    return {**schema, "function": function} if "function" in schema else function


def row_tools(row: dict) -> list[dict] | None:
    """템플릿에 넘길 도구 정의: 현재 설명으로 맞추고 학습 좌표 척도로 바꾼 스키마(scale_boxes와 같은 규칙)."""
    tools = row.get("tools")
    return [scale_tool_schema(current_tool_schema(t)) for t in tools] if isinstance(tools, list) and tools else None


def scale_boxes(row: dict) -> dict:
    """0~1 비율 좌표를 0~1000 정수로 바꾼 행 사본: 답, 질문, think의 [x1, y1, x2, y2], zoom_in 호출 인자와
    결과의 bbox(JSON 구조를 따라), 도구 스키마 설명. 그 밖의 도구 결과(web_search 등)는 원문 그대로 둔다. 텍스트에서는 네 값이 모두 0~1이고 하나라도 소수점이 있는 목록만 좌표로 본다
    (정수 목록 [0, 1, 0, 1]처럼 좌표가 아닐 수 있는 목록은 건드리지 않는다)."""
    def convert(match):
        values = [float(v) for v in match.groups()]
        if not all(0 <= v <= 1 for v in values) or "." not in match.group(0):
            return match.group(0)
        return "[" + ", ".join(str(v) for v in _scale_box(values)) + "]"

    def call(c):
        if not isinstance(c, dict):
            return c
        function = c.get("function", c)
        if not isinstance(function, dict) or function.get("name") != "zoom_in":
            return c
        key = "arguments" if "arguments" in function else "parameters"
        args = function.get(key)
        parsed = json.loads(args) if isinstance(args, str) else args
        if not isinstance(parsed, dict) or not isinstance(parsed.get("bbox"), list) or len(parsed["bbox"]) != 4:
            return c
        try:
            scaled = {**parsed, "bbox": _scale_box(parsed["bbox"])}
        except (TypeError, ValueError):
            return c
        scaled = json.dumps(scaled, ensure_ascii=False) if isinstance(args, str) else scaled
        return {**c, "function": {**function, key: scaled}} if "function" in c else {**c, key: scaled}

    def observation(t):
        # 도구 결과는 원문 그대로 둔다. zoom_in 결과의 bbox만 구조를 따라 바꾼다(호출 인자와 같은 값).
        if t.get("name") != "zoom_in":
            return t
        try:
            value = json.loads(t.get("value") or "")
        except (ValueError, TypeError):
            return t
        holder = value.get("output") if isinstance(value, dict) and isinstance(value.get("output"), dict) else value
        if not isinstance(holder, dict) or not isinstance(holder.get("bbox"), list) or len(holder["bbox"]) != 4:
            return t
        try:
            holder["bbox"] = _scale_box(holder["bbox"])
        except (TypeError, ValueError):
            return t
        compact = ", " not in (t.get("value") or "") and ": " not in (t.get("value") or "")
        return {**t, "value": json.dumps(value, ensure_ascii=False, separators=(",", ":") if compact else None)}

    def turn(t):
        if not isinstance(t, dict):
            return t
        if str(t.get("from", "")).lower() in ("tool", "function", "observation"):
            return observation(t)
        out = {**t, **{f: _BOX.sub(convert, t[f]) for f in ("value", "think") if isinstance(t.get(f), str)}}
        if isinstance(t.get("tool_calls"), list):
            out["tool_calls"] = [call(c) for c in t["tool_calls"]]
        return out

    tools = row.get("tools")
    return {**row, "conversations": [turn(t) for t in row.get("conversations") or []],
            **({"tools": [scale_tool_schema(current_tool_schema(x)) for x in tools]} if isinstance(tools, list) else {})}


# Dataset과 collate
class VLMDataset(Dataset):
    """manifest(list[dict]) + 이미지 디스크 로드: 인코딩.

    각 row: {"image": 경로, ("caption" | "conversations"), ...}.
    """

    def __init__(
        self, records: list[dict], tokenizer_name: str, stage: str = "align",
        img_size: int = 384, max_len: int = 8192, train_aug: bool = False,
        add_default_system: bool = False, vision_backbone: str = "siglip2",
        siglip_model_id: str = "google/siglip2-so400m-patch16-naflex",
        max_num_patches: int = 784, # 운영 체크포인트 기준. 호출부(train/vlm.py)가 cfg 값을 넘긴다.
        kd_dir: str = "", # 교사 희소 표본 폴더(kava.data.kd). kd_key가 있는 행에 위치별 목표를 붙인다
    ):
        self.records = records
        self.tokenizer_name = tokenizer_name
        self.stage = stage
        self.img_size = img_size
        self.max_len = max_len
        self.train_aug = train_aug
        self.add_default_system = add_default_system
        self.vision_backbone = vision_backbone
        self.siglip_model_id = siglip_model_id
        self.max_num_patches = max_num_patches
        self.tokenizer = None
        self._siglip_proc = None # SigLIP2 NaFlex 프로세서
        self.kd = None
        if kd_dir:
            from kava.data.kd import KDStore
            self.kd = KDStore(kd_dir)
            keys = [r.get("kd_key") for r in records if r.get("kd_key")]
            missing = [k for k in keys if k not in self.kd]
            if missing:
                raise ValueError(f"교사 표본이 없는 kd_key {len(missing)}개(예: {missing[:3]}) in {kd_dir}")
        # 표본 목록: (행 번호, 자를 assistant 턴 위치 또는 None). think가 있는 앞선 질문 루프마다 그 루프에서
        # 자른 표본을 더하고, 대화 전체 표본은 항상 하나다(loop_samples).
        self.samples = []
        for index, row in enumerate(records):
            cuts = loop_samples(row) if stage != "align" else [None]
            self.samples.extend((index, cut) for cut in cuts)
        if vision_backbone != "siglip2":
            raise ValueError(
                f"지원하지 않는 vision_backbone: {vision_backbone!r}. siglip2만 지원합니다."
            )
        # 이미지를 읽지 못한 표본은 다음 표본으로 대체되는데, 예전에는 기록 없이 넘어가서 관측 이미지(zoom_in 결과)가
        # 통째로 빠진 데이터도 학습이 끝날 때까지 드러나지 않았다. 이제 프로세스(DataLoader 작업자)마다
        # 건너뛴 표본을 세어 처음 몇 건과 1000건마다 출력하고, 이미지 오류 비율이 KAVA_MAX_IMAGE_ERROR_FRAC(기본
        # 0.001)를 넘으면(본 표본 KAVA_MIN_SEEN_FOR_ABORT개 이후) 학습을 멈춘다. 길이와 이미지 수 한도로 인한
        # 의도된 제외는 따로 세고 멈추지 않는다. KAVA_CHECK_IMAGES=1이면 시작할 때 모든 행의 이미지 경로(도구 관측
        # 이미지 포함)가 있는지 확인하고, 없는 파일이 하나라도 있으면 멈춘다.
        self._seen = 0
        self._skip_image_error = 0
        self._skip_encoding = 0
        self.max_image_error_frac = float(os.environ.get("KAVA_MAX_IMAGE_ERROR_FRAC", "0.001"))
        self.min_seen_for_abort = int(os.environ.get("KAVA_MIN_SEEN_FOR_ABORT", "2000"))
        if os.environ.get("KAVA_CHECK_IMAGES") == "1":
            self.check_image_paths()

    def check_image_paths(self):
        """모든 행의 이미지 경로(입력과 도구 관측)가 있는지 확인한다. 없는 파일이 있으면 예외를 던진다."""
        missing, rows = [], 0
        for row in self.records:
            paths = row_image_paths(row, self.stage)
            gone = [p for p in paths if not os.path.exists(p)]
            if gone:
                rows += 1
                missing.extend(gone)
        print(f"[data] image check: {len(self.records)} rows, {rows} rows with missing images, "
              f"{len(missing)} missing files", flush=True)
        if missing:
            raise FileNotFoundError(f"이미지 {len(missing)}개가 없습니다(행 {rows}개, 예: {missing[:3]})")

    def _skip(self, k, kind, detail=""):
        """표본 k를 건너뛰고 다음 표본을 돌려준다. kind: "image"(읽기 오류) 또는 "encoding"(의도된 제외)."""
        if kind == "image":
            self._skip_image_error += 1
            n = self._skip_image_error
            if n <= 20 or n % 1000 == 0:
                print(f"[data] image error, sample {k} skipped ({n} image errors, {self._skip_encoding} encoding "
                      f"drops of {self._seen} samples in pid {os.getpid()}): {detail}", flush=True)
            if (self._seen >= self.min_seen_for_abort
                    and self._skip_image_error / self._seen > self.max_image_error_frac):
                raise RuntimeError(
                    f"이미지를 읽지 못한 표본 비율 {self._skip_image_error}/{self._seen}이 "
                    f"KAVA_MAX_IMAGE_ERROR_FRAC={self.max_image_error_frac}를 넘었습니다(최근: {detail})")
        else:
            self._skip_encoding += 1
            n = self._skip_encoding
            if n <= 20 or n % 1000 == 0:  # 의도된 제외도 같은 간격으로 보인다
                print(f"[data] encoding drop, sample {k} skipped ({n} encoding drops, {self._skip_image_error} image "
                      f"errors of {self._seen} samples in pid {os.getpid()}): {detail}", flush=True)
        return self.__getitem__((k + 1) % len(self.samples))

    def _lazy(self):
        if self.tokenizer is None:
            from kava.data.tokenizer import load_klava_tokenizer
            self.tokenizer = load_klava_tokenizer(self.tokenizer_name)
            from kava.vision.siglip2 import build_siglip2_processor
            self._siglip_proc = build_siglip2_processor(self.siglip_model_id, max_num_patches=self.max_num_patches)

    def __len__(self):
        return len(self.samples)

    def encode_sample(self, k):
        """표본 k의 텍스트 인코딩(이미지는 읽지 않는다). 반환: (enc 또는 None, 이미지 경로, 행, 드롭 이유).

        __getitem__과 학습 전의 인코딩 사전 점검(이미지 없이 토크나이저만)이 같은 규칙을 쓴다.
        """
        self._lazy()
        i, cut = self.samples[k]
        row = self.records[i]
        # CoT(think) 행도 일반 대화 경로로 처리한다. conversation_messages가 think를 reasoning_content로
        # 옮기고, KLaVA 템플릿이 마지막 질문 이후 턴의 <think>를 채운다(앞선 턴은 빈 think 블록).
        messages = row_to_messages(row, self.stage, rng_idx=i)
        paths = row_image_paths(row, self.stage)
        if messages and cut is not None:
            messages = messages[:cut + 1] # 이 루프가 마지막 질문이 되도록 자르고 이 루프만 학습한다
        enc = None if not messages or len(paths) > MAX_IMAGES_PER_ROW else encode_vlm_conversation(
            self.tokenizer, messages, max_len=None,
            add_default_system=self.add_default_system,
            expect_image=bool(paths),
            tools=row_tools(row),
            supervise_last_only=cut is not None,
        )
        # 잘린 표본은 앞쪽 이미지만 가진다. 절단 전 자리표시 수가 앞에서부터의 경로 수와 정확히 같아야 하고,
        # max_len 절단은 뒤쪽 자리표시만 지우므로 남은 수만큼 앞에서부터 대응시킨다.
        if enc is not None:
            # 리터럴 <image>는 모두 지워졌으므로 남은 자리표시는 주입한 것뿐이다(입력 여러 장 + 관측).
            expected = len(paths) if cut is None else sum(m["content"].count(IMAGE_PLACEHOLDER) for m in messages)
            if enc["input_ids"].count(IMAGE_TOKEN_INDEX) != expected:
                enc = None
        if enc is not None and self.max_len is not None and len(enc["input_ids"]) > self.max_len:
            enc = {"input_ids": enc["input_ids"][:self.max_len], "labels": enc["labels"][:self.max_len]}
            if (paths and IMAGE_TOKEN_INDEX not in enc["input_ids"]) or all(l == IGNORE_INDEX for l in enc["labels"]):
                enc = None
        why = ""
        if enc is None:
            why = ("no messages" if not messages else f"{len(paths)} images > {MAX_IMAGES_PER_ROW}"
                   if len(paths) > MAX_IMAGES_PER_ROW else "image markers or max_len")
        return enc, paths, row, why

    def __getitem__(self, k):
        self._lazy()
        self._seen += 1
        i, cut = self.samples[k]
        enc, paths, row, why = self.encode_sample(k)
        if enc is None: # Fallback: 인코딩 드롭(길이와 이미지 수 한도 등 의도된 제외): 다음 표본
            return self._skip(k, "encoding", f"row {i} id={row.get('id')}: {why}")
        markers = enc["input_ids"].count(IMAGE_TOKEN_INDEX)
        images = []
        if markers:
            try:
                from kava.vision.siglip2 import siglip2_preprocess
                images = [siglip2_preprocess(p, self._siglip_proc) for p in paths[:markers]]
            except Exception as exc: # 없는 파일, 손상된 이미지: 기록하고 비율이 넘으면 멈춘다(_skip)
                return self._skip(k, "image", f"{type(exc).__name__}: {str(exc)[:200]}")
        item = {
            "input_ids": torch.tensor(enc["input_ids"], dtype=torch.long),
            "labels": torch.tensor(enc["labels"], dtype=torch.long),
            "images": images, # 텍스트 전용 행은 빈 목록
        }
        key = row.get("kd_key") if self.kd is not None else None
        if key:
            # 교사 표본은 이 인코딩의 라벨 위치(위치 1부터)에 대응한다. 어긋나면 조용히 넘기지 않고 멈춘다.
            from kava.data.kd import supervised_targets
            kd = self.kd.targets(key)
            sup = supervised_targets(enc["labels"], IGNORE_INDEX)
            if cut is not None or len(sup) != kd["lab"].numel() or sup != kd["lab"].tolist():
                raise ValueError(f"교사 표본 정렬 불일치: {key} (라벨 {len(sup)}개, 표본 {kd['lab'].numel()}개)")
            item["kd"] = kd
        return item


def collate_vlm(batch, pad_id: int):
    """텍스트와 이미지 입력을 오른쪽 패딩해 배치로 구성."""
    maxlen = max(len(b["input_ids"]) for b in batch)
    B = len(batch)
    input_ids = torch.full((B, maxlen), pad_id, dtype=torch.long)
    labels = torch.full((B, maxlen), IGNORE_INDEX, dtype=torch.long)
    attention_mask = torch.zeros((B, maxlen), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        input_ids[i, :n] = b["input_ids"]
        labels[i, :n] = b["labels"]
        attention_mask[i, :n] = 1

    out = {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}
    if any("kd" in b for b in batch):
        # 모델이 손실을 계산하는 순서(행 순서, 행 안에서 한 칸 당긴 라벨 위치 순서)로 배치 전체 라벨 토큰을
        # 펼친다. 교사 표본이 없는 행의 토큰은 kd_mask가 False다.
        ids, ws, masks, labs = [], [], [], []
        for b in batch:
            n = int((b["labels"][1:] != IGNORE_INDEX).sum())
            if "kd" in b:
                kd = b["kd"]
                if kd["lab"].numel() != n:
                    raise ValueError(f"교사 표본 {kd['lab'].numel()}개 != 라벨 {n}개")
                ids.append(kd["ids"]); ws.append(kd["w"])
                masks.append(torch.ones(n, dtype=torch.bool)); labs.append(kd["lab"])
            else:
                ids.append(torch.zeros((n, 1), dtype=torch.long)); ws.append(torch.zeros((n, 1)))
                masks.append(torch.zeros(n, dtype=torch.bool)); labs.append(torch.full((n,), IGNORE_INDEX))
        k = max(t.shape[1] for t in ids)
        out["kd_ids"] = torch.cat([F.pad(t, (0, k - t.shape[1])) for t in ids])
        out["kd_w"] = torch.cat([F.pad(t, (0, k - t.shape[1])) for t in ws])
        out["kd_mask"] = torch.cat(masks)
        out["kd_lab"] = torch.cat(labs).long()
    # 행마다 이미지 수가 다르므로(원본 + 도구 관측) 배치 전체 이미지를 한 줄로 펼치고
    # 행별 개수(image_counts)로 모델이 자리표시 순서대로 나눠 쓰게 한다.
    per_row = [b["images"] if "images" in b else
               ([b["pixel_values"]] if b.get("pixel_values") is not None else []) for b in batch]
    bundles = [bd for images in per_row for bd in images]
    if not bundles:
        out["pixel_values"] = None # 순수 텍스트 배치
        return out
    if not all(isinstance(bd, dict) for bd in bundles):
        bad = next(bd for bd in bundles if not isinstance(bd, dict))
        raise TypeError(
            f"SigLIP-2 NaFlex 번들(dict)을 기대했으나 {type(bad).__name__}을 받았습니다."
        )
    # SigLIP2의 전처리 출력: dict(pixel_values, pixel_attention_mask, spatial_shapes)
    out["pixel_values"] = torch.stack([bd["pixel_values"] for bd in bundles], dim=0)
    out["pixel_attention_mask"] = torch.stack([bd["pixel_attention_mask"] for bd in bundles], dim=0)
    out["spatial_shapes"] = torch.stack([bd["spatial_shapes"] for bd in bundles], dim=0)
    out["image_counts"] = torch.tensor([len(images) for images in per_row], dtype=torch.long)
    return out


def load_manifest(path: str) -> list[dict]:
    """jsonl manifest 로드(각 행 1개 레코드)."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} 없음. 학습 매니페스트(jsonl)를 먼저 준비하세요.")
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out
