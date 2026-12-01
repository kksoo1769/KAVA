"""KLaVA 추론 메시지 구성(torch 없이 import된다: torch 평가와 MLX 서빙이 같은 규칙을 쓴다).

로더(kava.data.vlm)의 규칙을 따른다. 기본 system 프롬프트는 넣지 않는다. 시각 입력은 [unused0]<image>[unused1]
(wrap_image)로 감싸고, 입력 이미지가 2장 이상이면 "Picture k: " 줄을 이미지 수만큼 둔다.
"""
from __future__ import annotations

import json
import os
import re

from kava.data.tokenizer import TOOL_DECLARE, VISION_END, VISION_START

IMAGE_PLACEHOLDER = "<image>"


def wrap_image() -> str:
    """kava.data.vlm.wrap_image와 같은 시각 입력 자리."""
    return f"{VISION_START}{IMAGE_PLACEHOLDER}{VISION_END}"


# 로더(kava.data.vlm.strip_markers)와 같은 규칙: 템플릿 구조를 이루는 특수 토큰의 리터럴도 지워 역할 위조를 막는다.
_SPECIAL_LITERALS = re.compile(r"\[\|[a-z_]+\|\]|</?think>|</?tool_call>|</?tool_result>|\[unused\d+\]")


def strip_markers(text: str) -> str:
    """사용자 텍스트의 리터럴 이미지 자리표시와 특수 토큰을 지운다(가짜 시각 자리, 표지, 역할을 막는다)."""
    return _SPECIAL_LITERALS.sub("", text.replace(IMAGE_PLACEHOLDER, ""))


def image_head(num_images: int) -> str:
    """첫 user 턴 앞에 둘 시각 입력 자리: 1장이면 번호 없이, 2장 이상이면 Picture k 줄."""
    if num_images < 1:
        raise ValueError("KLaVA 프롬프트에는 이미지가 1장 이상 있어야 합니다.")
    if num_images == 1:
        return wrap_image()
    return "\n".join(f"Picture {k}: {wrap_image()}" for k in range(1, num_images + 1))


def build_vlm_messages(prompt: str, history: list[dict] | None = None, num_images: int = 1) -> list[dict]:
    """이미지 자리를 첫 user 턴에 넣은 KLaVA 추론용 대화 메시지를 만든다."""
    if not isinstance(prompt, str):
        raise ValueError("prompt는 문자열이어야 합니다.")
    clean_prompt = strip_markers(prompt).strip()
    if not clean_prompt:
        raise ValueError("prompt는 비어 있을 수 없습니다.")

    clean_history: list[dict] = []
    expected_role = "user"
    for index, message in enumerate(history or []):
        if not isinstance(message, dict):
            raise ValueError(f"history[{index}]는 메시지 객체여야 합니다.")
        role = message.get("role")
        if role not in ("user", "assistant"):
            raise ValueError(f"history[{index}].role은 user 또는 assistant여야 합니다: {role!r}")
        if role != expected_role:
            raise ValueError(f"history[{index}].role은 {expected_role}여야 합니다: {role!r}")
        content = message.get("content")
        if not isinstance(content, str):
            raise ValueError(f"history[{index}].content는 문자열이어야 합니다.")
        content = strip_markers(content).strip()
        if not content:
            raise ValueError(f"history[{index}].content는 비어 있을 수 없습니다.")
        clean_history.append({"role": role, "content": content})
        expected_role = "assistant" if role == "user" else "user"

    if expected_role == "assistant":
        raise ValueError("history는 assistant 응답까지 포함한 완결된 턴이어야 합니다.")

    messages = [*clean_history, {"role": "user", "content": clean_prompt}]
    messages[0] = {**messages[0], "content": f"{image_head(num_images)}\n{messages[0]['content']}"}
    return messages


# 한 대화에 넣을 수 있는 이미지 수(입력 이미지와 확대본 합계)의 기본값.
# 학습 로더(kava.data.vlm.MAX_IMAGES_PER_ROW)는 3장까지만 학습했지만, 추론에서는 확대를 더 할 수 있게 5장까지 받는다(2026-11-26)
DEFAULT_MAX_IMAGES = 5


def max_images_from_env() -> int:
    """KAVA_MAX_IMAGES 환경 변수로 이미지 수 한도를 읽는다(없으면 기본값).

    추론 서버(요청 거절)와 에이전트(zoom_in 설명, 확대 횟수 검사)가 같은 변수를 각자 읽는다.
    두 서버 모두 저장소 루트의 .env 를 읽으므로, 값은 .env 한 곳에 적는다.
    """
    value = int(os.environ.get("KAVA_MAX_IMAGES") or DEFAULT_MAX_IMAGES)
    if value < 1:
        raise ValueError(f"KAVA_MAX_IMAGES={value} 는 1 이상이어야 한다.")
    return value


MAX_IMAGES = max_images_from_env()


def has_markers(value) -> bool:
    """값을 JSON 글로 바꿨을 때 리터럴 이미지 자리표시나 특수 토큰이 들어 있는지 확인한다."""
    text = json.dumps(value, ensure_ascii=False)
    return strip_markers(text) != text


def build_chat_messages(messages: list[dict]) -> tuple[list[dict], list[str]]:
    """/chat 메시지에 학습 로더(kava.data.vlm.conversation_messages)와 같은 규칙으로 이미지 자리를 넣는다.

    - 입력 이미지(images)는 첫 user 메시지에만 붙일 수 있고, 그 메시지 맨 앞에 넣는다(2장 이상이면 Picture k 줄).
    - 도구 결과의 이미지(image, 예: zoom_in 확대본)는 그 결과 맨 앞에 번호 없이 넣는다. 첫 user 메시지보다 먼저 올 수 없다.
    - 모든 글에서 리터럴 자리표시와 특수 토큰을 지운다. 사용자 글로 가짜 이미지 자리나 역할을 만들지 못하게 한다.
    반환: (템플릿에 넘길 메시지, 이미지 경로를 프롬프트에 나오는 순서대로 모은 목록)
    """
    out: list[dict] = []
    image_paths: list[str] = []
    seen_user = False
    for index, message in enumerate(messages):
        role = message.get("role")
        content = strip_markers(message.get("content") or "").strip()
        images = message.get("images") or []
        image = message.get("image")

        if images and (role != "user" or seen_user):
            raise ValueError(f"messages[{index}]: 입력 이미지는 첫 user 메시지에만 붙일 수 있습니다.")
        if image and role != "tool":
            raise ValueError(f"messages[{index}]: image는 tool 메시지에만 붙일 수 있습니다.")
        if image and not seen_user:
            raise ValueError(f"messages[{index}]: 도구 결과 이미지는 첫 user 메시지보다 먼저 올 수 없습니다.")

        if role == "user":
            if images:
                content = f"{image_head(len(images))}\n{content}".strip()
                image_paths.extend(images)
            seen_user = True
        if image:
            content = f"{wrap_image()}\n{content}".strip()
            image_paths.append(image)

        clean = {"role": role, "content": content}
        if message.get("tool_calls"):
            # 호출 인자에 남은 자리표시나 표지는 가짜 이미지 자리나 역할을 만든다(로더도 이런 행을 버린다)
            if role != "assistant" or has_markers(message["tool_calls"]):
                raise ValueError(f"messages[{index}]: 도구 호출이 잘못되었습니다.")
            clean["tool_calls"] = message["tool_calls"]
        if role == "assistant" and message.get("reasoning_content"):
            # 템플릿은 마지막 user 질문 뒤의 assistant 턴에서만 이 추론을 다시 넣는다
            clean["reasoning_content"] = strip_markers(message["reasoning_content"]).strip()
        out.append(clean)

    if len(image_paths) > MAX_IMAGES:
        raise ValueError(f"한 대화의 이미지는 {MAX_IMAGES}장까지입니다: {len(image_paths)}장")
    return out, image_paths


def check_tools(tools: list[dict] | None) -> None:
    """도구 정의에 리터럴 자리표시나 특수 토큰이 있으면 거절한다(로더도 이런 행을 버린다)."""
    if tools and has_markers(tools):
        raise ValueError("도구 정의에 쓸 수 없는 문자열(이미지 자리표시나 특수 토큰)이 들어 있습니다.")


# 학습 최대 길이(kava.train.vlm_config 의 max_len, DPO 의 --max-len). 텍스트 토큰 기준이고 이미지 자리는 1토큰이다.
# 서빙은 프롬프트와 생성을 합쳐 이 길이를 넘기지 않는다.
TRAIN_MAX_TEXT_LEN = 8192

# 반복 고리 감지 기준: 마지막 LOOP_MIN_SPAN 토큰 이상이 LOOP_MAX_PERIOD 토큰 이하의 같은 조각을 되풀이하면 고리다.
# 2026-11 저장된 생성 결과 940개에서 실제 고리 3개만 잡고 정상 답은 하나도 잡지 않았다.
LOOP_MAX_PERIOD = 32
LOOP_MIN_SPAN = 64


def is_repeating(token_ids: list[int]) -> bool:
    """생성한 토큰의 끝이 짧은 조각의 되풀이(반복 고리)인지 확인한다."""
    n = len(token_ids)
    for period in range(1, LOOP_MAX_PERIOD + 1):
        span = LOOP_MIN_SPAN + period
        if n < span:
            break
        tail = token_ids[n - span:]
        # 한 조각만큼 밀어도 같으면 그 길이의 조각이 계속 되풀이된 것이다
        if tail[period:] == tail[:-period]:
            return True
    return False


def generation_budget(max_new_tokens: int, n_prompt_text: int) -> int:
    """학습 최대 길이에 맞춰 새로 생성할 토큰 수를 줄인다. 프롬프트가 이미 넘으면 오류를 낸다."""
    remaining = TRAIN_MAX_TEXT_LEN - n_prompt_text
    if remaining < 1:
        raise ValueError(
            f"대화가 학습 길이({TRAIN_MAX_TEXT_LEN}토큰)를 넘었습니다. 오래된 대화 턴을 줄여 주세요."
        )
    return min(int(max_new_tokens), remaining)


def split_thinking(text: str, enable_thinking: bool, finished: bool = False) -> dict:
    """생성 결과를 답변과 추론으로 나눈다. 생성 프롬프트가 <think>\\n으로 끝나므로 </think> 앞이 추론이다.

    finished 는 모델이 종료 토큰으로 스스로 턴을 끝냈는지다. </think> 가 없을 때 이 값이 참이면
    추론 칸에 바로 답을 쓴 것(짧은 인사 등)이라 전체를 답으로 보고, 거짓이면 추론이 토큰 한도를 모두 쓴 것이다.
    think_closed 는 답을 얻었는지를 뜻한다(에이전트는 거짓이면 질문을 줄여 달라고 안내한다).
    """
    if not enable_thinking:
        return {"response": text.strip(), "reasoning": "", "think_closed": True}
    reasoning, sep, answer = text.partition("</think>")
    if not sep:
        if finished: # 추론 없이 답하고 턴을 끝낸 경우
            return {"response": text.strip(), "reasoning": "", "think_closed": True}
        # 추론이 토큰 한도를 모두 쓴 경우
        return {"response": "", "reasoning": reasoning.strip(), "think_closed": False}
    return {"response": answer.strip(), "reasoning": reasoning.strip(), "think_closed": True}


# 생각이 끝난 뒤 이만큼 글을 쓰는 동안 <tool_call> 이 나오지 않으면 도구를 부르지 않는 답으로 본다.
# 학습 데이터의 텍스트 도구 호출 응답은 98%가 생각 바로 뒤에 <tool_call> 을 쓰고(마지막 SFT 패치 3,094 대 71),
# 앞에 안내 글("변환 결과를 계산하겠습니다.")을 쓰는 경우도 63자 이하라서 조금 넉넉하게 잡는다
TOOL_DECISION_CHARS = 80


def decided_no_tool_call(text: str) -> bool:
    """생성 중인 글(생각 포함)을 보고, 도구를 부르지 않는 답이라는 것이 정해졌는지 판단한다.

    생각이 끝나지 않았으면 아직 모른다(False). 생각이 끝난 뒤 TOOL_DECISION_CHARS 자 안에 <tool_call> 이 나오면
    도구를 부르는 응답이고(False), 나오지 않으면 도구를 부르지 않는 답이다(True).
    """
    _, sep, after = text.partition("</think>")
    if not sep:
        return False
    after = after.lstrip()
    if "<tool_call>" in after[:TOOL_DECISION_CHARS + len("<tool_call>")]:
        return False
    return len(after) >= TOOL_DECISION_CHARS
