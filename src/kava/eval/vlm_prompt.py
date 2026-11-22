"""KLaVA 추론 메시지 구성(torch 없이 import된다: torch 평가와 MLX 서빙이 같은 규칙을 쓴다).

로더(kava.data.vlm)의 규칙을 따른다. 기본 system 프롬프트는 넣지 않는다. 시각 입력은 [unused0]<image>[unused1]
(wrap_image)로 감싸고, 입력 이미지가 2장 이상이면 "Picture k: " 줄을 이미지 수만큼 둔다.
"""
from __future__ import annotations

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
