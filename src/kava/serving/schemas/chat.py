from typing import Literal
from pydantic import BaseModel


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[dict] | None = None
    # assistant 턴의 추론. 템플릿은 마지막 user 질문 뒤의 턴에서만 다시 넣는다
    reasoning_content: str | None = None
    # 입력 이미지 경로. 첫 user 메시지에만 붙일 수 있고, 서버가 학습 규칙대로 이미지 자리를 넣는다
    images: list[str] | None = None
    # 도구 결과 이미지 경로(예: zoom_in 확대본). tool 메시지에만 붙일 수 있다
    image: str | None = None

class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    tools: list[dict] | None = None
    temperature: float = .6
    max_new_tokens: int = 8192 # 학습 길이. 서버가 프롬프트 길이만큼 줄인다
    enable_thinking: bool = True
    # True이면 응답을 SSE로 전달한다
    stream: bool = False
    # True이면 생각이 끝난 뒤 도구를 부르지 않는 답으로 정해진 순간 생성을 멈춘다(kava.eval.vlm_prompt.decided_no_tool_call).
    # 에이전트가 텍스트 질문의 첫 응답에서 도구를 부르는지만 볼 때 쓴다. 멈춘 답은 끝까지 만든 것이 아니다
    stop_without_tool_call: bool = False

class ChatResponse(BaseModel):
    response: str
    reasoning: str = ""
    think_closed: bool = True
