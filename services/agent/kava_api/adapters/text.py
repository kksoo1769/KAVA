import json
import re
import uuid

import requests
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, AIMessageChunk, ToolMessage
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool

from kava_api.adapters.klava import DEFAULT_BASE_URL, iter_sse_events
from kava_api.adapters.screen import THINK_OVERFLOW_MESSAGE, ScreenTextGuard


# 기본 주소다. 에이전트 서버는 KAVA_KLAVA_URL 로 바꾼 주소를 build_default_dependencies 에서 넘긴다.
CHAT_URL = f"{DEFAULT_BASE_URL}/chat"

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def to_chat_messages(messages) -> list[dict]:
    """LangChain 메시지를 /chat 요청의 messages 목록(KLaVA 템플릿에 넣을 형식)으로 바꾼다."""
    out = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            out.append({"role": "system", "content": msg.content})
        elif isinstance(msg, HumanMessage):
            out.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage):
            prompt = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                prompt["tool_calls"] = [
                    {"name": tool_call["name"], "arguments": tool_call["args"]}
                    for tool_call in msg.tool_calls
                ]
            out.append(prompt)
        elif isinstance(msg, ToolMessage):
            out.append({"role": "tool", "content": str(msg.content)})
        else:
            raise ValueError(f"유효하지 않는 메시지 타입: {type(msg)}")
    return out

def parse_tool_calls(answer: str) -> tuple[str, list[dict]]:
    """답변 본문(answer)에서 tool call를 파싱"""
    calls = []
    n_broken = 0
    for match in TOOL_CALL_RE.finditer(answer):
        try:
            obj = json.loads(match.group(1))
        except json.JSONDecodeError: # 형식이 깨진 호출은 개수 세기
            n_broken += 1
            continue
        calls.append({
            "name": obj.get("name", ""),
            "args": obj.get("arguments", {}) or {},
            "id": f"call_{uuid.uuid4().hex[:8]}",
            "type": "tool_call",
        })
    content = TOOL_CALL_RE.sub("", answer).strip()
    if n_broken and not calls:
        content += "\n(도구 호출 형식 오류로 실행되지 않았습니다. 형식을 확인해 다시 시도하세요.)"
    return content, calls

class ChatKLaVA(BaseChatModel):
    """추론 서버의 '/chat'(KLaVA-2의 텍스트 대화)을 부르는 LangChain chat model"""
    url: str = CHAT_URL
    temperature: float = 0.1
    max_new_tokens: int = 8192 # 학습 길이. 서버가 프롬프트 길이만큼 줄인다
    timeout: float = 600.
    # think를 켜면 도구 선택과 도구 결과 사용이 좋아진다(2026-11 실측, KLaVA-2 50문항 37점에서 47점)
    enable_thinking: bool = True

    # over-ride
    def bind_tools(self, tools, **kwargs):
        schemas = [convert_to_openai_tool(tool) for tool in tools] # convert_to_openai_tool: tool 함수의 이름, docstring, 인자 스키마를 json으로 변환
        return self.bind(tools=schemas, **kwargs)

    def build_payload(self, messages, tools=None, stream: bool = False) -> dict:
        """일반 응답과 스트리밍 응답에 공통으로 사용할 요청 본문을 생성."""
        payload = {
            "messages": to_chat_messages(messages),
            "temperature": self.temperature,
            "max_new_tokens": self.max_new_tokens,
            "enable_thinking": self.enable_thinking,
        }
        if tools:
            payload["tools"] = tools
        if stream:
            payload["stream"] = True
        return payload

    def to_message(self, data: dict) -> AIMessage:
        """채팅 응답을 최종 AIMessage로 변환."""
        if not data.get("think_closed", True):
            # 사고만 한 경우에 질문 단순화를 요청
            return AIMessage(content=THINK_OVERFLOW_MESSAGE)

        content, tool_calls = parse_tool_calls(data["response"])
        return AIMessage(
            content=content, tool_calls=tool_calls,
            additional_kwargs={"reasoning": data.get("reasoning", "")}
        )

    # over-ride
    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        payload = self.build_payload(messages, tools=kwargs.get("tools"))

        response = requests.post(self.url, json=payload, timeout=self.timeout)
        response.raise_for_status()
        msg = self.to_message(response.json())
        return ChatResult(generations=[ChatGeneration(message=msg)])

    # over-ride
    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        """추론 내용과 도구 호출을 제외한 응답 청크를 차례로 반환.

        마지막 청크에는 일반 응답과 동일한 내용과 도구 호출 정보를 담는다.
        """
        payload = self.build_payload(messages, tools=kwargs.get("tools"), stream=True)

        guard = ScreenTextGuard(skip_think=self.enable_thinking)
        data = None
        with requests.post(self.url, json=payload, timeout=self.timeout, stream=True) as response:
            response.raise_for_status()
            for event, body in iter_sse_events(response):
                if event == "delta":
                    visible = guard.feed(body.get("text", ""))
                    if visible:
                        chunk = ChatGenerationChunk(message=AIMessageChunk(content=visible))
                        if run_manager:
                            run_manager.on_llm_new_token(visible, chunk=chunk)
                        yield chunk
                elif event == "done":
                    data = body
                elif event == "error":
                    raise RuntimeError(f"/chat 스트리밍 오류: {body.get('detail', '')}")

        if data is None:
            # 완료 이벤트가 없으면 도구 호출을 포함한 최종 응답을 확정할 수 없다
            raise RuntimeError("/chat 스트림이 done 이벤트 없이 끊겼습니다.")

        msg = self.to_message(data)

        # LangChain이 병합할 수 있도록 도구 인자를 JSON 문자열로 전달한다
        tool_chunks = []
        for index, call in enumerate(msg.tool_calls):
            tool_chunks.append(tool_call_chunk(
                name=call["name"],
                args=json.dumps(call["args"], ensure_ascii=False),
                id=call["id"],
                index=index,
            ))

        yield ChatGenerationChunk(message=AIMessageChunk(
            content=guard.finish(msg.content),
            tool_call_chunks=tool_chunks,
            additional_kwargs=msg.additional_kwargs,
        ))

    @property
    def _llm_type(self) -> str:
        return "klava-chat"
