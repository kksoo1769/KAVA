import json
import re

import requests
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, AIMessageChunk, ToolMessage
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool

from kava_api.adapters.klava import DEFAULT_BASE_URL, iter_sse_events
from kava_api.adapters.screen import THINK_OVERFLOW_MESSAGE, ScreenTextGuard
from kava_api.question import calls_in_question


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
            prompt = {"role": "user", "content": msg.content}
            if msg.additional_kwargs.get("images"):
                # 서버가 이 메시지 맨 앞에 이미지 자리를 넣는다(첫 user 메시지에만 붙인다)
                prompt["images"] = msg.additional_kwargs["images"]
            out.append(prompt)
        elif isinstance(msg, AIMessage):
            prompt = {"role": "assistant", "content": msg.content or ""}
            reasoning = msg.additional_kwargs.get("reasoning")
            if reasoning:
                # 학습처럼 이번 질문의 도구 호출 턴에는 추론을 다시 넣는다(템플릿이 이번 질문의 턴에만 렌더한다)
                prompt["reasoning_content"] = reasoning
            if msg.tool_calls:
                broken = msg.additional_kwargs.get("broken_tool_calls", {})
                prompt["tool_calls"] = []
                for tool_call in msg.tool_calls:
                    # 깨진 호출은 모델이 쓴 인자 글을 그대로 보낸다(템플릿이 문자열 인자를 그대로 렌더한다)
                    arguments = broken.get(tool_call["id"], tool_call["args"])
                    prompt["tool_calls"].append({"name": tool_call["name"], "arguments": arguments})
            out.append(prompt)
        elif isinstance(msg, ToolMessage):
            prompt = {"role": "tool", "content": str(msg.content)}
            if msg.additional_kwargs.get("image"):
                # zoom_in 확대본: 서버가 이 결과 맨 앞에 이미지 자리를 넣는다
                prompt["image"] = msg.additional_kwargs["image"]
            out.append(prompt)
        else:
            raise ValueError(f"유효하지 않는 메시지 타입: {type(msg)}")
    return out

BROKEN_NAME_RE = re.compile(r'"name"\s*:\s*"([^"]*)"')
BROKEN_ARGUMENTS_RE = re.compile(r'"arguments"\s*:\s*(.*)\}\s*$', re.DOTALL)


def read_tool_call(text: str) -> dict | None:
    """<tool_call> 안의 JSON 글을 {"name", "arguments"}로 읽는다. 읽을 수 없으면 None."""
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    arguments = obj.get("arguments", {}) or {}
    if not isinstance(arguments, dict):
        return None
    return {"name": str(obj.get("name", "")), "arguments": arguments}


def parse_tool_calls(answer: str, first_number: int = 1) -> tuple[str, list[dict], dict]:
    """답변 본문(answer)에서 tool call를 파싱.

    호출 번호는 학습 데이터처럼 질문마다 call_1, call_2 순서로 매긴다. first_number 는 이번 호출의 첫 번호다.
    JSON으로 읽을 수 없는 호출도 번호를 매겨 호출로 남기고, 모델이 쓴 인자 글을 따로 돌려준다.
    실행 노드는 이 호출에 오류 결과를 돌려주어 모델이 고쳐 부를 수 있게 한다.
    반환: (호출을 뺀 본문, 호출 목록, {깨진 호출의 번호: 모델이 쓴 인자 글})
    """
    calls = []
    broken = {}
    for match in TOOL_CALL_RE.finditer(answer):
        call_id = f"call_{first_number + len(calls)}"
        call = read_tool_call(match.group(1))
        if call is None:
            name = BROKEN_NAME_RE.search(match.group(1))
            arguments = BROKEN_ARGUMENTS_RE.search(match.group(1))
            call = {"name": name.group(1) if name else "", "arguments": {}}
            broken[call_id] = arguments.group(1).strip() if arguments else match.group(1)
        calls.append({"name": call["name"], "args": call["arguments"], "id": call_id, "type": "tool_call"})
    content = TOOL_CALL_RE.sub("", answer).strip()
    return content, calls, broken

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

    def build_payload(self, messages, tools=None, stream: bool = False, stop_without_tool_call: bool = False) -> dict:
        """일반 응답과 스트리밍 응답에 공통으로 사용할 요청 본문을 생성.

        stop_without_tool_call 이면 서버가 생각이 끝난 뒤 도구를 부르지 않는 답으로 정해진 순간 생성을 멈춘다.
        """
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
        if stop_without_tool_call:
            payload["stop_without_tool_call"] = True
        return payload

    def to_message(self, data: dict, first_number: int = 1) -> AIMessage:
        """채팅 응답을 최종 AIMessage로 변환. first_number 는 이번 도구 호출의 첫 번호다."""
        if not data.get("think_closed", True):
            # 사고만 한 경우에 질문 단순화를 요청
            return AIMessage(content=THINK_OVERFLOW_MESSAGE)

        content, tool_calls, broken = parse_tool_calls(data["response"], first_number)
        additional = {"reasoning": data.get("reasoning", "")}
        if broken:
            additional["broken_tool_calls"] = broken
        return AIMessage(content=content, tool_calls=tool_calls, additional_kwargs=additional)

    # over-ride
    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        payload = self.build_payload(messages, tools=kwargs.get("tools"))

        response = requests.post(self.url, json=payload, timeout=self.timeout)
        response.raise_for_status()
        msg = self.to_message(response.json(), calls_in_question(messages) + 1)
        return ChatResult(generations=[ChatGeneration(message=msg)])

    # over-ride
    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        """생각 글 청크와 답 청크를 차례로 반환. 도구 호출 태그는 답 청크에서 뺀다.

        생각 글 청크는 content 가 비어 있고 additional_kwargs["reasoning_delta"]에 글을 담는다.
        이 청크는 화면에 보여 주기 위한 것이라 최종 메시지에 합치지 않는다(graph.stream_model 참고).
        마지막 청크에는 일반 응답과 동일한 내용과 도구 호출 정보, 그리고 전체 생각 글(reasoning)을 담는다.
        """
        payload = self.build_payload(messages, tools=kwargs.get("tools"), stream=True,
                                     stop_without_tool_call=kwargs.get("stop_without_tool_call", False))

        guard = ScreenTextGuard(skip_think=self.enable_thinking)
        data = None
        with requests.post(self.url, json=payload, timeout=self.timeout, stream=True) as response:
            response.raise_for_status()
            for event, body in iter_sse_events(response):
                if event == "delta":
                    thought, visible = guard.split(body.get("text", ""))
                    if thought:
                        yield ChatGenerationChunk(message=AIMessageChunk(
                            content="", additional_kwargs={"reasoning_delta": thought}))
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

        msg = self.to_message(data, calls_in_question(messages) + 1)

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
