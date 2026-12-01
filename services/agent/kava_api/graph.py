"""에이전트 그래프를 구성."""
import logging
from functools import partial

from kava.eval.vlm_prompt import MAX_IMAGES
from kava.tooling import observation_image
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, message_chunk_to_message
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import tools_condition

from kava_api.adapters.klava import KLaVAError
from kava_api.adapters.screen import THINK_OVERFLOW_MESSAGE
from kava_api.dependencies import AgentDependencies
from kava_api.graph_state import READING_KINDS, ImageState, TurnGraphState, needs_ocr
from kava_api.ocr_merge import merge_ocr_results, render_ocr
from kava_api.chart import crop_chart
from kava_api.prompts import GENERAL_SYSTEM, ROUTER_PROMPT, build_ocr_prompt
from kava_api.question import messages_of_question
from kava_api.tools import (
    IMAGE_TOOLS, LIMIT_ERROR_KIND, MAX_TOOL_CALLS, TEXT_TOOLS, broken_call_output, display_result, error_kind_of, error_of,
    image_limit_output, limit_output,
    result_text, run_tool,
)
from kava_api.routing import (
    NODE_OCR_DOC,
    NODE_OCR_MERGE,
    NODE_OCR_NUM_ACC,
    NODE_OCR_NUM_FAST,
    NODE_IMAGE,
    NODE_IMAGE_TOOLS,
    NODE_ROUTER,
    NODE_TEXT,
    NODE_TEXT_TOOLS,
    get_task,
    nodes_for_task,
    to_img_kind,
)

logger = logging.getLogger(__name__)


def build_agent_graph(deps: AgentDependencies):
    """그래프 구조를 만들고 컴파일."""
    # LangGraph가 state만 넘기므로 deps를 미리 연결한다
    bind = lambda node: partial(node, deps=deps)

    builder = StateGraph(TurnGraphState)

    builder.add_node(NODE_ROUTER, bind(router))
    builder.add_node(NODE_TEXT, bind(text))
    builder.add_node(NODE_TEXT_TOOLS, run_tools)
    builder.add_node(NODE_OCR_DOC, bind(ocr_doc))
    builder.add_node(NODE_OCR_NUM_ACC, bind(ocr_num_acc))
    builder.add_node(NODE_OCR_NUM_FAST, bind(ocr_num_fast))
    builder.add_node(NODE_OCR_MERGE, ocr_merge)
    builder.add_node(NODE_IMAGE, bind(image))
    builder.add_node(NODE_IMAGE_TOOLS, run_image_tools)

    builder.add_edge(START, NODE_ROUTER)
    builder.add_conditional_edges(
        NODE_ROUTER,
        routing_task,
        [NODE_TEXT, NODE_OCR_DOC, NODE_OCR_NUM_ACC, NODE_OCR_NUM_FAST, NODE_IMAGE],
    )
    # text-only 경로는 KLaVA-2가 /chat 으로 답하며 도구 호출과 결과 반영을 반복한다(ReAct)
    builder.add_conditional_edges(
        NODE_TEXT,
        tools_condition,
        {"tools": NODE_TEXT_TOOLS, END: END},
    )
    builder.add_edge(NODE_TEXT_TOOLS, NODE_TEXT)
    # 문서, 표 경로는 OCR 세 모드를 함께 돌리고 합친 뒤, OCR 글자를 붙여 이미지 노드로 간다
    builder.add_edge([NODE_OCR_DOC, NODE_OCR_NUM_ACC, NODE_OCR_NUM_FAST], NODE_OCR_MERGE) # Apple Vision OCR tool(document, accurate, fast) fan-in
    builder.add_edge(NODE_OCR_MERGE, NODE_IMAGE)
    # 이미지 경로도 도구 호출과 결과 반영을 반복한다(ReAct)
    builder.add_conditional_edges(
        NODE_IMAGE,
        tools_condition,
        {"tools": NODE_IMAGE_TOOLS, END: END},
    )
    builder.add_edge(NODE_IMAGE_TOOLS, NODE_IMAGE)

    return builder.compile()

def send_event(event: dict) -> None:
    """화면에 보낼 이벤트 하나를 스트림으로 전달. graph_backend 가 event["type"]을 보고 나눈다.

    테스트처럼 노드 함수를 그래프 밖에서 직접 부르면 보낼 곳이 없으므로 그냥 넘어간다.
    """
    try:
        writer = get_stream_writer()
    except RuntimeError:
        return
    writer(event)

def emit(text: str) -> None:
    """화면에 표시할 답변 조각을 스트림으로 전달."""
    if text:
        send_event({"type": "answer", "text": text})

def emit_reasoning(text: str) -> None:
    """화면의 생각 과정에 표시할 생각 글 조각을 스트림으로 전달."""
    if text:
        send_event({"type": "reasoning", "text": text})

def router(state: TurnGraphState, deps: AgentDependencies) -> dict:
    """입력 이미지마다 종류를 분류해 실행 경로를 선택.

    이전 턴에서 분류한 이미지는 다시 확인하지 않으며 내부 분류 결과는 화면에 보내지 않는다.
    분류에 실패한 이미지는 사진처럼 다루고(natural), 그 결과는 기억하지 않아 다음 턴에 다시 분류한다.
    """
    images = []
    kinds = []
    for image in state["images"]:
        kind = image["kind"] or classify(image["path"], deps)
        images.append({**image, "kind": kind})
        kinds.append(kind or "photo")
    return {"task_type": get_task(kinds), "images": images}

def classify(img_path: str, deps: AgentDependencies) -> str:
    """이미지 한 장의 종류(photo, chart, document, table). 분류에 실패하면 ""."""
    try:
        # 분류는 한 단어로 답하게 학습한 내부 단계라 think를 끈다(켜면 8토큰 안에 추론이 끝나지 않는다)
        answer = deps.klava.generate(img_path, ROUTER_PROMPT, temperature=0, max_new_tokens=8,
                                     enable_thinking=False)
    except KLaVAError:
        return ""
    return to_img_kind(answer)

def routing_task(state: TurnGraphState) -> list[str]:
    return nodes_for_task(state["task_type"], any(needs_ocr(image) for image in state["images"]))

def run_ocr(state: TurnGraphState, deps: AgentDependencies, mode: str) -> list[dict]:
    """OCR 이 필요한 이미지마다 한 모드를 돌린다. 결과는 images 와 같은 순서이고, 돌리지 않은 이미지는 빈 dict 다."""
    return [deps.ocr.run(mode, image["path"]) if needs_ocr(image) else {} for image in state["images"]]

def ocr_doc(state: TurnGraphState, deps: AgentDependencies) -> dict:
    return {"ocr_document": run_ocr(state, deps, "document")}

def ocr_num_acc(state: TurnGraphState, deps: AgentDependencies) -> dict:
    return {"ocr_numeric_acc": run_ocr(state, deps, "numeric-accurate")}

def ocr_num_fast(state: TurnGraphState, deps: AgentDependencies) -> dict:
    return {"ocr_numeric_fast": run_ocr(state, deps, "numeric-fast")}

def ocr_merge(state: TurnGraphState) -> dict:
    """OCR 을 돌린 이미지마다 세 결과를 합쳐 OCR 글자를 만든다. 문서 모드가 성공해야 다음 턴에 다시 돌리지 않는다."""
    images = []
    for index, image in enumerate(state["images"]):
        if needs_ocr(image):
            document = state["ocr_document"][index]
            merged = merge_ocr_results(document, state["ocr_numeric_acc"][index], state["ocr_numeric_fast"][index])
            image = {**image, "ocr_cache": render_ocr(merged), "ocr_done": bool(document)}
        images.append(image)
    return {"images": images}

def text(state: TurnGraphState, deps: AgentDependencies) -> dict:
    """텍스트 질문에 답한다. 학습 데이터의 두 텍스트 형식 가운데 질문에 맞는 쪽으로 보낸다(2026-11-29).

    이번 질문의 첫 응답은 학습 도구 행 형식(system 없음, 도구 정의, think 켬)으로 받고 화면에는 바로 보내지 않는다.
    모델이 도구를 부르면 그 응답을 그대로 쓰고, 도구 결과를 받은 뒤의 응답도 같은 형식으로 만든다.
    도구를 부르지 않으면 그 응답은 버리고 학습 일반 행 형식(GENERAL_SYSTEM, 도구 없음)으로 다시 만든다.
    도구 정의가 붙으면 모델이 일반 질문에도 짧게 답하기 때문이다(답 길이 중앙값 82자 대 699자).
    버릴 첫 응답을 끝까지 만들지 않도록, 서버가 생각이 끝난 뒤 도구를 부르지 않는 답으로 정해진 순간 멈추게 한다.
    think 를 켠 첫 응답의 도구 판단은 도구가 필요한 문항 110/111, 필요 없는 문항 70/75 로 정확했다.
    """
    messages = state["messages"]
    if went_over_call_limit(messages):
        return {"messages": [answer_without_tools(deps, messages)]}
    if any(isinstance(msg, ToolMessage) for msg in messages_of_question(messages)):
        # 이미 도구 결과를 받았다: 학습 도구 행처럼 같은 형식으로 이어서 답한다
        return {"messages": [stream_model(deps, messages)]}
    first = stream_model(deps, messages, show=False, stop_without_tool_call=True)
    if first.tool_calls or first.content == THINK_OVERFLOW_MESSAGE:
        # 이 응답을 쓰기로 정해졌으니, 숨겨 두었던 생각 글을 한 번에 보내고
        # 도구 호출 앞의 짧은 안내 글이나 생각이 넘친 안내를 화면에 보낸다
        emit_reasoning(first.additional_kwargs.get("reasoning", ""))
        emit(first.content)
        return {"messages": [first]}
    general = [SystemMessage(content=GENERAL_SYSTEM)] + messages
    return {"messages": [stream_model(deps, general, tools=[])]}

def image(state: TurnGraphState, deps: AgentDependencies) -> dict:
    """KLaVA-2가 이미지를 보고, 필요하면 zoom_in 같은 도구를 불러 답한다.

    학습 데이터의 이미지 행처럼 system 메시지 없이 보내고, 입력 이미지는 첫 user 메시지에 붙인다.
    라우터가 문서나 표로 나눈 이미지가 있으면 이번 질문에 그 이미지들의 OCR 글자를 붙이고,
    차트로 나눈 이미지는 차트 영역만 잘라 낸 이미지를 넣는다.
    """
    messages = state["messages"]
    evidence = ocr_evidence(state["images"])
    if evidence is not None:
        messages = with_ocr_evidence(messages, evidence)
    messages = with_input_images(messages, answer_images(state))
    if went_over_call_limit(messages):
        return {"messages": [answer_without_tools(deps, messages)]}
    return {"messages": [stream_model(deps, messages, tools=IMAGE_TOOLS)]}


# 도구 없이 다시 만든 마지막 답에도 도구 호출만 있고 답 글이 없을 때 화면에 보낼 안내
CALL_LIMIT_FALLBACK = "도구를 너무 많이 불러 답을 마치지 못했습니다. 질문을 나누어 다시 물어봐 주세요."

def went_over_call_limit(messages: list) -> bool:
    """이번 질문에서 도구 호출 한도를 넘겨 부른 적이 있는지(한도 오류 결과를 받았는지)."""
    for msg in messages_of_question(messages):
        if isinstance(msg, ToolMessage) and error_kind_of(msg.content) == LIMIT_ERROR_KIND:
            return True
    return False

def answer_without_tools(deps: AgentDependencies, messages: list) -> AIMessage:
    """도구 호출 한도를 넘긴 뒤의 마지막 답. 도구 정의를 빼고 지금까지 받은 결과로 답하게 한다.

    한도 오류를 받고도 모델이 계속 도구를 부르면 그래프 실행 단계 한도에 걸려 턴이 실패했다(2026-11-29).
    도구 정의를 빼도 모델이 <tool_call> 을 쓸 수 있으므로, 그런 호출은 실행하지 않고 버려 여기서 턴을 끝낸다.
    """
    answer = stream_model(deps, messages, tools=[])
    if not answer.tool_calls:
        return answer
    logger.warning("도구 없이 만든 마지막 답에도 도구 호출이 %d개 있어 버렸다", len(answer.tool_calls))
    if answer.content.strip():
        # 생각 과정에 남기도록 생각 글은 그대로 둔다
        return AIMessage(content=answer.content, additional_kwargs={"reasoning": answer.additional_kwargs.get("reasoning", "")})
    emit(CALL_LIMIT_FALLBACK)
    return AIMessage(content=CALL_LIMIT_FALLBACK)


# 여러 장일 때 OCR 글자 앞에 붙이는 이미지 이름. 학습 데이터의 질문도 "첫 번째 이미지"처럼 부른다
ORDINALS = ("첫 번째", "두 번째", "세 번째")

def ocr_evidence(images: list[ImageState]) -> str | None:
    """이번 질문에 붙일 OCR 글자. 문서나 표 이미지가 없으면 None(OCR 글자를 붙이지 않는다).

    한 장이면 그 이미지의 OCR 글자를 그대로 쓴다. 여러 장이면 문서나 표 이미지마다 "[첫 번째 이미지]"처럼
    몇 번째 이미지인지 적고 그 아래에 OCR 글자를 적는다. 어느 이미지에서도 글자를 읽지 못했으면 빈 글자다.
    """
    reading = [(index, image) for index, image in enumerate(images) if image["kind"] in READING_KINDS]
    if not reading:
        return None
    if len(images) == 1:
        return images[0]["ocr_cache"]
    if not any(image["ocr_cache"].strip() for _, image in reading):
        return ""
    parts = []
    for index, image in reading:
        text = image["ocr_cache"].strip() or "(글자를 읽지 못했습니다)"
        parts.append(f"[{ORDINALS[index]} 이미지]\n{text}")
    return "\n\n".join(parts)

def answer_images(state: TurnGraphState) -> list[str]:
    """답하는 노드와 zoom_in 이 쓸 입력 이미지들. 차트는 차트 영역만 잘라 낸 이미지를 쓴다(좌표도 그 이미지 기준)."""
    paths = []
    for image in state["images"]:
        paths.append(crop_chart(image["path"]) if image["kind"] == "chart" else image["path"])
    return paths

def with_ocr_evidence(messages: list, evidence: str) -> list:
    """이번 질문(마지막 사용자 메시지)에 OCR 글자를 붙인 메시지 목록(원래 목록은 바꾸지 않는다).

    앞 턴의 질문은 그대로 둔다.
    """
    out = list(messages)
    for index in range(len(out) - 1, -1, -1):
        msg = out[index]
        if isinstance(msg, HumanMessage):
            out[index] = HumanMessage(content=build_ocr_prompt(evidence, msg.content),
                                      additional_kwargs=msg.additional_kwargs)
            break
    return out

def with_input_images(messages: list, img_paths: list[str]) -> list:
    """첫 사용자 메시지에 입력 이미지들을 붙인 메시지 목록(원래 목록은 바꾸지 않는다).

    학습처럼 이미지는 대화의 첫 user 메시지에 둔다. 추론 서버가 그 자리에 이미지 자리를 넣고,
    여러 장이면 "Picture 1:", "Picture 2:"처럼 번호를 붙인다(학습 로더와 같다).
    """
    out = list(messages)
    for index, msg in enumerate(out):
        if isinstance(msg, HumanMessage):
            out[index] = HumanMessage(content=msg.content, additional_kwargs={**msg.additional_kwargs, "images": list(img_paths)})
            break
    return out

def stream_model(deps: AgentDependencies, messages: list, tools: list | None = None, show: bool = True,
                 stop_without_tool_call: bool = False) -> AIMessage:
    """텍스트 모델의 청크를 화면으로 보내고, 도구 호출 정보가 담긴 최종 메시지를 돌려준다.

    tools 를 주면 이번 요청에 보낼 도구 묶음을 바꾼다(주지 않으면 텍스트 모델에 묶어 둔 도구를 쓴다. 빈 목록이면 도구 없이 보낸다).
    show 가 거짓이면 청크를 화면에 보내지 않고 최종 메시지만 만든다.
    stop_without_tool_call 이면 서버가 도구를 부르지 않는 답으로 정해진 순간 생성을 멈춘다(그 답은 끝까지 만든 것이 아니다).
    """
    kwargs = {"tools": tools} if tools is not None else {}
    if stop_without_tool_call:
        kwargs["stop_without_tool_call"] = True

    # 도구 호출 정보가 유지되도록 문자열이 아닌 청크를 병합한다
    merged = None

    for chunk in deps.text_model.stream(messages, **kwargs):
        thought = chunk.additional_kwargs.get("reasoning_delta", "")
        if thought:
            # 생각 글 조각은 화면에만 보낸다. 전체 생각 글은 마지막 청크의 reasoning 에 따로 오므로 합치지 않는다
            if show:
                emit_reasoning(thought)
            continue

        if show and isinstance(chunk.content, str):
            emit(chunk.content)

        if merged is None:
            merged = chunk
        else:
            merged = merged + chunk

    if merged is None:
        raise RuntimeError("텍스트 모델 스트림이 청크 없이 끝났습니다.")

    return message_chunk_to_message(merged)

def run_tools(state: TurnGraphState) -> dict:
    """텍스트 질문의 도구 호출을 실행한다."""
    return {"messages": execute_calls(state["messages"], TEXT_TOOLS)}

def run_image_tools(state: TurnGraphState) -> dict:
    """이미지 질문의 도구 호출(zoom_in 포함)을 실행한다. 모델에 준 것과 같은 도구 묶음으로 검사한다."""
    return {"messages": execute_calls(state["messages"], IMAGE_TOOLS, answer_images(state))}

def execute_calls(messages: list, tools: list[dict], img_paths: list[str] | None = None) -> list[ToolMessage]:
    """마지막 모델 메시지의 도구 호출을 차례로 실행하고 학습 형식의 결과 메시지를 만든다.

    질문 하나에서 MAX_TOOL_CALLS 번을 넘긴 호출은 실행하지 않고 한도 오류 결과를 돌려준다(L1).
    JSON으로 읽지 못한 호출도 실행하지 않고 오류 결과를 돌려준다(이 호출도 한도에 센다).
    오류 결과는 로그에 남기고, 바로 앞 결과와 같은 오류를 되풀이했는지도 함께 적는다.
    zoom_in 확대본은 결과 메시지의 additional_kwargs["image"]에 담아 다음 요청에서 그 결과 맨 앞에 넣게 한다.
    입력 이미지와 확대본을 합쳐 MAX_IMAGES 장을 넘기는 zoom_in 은 실행하지 않고 오류 결과를 돌려준다(L1).
    """
    question = messages_of_question(messages)
    earlier = [msg for msg in question if isinstance(msg, ToolMessage)]
    used = len(earlier)
    last_error = error_of(earlier[-1].content) if earlier else None
    # 이번 질문의 이미지 수: 입력 이미지들과 지금까지의 확대본
    img_paths = list(img_paths or [])
    images = len(img_paths) + sum(1 for msg in earlier if msg.additional_kwargs.get("image"))

    last = messages[-1]
    broken = last.additional_kwargs.get("broken_tool_calls", {})
    results = []
    for call in last.tool_calls:
        # 실행 전에 어떤 도구를 부르는지 화면에 알린다(검색처럼 오래 걸리는 도구도 있다)
        send_event({"type": "tool_start", "call_id": call["id"], "name": call["name"], "args": call["args"]})
        if used >= MAX_TOOL_CALLS:
            output = limit_output()
        elif call["id"] in broken:
            # JSON으로 읽지 못한 호출은 실행하지 않고 고쳐 부르도록 알린다
            output = broken_call_output()
        elif call["name"] == "zoom_in" and images >= MAX_IMAGES:
            output = image_limit_output()
        else:
            output = run_tool(call["name"], call["args"], tools=tools, img_paths=img_paths)
        used += 1
        content = result_text(call["name"], call["id"], output)

        error = error_of(content)
        if error is not None:
            logger.warning("도구 오류 결과: %s %s (같은 오류 반복: %s)", error[0], error[1], error == last_error)
        last_error = error

        extra = {}
        if error is None and observation_image(call["name"], output):
            extra["image"] = observation_image(call["name"], output)
            images += 1
        results.append(ToolMessage(content=content, tool_call_id=call["id"], name=call["name"], additional_kwargs=extra))

        # 실행 결과를 화면에 알린다. 확대본은 서버 파일 경로라서 graph_backend 가 자산 id로 바꿔 보낸다
        send_event({
            "type": "tool_end", "call_id": call["id"], "name": call["name"],
            "ok": error is None, "result": display_result(content), "image_path": extra.get("image", ""),
        })
    return results
