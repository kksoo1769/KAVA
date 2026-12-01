"""대화 상태와 에이전트 그래프를 연결."""
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from kava_api.assets import AssetStore
from kava_api.dependencies import DEFAULT_RECURSION_LIMIT, AgentDependencies
from kava_api.domain import AttachedImage, ConversationState, Message, OcrCache, ReasoningStep, ToolStep, TraceStep
from kava_api.errors import KAVAError, UpstreamFailure
from kava_api.graph import build_agent_graph
from kava_api.graph_state import ImageState, ImgKind, carry_over, image_state, initial_state
from kava_api.routing import PROGRESS_LABELS
from kava_api.tools import display_result, error_of


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ImageFindings:
    """한 턴에서 이미지 한 장에 대해 알아낸 값. 다음 턴에 이어 쓴다."""
    kind: ImgKind
    ocr_cache: OcrCache | None # 문서 모드 OCR 이 성공한 적이 없으면 None

@dataclass(frozen=True, slots=True)
class TurnResult:
    """한 턴의 결과 중 다음 턴에 필요한 값들."""
    answer: str
    images: list[ImageFindings] # 대화에 붙은 이미지와 같은 순서
    trace: list[TraceStep] # 답을 만든 생각 과정(생각 글과 도구 사용). 일어난 순서대로

# Progress와 Delta는 스트림에서 전달할 값 하나만 담는다
@dataclass(frozen=True, slots=True)
class Progress:
    """지금 어떤 단계가 진행 중인지 알리는 값. 문구는 routing.PROGRESS_LABELS에서 온다."""
    label: str

@dataclass(frozen=True, slots=True)
class Delta:
    """화면에 이어 붙일 답변 조각."""
    text: str

@dataclass(frozen=True, slots=True)
class ReasoningDelta:
    """화면의 생각 과정에 이어 붙일 생각 글 조각."""
    text: str

@dataclass(frozen=True, slots=True)
class ToolStart:
    """모델이 도구를 불렀다는 알림. 실행하기 전에 보낸다."""
    call_id: str
    name: str
    args: dict

@dataclass(frozen=True, slots=True)
class ToolEnd:
    """도구 실행이 끝났다는 알림과 그 결과."""
    call_id: str
    name: str
    ok: bool
    result: str
    image_id: str # zoom_in 확대본의 자산 id(없으면 "")

# 그래프가 한 턴 동안 화면에 보내는 값들
type StreamItem = Progress | Delta | ReasoningDelta | ToolStart | ToolEnd

def to_graph_messages(messages: list[Message], question: str) -> list:
    """저장된 대화 뒤에 이번 질문을 붙이고 LangChain 메시지로 변환."""
    converted = []
    for msg in messages:
        if msg.role == "user":
            converted.append(HumanMessage(msg.content))
        else:
            converted.append(AIMessage(msg.content))
    converted.append(HumanMessage(question))
    return converted

def to_image_state(image: AttachedImage) -> ImageState:
    """대화에 붙은 이미지 한 장을 그래프의 이미지 상태로 바꾼다."""
    if image.ocr_cache is None:
        return image_state(image.ref.path, image.kind)
    return image_state(image.ref.path, image.kind, ocr_cache=image.ocr_cache.text, ocr_done=True)

def to_findings(image: ImageState) -> ImageFindings:
    """그래프가 끝난 뒤의 이미지 상태에서 다음 턴에 이어 쓸 값을 뽑는다."""
    ocr_cache = OcrCache(image["ocr_cache"]) if image["ocr_done"] else None
    return ImageFindings(kind=image["kind"], ocr_cache=ocr_cache)

def extract_answer(final_state: dict, *, sent: int = 0) -> str:
    """이번 턴에 생성된 메시지에서 최종 답변을 추출."""
    messages = final_state.get("messages") or []
    for msg in reversed(messages[sent:]):
        if not isinstance(msg, AIMessage):
            continue # 사람의 질문과 도구 결과는 제외한다
        if msg.tool_calls:
            continue # 도구 호출을 요청한 중간 메시지는 제외한다
        content = msg.content
        if isinstance(content, str) and content.strip():
            return content.strip()
    raise UpstreamFailure("답변을 생성하지 못하였습니다.")

def build_trace(messages: list, image_ids: dict[str, str]) -> list[TraceStep]:
    """이번 턴에 생성된 메시지에서 생각 과정(생각 글과 도구 사용)을 일어난 순서대로 뽑는다.

    화면에 실시간으로 보낸 조각이 아니라 그래프 상태의 메시지에서 만들어, 저장하는 값이 서버가 확정한 값과 같게 한다.
    image_ids 는 확대본 경로에서 자산 id로 가는 표다(GraphBackend.image_id 가 채운다).
    """
    # 도구 결과는 호출 번호(tool_call_id)로 찾는다. 번호는 질문마다 새로 매기므로 이번 턴 안에서는 겹치지 않는다
    results = {msg.tool_call_id: msg for msg in messages if isinstance(msg, ToolMessage)}
    steps = []
    for msg in messages:
        if not isinstance(msg, AIMessage):
            continue
        reasoning = (msg.additional_kwargs.get("reasoning") or "").strip()
        if reasoning:
            steps.append(ReasoningStep(text=reasoning))
        for call in msg.tool_calls:
            result = results.get(call["id"])
            if result is None:
                continue # 실행되지 않은 호출(도구 없이 다시 만든 답에 섞인 호출)은 남기지 않는다
            image_path = result.additional_kwargs.get("image", "")
            steps.append(ToolStep(
                call_id=call["id"],
                name=call["name"],
                args=call["args"],
                result=display_result(result.content),
                ok=error_of(result.content) is None,
                image_id=image_ids.get(image_path, ""),
            ))
    return steps

class GraphBackend:
    """컴파일한 그래프를 턴 단위로 실행."""
    def __init__(
        self,
        deps: AgentDependencies,
        *,
        recursion_limit: int = DEFAULT_RECURSION_LIMIT,
        assets: AssetStore | None = None,
    ) -> None:
        self._graph = build_agent_graph(deps)
        self._recursion_limit = recursion_limit
        # zoom_in 확대본을 웹에서 볼 수 있게 올릴 자산 저장소. 없으면(테스트용 조립) 확대본을 올리지 않는다
        self._assets = assets

    def image_id(self, image_path: str, image_ids: dict[str, str]) -> str:
        """확대본을 자산 저장소에 올리고 id를 돌려준다. 같은 턴에서 이미 올린 확대본은 다시 올리지 않는다.

        확대본은 runs/zoom 에 있어 웹이 바로 볼 수 없으므로, 업로드 이미지와 같은 저장소에 복사해 id를 붙인다.
        올리지 못해도 답은 계속 만들어야 하므로 로그만 남기고 "" 를 돌려준다.
        """
        if not image_path or self._assets is None:
            return ""
        if image_path not in image_ids:
            try:
                ref = self._assets.save(Path(image_path).name, Path(image_path).read_bytes())
                image_ids[image_path] = ref.id
            except (KAVAError, OSError) as exc:
                logger.warning("확대본을 자산 저장소에 올리지 못했다 %s: %s", image_path, exc)
                image_ids[image_path] = ""
        return image_ids[image_path]

    def to_stream_item(self, event: dict, image_ids: dict[str, str]) -> StreamItem:
        """그래프 노드가 보낸 이벤트(graph.send_event)를 화면에 보낼 값으로 바꾼다."""
        if event["type"] == "answer":
            return Delta(event["text"])
        if event["type"] == "reasoning":
            return ReasoningDelta(event["text"])
        if event["type"] == "tool_start":
            return ToolStart(call_id=event["call_id"], name=event["name"], args=event["args"])
        if event["type"] == "tool_end":
            return ToolEnd(
                call_id=event["call_id"],
                name=event["name"],
                ok=event["ok"],
                result=event["result"],
                image_id=self.image_id(event["image_path"], image_ids),
            )
        raise ValueError(f"모르는 이벤트 종류: {event['type']}")

    async def stream_turn(
        self,
        state: ConversationState,
        question: str,
    ) -> AsyncIterator[StreamItem | TurnResult]:
        """진행 단계, 답변 조각, 생각 과정 이벤트를 전달한 뒤 최종 결과를 반환.

        대화에 붙은 이미지(state.images)와 그 이미지에서 이미 알아낸 값을 그래프에 넘긴다.
        values는 최종 상태에, debug는 진행 단계에, custom은 화면용 답변과 생각 과정에 사용한다.
        """
        graph_input = initial_state(
            to_graph_messages(state.messages, question),
            [to_image_state(image) for image in state.images],
        )
        sent = len(graph_input["messages"])

        final_state: dict = {}
        last_label = ""
        image_ids: dict[str, str] = {} # 이번 턴에 올린 확대본: 경로에서 자산 id로
        try:
            async for mode, payload in self._graph.astream(
                graph_input,
                stream_mode=["values", "debug", "custom"],
                config={"recursion_limit": self._recursion_limit},
            ):
                if mode == "values":
                    final_state = payload
                elif mode == "custom":
                    yield self.to_stream_item(payload, image_ids)
                elif mode == "debug" and payload["type"] == "task":
                    node_name = payload["payload"]["name"]
                    label = PROGRESS_LABELS.get(node_name, "")
                    # 등록되지 않았거나 직전과 같은 진행 문구는 보내지 않는다
                    if label != "" and label != last_label:
                        last_label = label
                        yield Progress(label)
        except KAVAError:
            raise
        except Exception as exc:
            # 내부 원인은 로그에만 남고 HTTP 응답에는 고정 문구가 사용된다
            raise UpstreamFailure(f"그래프 실행이 실패하였습니다: {type(exc).__name__}: {exc}") from exc

        # 최종 답변과 생각 과정은 델타가 아닌 그래프 상태에서 가져온다
        new_messages = (final_state.get("messages") or [])[sent:]
        yield TurnResult(
            answer=extract_answer(final_state, sent=sent),
            images=[to_findings(image) for image in carry_over(final_state)],
            trace=build_trace(new_messages, image_ids),
        )

    async def run_turn(self, state: ConversationState, question: str) -> TurnResult:
        """스트림에서 진행 정보와 답변 조각을 제외한 최종 결과만 반환."""
        async for item in self.stream_turn(state, question):
            if isinstance(item, TurnResult):
                return item
        raise UpstreamFailure("답변을 만들지 못했습니다.")
