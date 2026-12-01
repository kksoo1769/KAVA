"""한 대화에서 들고 있어야 하는 값들."""
from dataclasses import dataclass, field
from typing import Literal

from kava_api.graph_state import ImgKind

type Role = Literal["user", "assistant"] # 사용자와 AI의 답변만 사용


@dataclass(frozen=True, slots=True)
class ReasoningStep:
    """답을 만드는 동안 모델이 쓴 생각 글 한 덩어리(모델을 한 번 부를 때마다 하나)."""
    text: str

@dataclass(frozen=True, slots=True)
class ToolStep:
    """답을 만드는 동안 모델이 부른 도구 한 번과 그 결과."""
    call_id: str # 질문마다 call_1, call_2 순서로 매기는 호출 번호
    name: str
    args: dict
    result: str # 화면에 보여 줄 결과 글(길면 줄인다)
    ok: bool # 오류 결과가 아니면 참
    image_id: str = "" # zoom_in 확대본을 자산 저장소에 올린 id(없으면 "")

# 생각 과정의 한 단계. 일어난 순서대로 목록에 담는다
type TraceStep = ReasoningStep | ToolStep

@dataclass(frozen=True, slots=True)
class Message:
    """대화의 한 메시지. assistant 메시지는 답을 만든 생각 과정(trace)을 함께 들고 있다."""
    role: Role
    content: str
    trace: tuple[TraceStep, ...] = ()

@dataclass(frozen=True, slots=True)
class ImageRef:
    """이미지 id와 그 경로."""
    id: str
    path: str

@dataclass(slots=True) # frozen=False: 속성값이 바뀜
class OcrCache:
    """OCR로 추출한 텍스트."""
    text: str

@dataclass(slots=True)
class AttachedImage:
    """대화에 붙은 입력 이미지 한 장과, 그 이미지에서 이미 알아낸 값(종류, OCR 글자)."""
    ref: ImageRef
    kind: ImgKind = ""
    ocr_cache: OcrCache | None = None

@dataclass(slots=True)
class ConversationState:
    """한 세션에서 정상적으로 완료된 대화 상태."""
    session_id: str
    messages: list[Message] = field(default_factory=list)
    images: list[AttachedImage] = field(default_factory=list) # 사용자가 넣은 순서

    @property
    def turn_count(self) -> int:
        """지금 history에 남아 있는 완결된 턴의 수. assistant의 발화 개수와 같음."""
        return sum(message.role == "assistant" for message in self.messages)

    @property
    def image_refs(self) -> list[ImageRef]:
        return [image.ref for image in self.images]

    def is_same_images(self, refs: list[ImageRef]) -> bool:
        """현재 대화에 붙은 이미지들과 같은 이미지를 같은 순서로 지목했는지 확인."""
        return bool(refs) and [ref.id for ref in refs] == [image.ref.id for image in self.images]

    def reset_context(self, *, refs: list[ImageRef]) -> None:
        """이미지 묶음이 바뀌면 대화와 이미지에서 알아낸 값을 모두 초기화한다.

        입력 이미지는 대화의 첫 질문에 붙는다(학습 형식). 그래서 이미지를 바꾸면 새 대화로 시작한다.
        """
        self.messages.clear() # 리스트 초기화
        self.images = [AttachedImage(ref=ref) for ref in refs]

    def append_turn(self, question: str, answer: str, *, max_turns: int, trace: list[TraceStep] | None = None) -> None:
        """<user, assistant> 완결된 한 턴을 기록하고, 오래된 턴은 쌍 단위로 버림.

        trace 는 화면에 다시 보여 주려고 저장할 뿐이고, 다음 턴에 모델에게 보내지는 않는다.
        """
        self.messages.extend([
            Message(role="user", content=question),
            Message(role="assistant", content=answer, trace=tuple(trace or [])),
        ])
        overflow = self.turn_count - max_turns
        if overflow > 0:
            del self.messages[:overflow * 2]
