"""한 턴 동안 graph가 들고 다니는 상태."""
from typing import Annotated, Literal

from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

type TaskType = Literal["", "text-only", "natural", "reading"]
type ImgKind = Literal["", "photo", "table", "document", "chart"]

# OCR 글자를 붙이는 이미지 종류
READING_KINDS = ("document", "table")


class ImageState(TypedDict):
    """입력 이미지 한 장의 상태. 종류와 OCR 결과는 이전 턴에서 이어 받는다."""
    path: str
    kind: ImgKind        # 아직 분류하지 않았으면 ""
    ocr_cache: str       # 문서, 표 이미지의 OCR 글자(없으면 "")
    ocr_done: bool       # 문서 모드 OCR 이 성공했는가(성공했으면 다음 턴에 다시 돌리지 않는다)


class TurnGraphState(TypedDict):
    messages: Annotated[list, add_messages]
    images: list[ImageState]   # 입력 이미지들(사용자가 넣은 순서). 텍스트 질문이면 빈 목록
    task_type: TaskType
    # 이번 턴에 돌린 OCR 세 모드의 결과. images 와 같은 순서이고, OCR 을 돌리지 않은 이미지는 빈 dict 다
    ocr_document: list[dict]
    ocr_numeric_acc: list[dict]
    ocr_numeric_fast: list[dict]


def image_state(path: str, kind: ImgKind = "", ocr_cache: str = "", ocr_done: bool = False) -> ImageState:
    return {"path": path, "kind": kind, "ocr_cache": ocr_cache, "ocr_done": ocr_done}


def needs_ocr(image: ImageState) -> bool:
    """이번 턴에 OCR 을 돌려야 하는 이미지인가: 문서나 표이고, 아직 OCR 글자도 성공 기록도 없다."""
    return image["kind"] in READING_KINDS and not image["ocr_cache"] and not image["ocr_done"]


def initial_state(messages: list, images: list[ImageState] | None = None) -> TurnGraphState:
    return {
        "messages": messages,
        "images": list(images or []),
        "task_type": "",
        "ocr_document": [],
        "ocr_numeric_acc": [],
        "ocr_numeric_fast": [],
    }


def carry_over(state: TurnGraphState) -> list[ImageState]:
    """다음 턴에 이어 받을 이미지 상태(종류와 OCR 결과)."""
    return [dict(image) for image in state["images"]]
