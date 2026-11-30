"""KAVA 에이전트 HTTP 요청, 응답 본문 스키마."""
from typing import Literal

from kava.eval.vlm_prompt import MAX_IMAGES
from pydantic import BaseModel, ConfigDict, Field, model_validator


MAX_QUESTION_LENGTH = 2048 # 질문 길이의 상한.
MAX_IMAGE_ID_LENGTH = 200 # mac OS의 파일 이름 길이 제한(255)에 따른 image_id 길이 상한.
# 한 대화에 넣을 수 있는 입력 이미지 수. 학습 데이터의 입력 이미지는 3장까지이고(kava.data.vlm.MAX_IMAGES_PER_ROW),
# zoom_in 의 image 인자도 1~3이다. 추론 서버의 이미지 한도(입력 이미지와 확대본 합계, KAVA_MAX_IMAGES)가 더 작으면 그 값을 따른다
MAX_INPUT_IMAGES = min(3, MAX_IMAGES)


class ImageSelector(BaseModel):
    """이번 턴에서 볼 이미지 한 장을 지목한다. POST /v1/assets가 돌려준 image_id를 그대로 쓴다."""
    image_id: str = Field(min_length=1, max_length=MAX_IMAGE_ID_LENGTH)


class TurnRequest(BaseModel):
    """POST /v1/sessions/{session_id}/turns 요청 본문"""
    # 모르는 필드는 거절한다. 예전 필드(image, clear_image)를 보낸 요청이 이미지 없이 조용히 처리되지 않게 한다
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1, max_length=128)
    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)
    # 이번 턴에 볼 이미지들(넣은 순서). 비우면 지금 붙은 이미지를 이어 쓰고, 다른 이미지들을 주면 새 대화로 시작한다
    images: list[ImageSelector] = Field(default_factory=list, max_length=MAX_INPUT_IMAGES)
    clear_images: bool = False

    @model_validator(mode="after")
    def check_question_not_blank(self) -> "TurnRequest":
        """공백만 있는 질문을 거른다."""
        if not self.question.strip():
            raise ValueError("질문이 비어 있습니다.")
        return self

    @model_validator(mode="after")
    def check_images_are_distinct(self) -> "TurnRequest":
        """같은 이미지를 두 번 넣은 요청을 거른다."""
        ids = [image.image_id for image in self.images]
        if len(set(ids)) != len(ids):
            raise ValueError("같은 이미지를 두 번 넣을 수 없습니다.")
        return self

    @property
    def image_ids(self) -> list[str]:
        return [image.image_id for image in self.images]


class ActiveImage(BaseModel):
    """지금 대화에 사용되는 이미지 한 장."""
    image_id: str
    kind: str | None # 아직 분류되지 않았으면 null


class TurnResponse(BaseModel):
    """POST /v1/sessions/{session_id}/turns 응답 본문"""
    session_id: str
    answer: str
    turn_count: int
    history_reset: bool
    active_images: list[ActiveImage] # 넣은 순서. 이미지가 없으면 빈 목록


class MessageOut(BaseModel):
    """조회 응답에 실리는 한 발화."""
    role: Literal["user", "assistant"]
    content: str


class SessionResponse(BaseModel):
    """GET /v1/sessions/{session_id} 응답 본문"""
    session_id: str
    turn_count: int
    messages: list[MessageOut]
    active_images: list[ActiveImage]
    has_ocr_cache: bool # OCR 원문은 싣지 않고 있고 없음만 알린다


class DeleteResponse(BaseModel):
    """DELETE /v1/sessions/{session_id} 응답 본문"""
    session_id: str
    deleted: bool


class AssetResponse(BaseModel):
    """POST /v1/assets 응답 본문"""
    image_id: str


def to_active_images(images) -> list[ActiveImage]:
    """한 턴의 결과(TurnView)나 대화 조회 결과(ConversationView)의 이미지 목록을 ActiveImage 목록으로 바꾼다.

    그래프에서 종류가 정해지지 않으면 빈 문자열("")이지만, 프론트엔드에서 그대로 렌더링되지 않게 None으로 바꾼다."""
    return [ActiveImage(image_id=image.img_id, kind=image.img_kind or None) for image in images]
