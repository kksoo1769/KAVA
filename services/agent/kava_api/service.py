"""한 턴의 처리 흐름."""
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

from kava_api.assets import AssetStore
from kava_api.domain import ConversationState, ImageRef, Message, TraceStep
from kava_api.errors import UpstreamFailure
from kava_api.graph_backend import GraphBackend, StreamItem, TurnResult
from kava_api.graph_state import ImgKind
from kava_api.store import ConversationStore


@dataclass(frozen=True, slots=True)
class ImageView:
    """응답에 싣는 이미지 한 장. 서버 파일 경로는 담지 않는다."""
    img_id: str
    img_kind: ImgKind # 아직 분류하지 않았으면 ""

@dataclass(frozen=True, slots=True)
class TurnView:
    """한 턴의 요청에 대한 응답."""
    answer: str
    turn_count: int # 몇번째 턴인지
    history_reset: bool # 히스토리 리셋 여부
    images: list[ImageView] # 대화에 붙은 이미지(넣은 순서)
    trace: list[TraceStep] # 답을 만든 생각 과정(생각 글과 도구 사용)

@dataclass(frozen=True, slots=True)
class ConversationView:
    """대화 조회 응답. 내부 값(OCR 원문, 서버 파일 경로)은 담지 않는다."""
    session_id: str
    messages: list[Message]
    images: list[ImageView]
    has_ocr_cache: bool # 어느 이미지든 OCR 글자를 가지고 있는가
    turn_count: int

def image_views(state: ConversationState) -> list[ImageView]:
    return [ImageView(img_id=image.ref.id, img_kind=image.kind) for image in state.images]

class TurnService:
    """저장소 ConversationStore와 그래프를 한 턴에서 연결."""
    def __init__(
        self,
        store: ConversationStore,
        backend: GraphBackend,
        assets: AssetStore,
        max_turns: int,
        *,
        replay_size: int = 16,
        inference_ready: Callable[[], bool] | None = None,
    ) -> None:
        self._store = store
        self._backend = backend
        self._assets = assets
        self._max_turns = max_turns
        self._inference_ready = inference_ready
        self._replies: OrderedDict[tuple[str, str], TurnView] = OrderedDict()
        self._replay_size = replay_size

    @property
    def assets(self) -> AssetStore:
        """업로드 엔드포인트가 쓰는 자산 저장소."""
        return self._assets

    def inference_ready(self) -> bool:
        """추론 서버가 준비됐는지 확인. 확인 방법을 받지 않았으면(테스트용 조립) 준비된 것으로 본다."""
        return self._inference_ready is None or self._inference_ready()

    async def stream_turn(
        self,
        session_id: str,
        question: str,
        img_ids: list[str] | None = None,
        *,
        clear_images: bool = False,
        request_id: str | None = None,
    ) -> AsyncIterator[StreamItem | TurnView]:
        """한 턴을 처리하면서 진행 상황, 답변 조각, 생각 과정을 내고, 마지막에 결과를 낸다. 실패시 이전 상태로 되돌린다.

        img_ids 는 이번 턴에 볼 이미지들이다(넣은 순서). 지금 붙은 이미지들과 다르면 새 대화로 시작한다.
        """
        key = None if request_id is None else (session_id, request_id)
        if key is not None and key in self._replies:
            yield self._replies[key]
            return

        async with self._store.lease(session_id) as state:
            selected = [self._assets.resolve(img_id) for img_id in img_ids or []]
            attaching_new_images = bool(selected) and not state.is_same_images(selected)

            if attaching_new_images:
                history_reset = True
            elif clear_images:
                selected = []
                history_reset = True
            elif selected:
                # 붙어 있던 것과 같은 이미지들을 다시 지목한 경우. 위에서 파일을 확인했으니 그대로 이어 쓴다
                history_reset = False
            else:
                # 이미지를 지목하지 않은 후속 턴. 붙어 있던 이미지들이 아직 있는지 확인하고 이어 쓴다
                self._verify_attached(state)
                history_reset = False

            if history_reset:
                state.reset_context(refs=selected)

            view = None
            async for item in self._backend.stream_turn(state, question):
                if not isinstance(item, TurnResult):
                    yield item # 화면에 보낼 값은 그대로 전달한다
                    continue

                result: TurnResult = item
                for image, found in zip(state.images, result.images, strict=True):
                    image.kind = found.kind
                    image.ocr_cache = found.ocr_cache
                state.append_turn(question, result.answer, max_turns=self._max_turns, trace=result.trace)

                view = TurnView(
                    answer=result.answer,
                    turn_count=state.turn_count,
                    history_reset=history_reset,
                    images=image_views(state),
                    trace=result.trace,
                )
                yield view

            if view is None:
                raise UpstreamFailure("답변을 만들지 못했습니다.")

        # 같은 request_id 재요청에 실패한 턴을 성공처럼 되돌려준다.
        if key is not None:
            self._remember(key, view)

    async def run_turn(
        self,
        session_id: str,
        question: str,
        img_ids: list[str] | None = None,
        *,
        clear_images: bool = False,
        request_id: str | None = None,
    ) -> TurnView:
        """스트리밍이 없는 한 턴의 결과만 반환.

        stream_turn을 사용하되, 처리 중에 발생하는 진행 상황과 조각들을 무시하고 끝까지 처리 후 최종 TurnView만 확인해 반환한다."""
        view = None
        async for item in self.stream_turn(
            session_id, question, img_ids, clear_images=clear_images, request_id=request_id
        ):
            if isinstance(item, TurnView):
                view = item
        if view is None:
            raise UpstreamFailure("답변을 만들지 못했습니다.")
        return view

    async def get_conversation(self, session_id: str) -> ConversationView:
        """대화를 반환하고, 없으면 SessionNotFound를 예외로 뱉음."""
        state = await self._store.get(session_id)
        return ConversationView(
            session_id=state.session_id,
            messages=list(state.messages),
            images=image_views(state),
            has_ocr_cache=any(image.ocr_cache is not None for image in state.images), # 원문이 아니라 있고 없음만 알린다
            turn_count=state.turn_count,
        )

    async def delete_conversation(self, session_id: str) -> bool:
        """대화를 삭제하고, 삭제 여부를 반환."""
        return await self._store.delete(session_id)

    def _verify_attached(self, state: ConversationState) -> list[ImageRef]:
        """이어 쓰는 이미지들이 아직 디스크에 있는지 확인(없으면 AssetNotFound)."""
        return [self._assets.resolve(image.ref.id) for image in state.images]

    def _remember(self, key: tuple[str, str], view: TurnView) -> None:
        """같은 request_id 재요청에 돌려줄 응답을 최근 것만 남겨 기억."""
        self._replies[key] = view
        while len(self._replies) > self._replay_size:
            self._replies.popitem(last=False)
