"""세션 턴 처리, 조회, 삭제와 이미지 업로드 엔드포인트."""
import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Path, Request
from fastapi.responses import FileResponse, StreamingResponse
from starlette.datastructures import UploadFile

from kava_api.api_dependencies import ServiceDep
from kava_api.errors import (
    INTERNAL_DETAIL,
    AssetTooLarge,
    ForbiddenOrigin,
    InvalidRequest,
    KAVAError,
    LengthRequired,
    public_detail,
)
from kava_api.graph_backend import Delta, Progress, ReasoningDelta, ToolEnd, ToolStart
from kava_api.schemas import (
    AssetResponse,
    DeleteResponse,
    MessageOut,
    SessionResponse,
    TurnRequest,
    TurnResponse,
    to_active_images,
    to_trace_out,
)


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1", tags=["sessions"])

type SessionId = Annotated[str, Path(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]+$")]


@router.post("/sessions/{session_id}/turns", response_model=TurnResponse)
async def create_turn(session_id: SessionId, body: TurnRequest, service: ServiceDep) -> TurnResponse:
    """서비스(TurnService)를 호출해 한 턴을 처리하고 한 턴의 결과(TurnView)를 받아 답변과 현재 이미지 상태를 반환."""
    view = await service.run_turn(
        session_id,
        body.question,
        body.image_ids,
        clear_images=body.clear_images,
        request_id=body.request_id,
    )
    return TurnResponse(
        session_id=session_id,
        answer=view.answer,
        turn_count=view.turn_count,
        history_reset=view.history_reset,
        active_images=to_active_images(view.images),
        trace=to_trace_out(view.trace),
    )


def sse(event: str, data: dict) -> str:
    """SSE 한 프레임을 만든다. event 줄, data 줄, 그리고 빈 줄로 끝난다."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/sessions/{session_id}/turns/stream")
async def stream_turn(session_id: SessionId, body: TurnRequest, service: ServiceDep) -> StreamingResponse:
    """한 턴을 SSE로 전달. 완료 이벤트에는 전체 답변과 생각 과정을 담고 이후 오류는 이벤트로 처리.

    이벤트 종류: progress(진행 단계), delta(답변 조각), reasoning(생각 글 조각),
    tool_start(도구 호출), tool_end(도구 결과), done(최종 응답), error(오류).
    """
    async def gen() -> AsyncIterator[str]:
        # 세션 잠금이 스트림 소비 기간과 일치하도록 여기서 제너레이터를 소비한다
        try:
            async for item in service.stream_turn(
                session_id,
                body.question,
                body.image_ids,
                clear_images=body.clear_images,
                request_id=body.request_id,
            ):
                # 서비스가 반환한 순서대로 이벤트를 전달한다
                if isinstance(item, Progress):
                    yield sse("progress", {"label": item.label})
                    continue
                if isinstance(item, Delta):
                    # 델타에는 화면용 텍스트만 담는다
                    yield sse("delta", {"text": item.text})
                    continue
                if isinstance(item, ReasoningDelta):
                    yield sse("reasoning", {"text": item.text})
                    continue
                if isinstance(item, ToolStart):
                    yield sse("tool_start", {"call_id": item.call_id, "name": item.name, "args": item.args})
                    continue
                if isinstance(item, ToolEnd):
                    yield sse("tool_end", {
                        "call_id": item.call_id,
                        "name": item.name,
                        "ok": item.ok,
                        "result": item.result,
                        "image_id": item.image_id or None,
                    })
                    continue
                yield sse("done", TurnResponse(
                    session_id=session_id,
                    answer=item.answer,
                    turn_count=item.turn_count,
                    history_reset=item.history_reset,
                    active_images=to_active_images(item.images),
                    trace=to_trace_out(item.trace),
                ).model_dump())
        except KAVAError as exc:
            logger.warning("스트리밍 턴 실패 %s: %s(%s)", session_id, exc.code, exc.detail)
            yield sse("error", {"code": exc.code, "detail": public_detail(exc)})
        except Exception:
            # 내부 예외는 로그에만 남긴다
            logger.exception("스트리밍 턴에서 처리되지 않은 오류 %s", session_id)
            yield sse("error", {"code": "internal_error", "detail": INTERNAL_DETAIL})

    return StreamingResponse(gen(), media_type="text/event-stream", headers={
        # 프록시가 응답을 모으지 않도록 버퍼링을 끈다
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    })


@router.get("/sessions/{session_id}", response_model=SessionResponse)
async def read_session(session_id: SessionId, service: ServiceDep) -> SessionResponse:
    """확정된 대화를 반환. 없는 세션은 SessionNotFound(404)가 된다."""
    view = await service.get_conversation(session_id)
    return SessionResponse(
        session_id=view.session_id,
        turn_count=view.turn_count,
        messages=[
            MessageOut(role=message.role, content=message.content, trace=to_trace_out(message.trace))
            for message in view.messages
        ],
        active_images=to_active_images(view.images),
        has_ocr_cache=view.has_ocr_cache,
    )


@router.delete("/sessions/{session_id}", response_model=DeleteResponse)
async def delete_session(session_id: SessionId, service: ServiceDep) -> DeleteResponse:
    """세션을 멱등하게 삭제하고 처리 중이면 409를 반환."""
    deleted = await service.delete_conversation(session_id)
    return DeleteResponse(session_id=session_id, deleted=deleted)


# multipart 본문에서 이미지 앞뒤에 붙는 경계 문자열과 파트 헤더의 몫
MULTIPART_OVERHEAD_BYTES = 64 * 1024


def check_upload_origin(request: Request) -> None:
    """브라우저에서 온 업로드면 허용한 출처(KAVA_CORS_ORIGINS)의 페이지인지 확인한다.

    multipart 업로드는 CORS 사전 확인(preflight) 없이 바로 전송되므로, 검사하지 않으면 다른 사이트의
    페이지도 파일을 올릴 수 있다. Origin 헤더가 없는 요청(curl처럼 브라우저 밖에서 보낸 요청)은 받는다.
    """
    origin = request.headers.get("origin")
    if origin is not None and origin not in request.app.state.allowed_origins:
        raise ForbiddenOrigin(f"허용하지 않은 출처에서 보낸 업로드입니다: {origin}")


def check_upload_length(request: Request, max_bytes: int) -> None:
    """본문을 읽기 전에 Content-Length 헤더로 업로드 크기를 확인한다."""
    raw = request.headers.get("content-length")
    if raw is None or not raw.isdigit():
        raise LengthRequired("업로드 요청에는 Content-Length 헤더가 있어야 합니다.")
    if int(raw) > max_bytes + MULTIPART_OVERHEAD_BYTES:
        raise AssetTooLarge(f"이미지가 너무 큽니다. 최대 {max_bytes}바이트까지 올릴 수 있습니다.")


@router.post("/assets", response_model=AssetResponse, status_code=201)
async def create_asset(request: Request, service: ServiceDep) -> AssetResponse:
    """file 필드의 이미지를 저장하고 image_id를 반환.

    File() 인자로 받으면 FastAPI가 함수를 부르기 전에 본문 전체를 읽으므로, 요청을 직접 받아
    출처와 크기를 먼저 확인한 뒤에 폼을 읽는다. 이미지 검증과 파일 저장은 별도 스레드에서 처리한다.
    """
    check_upload_origin(request)
    check_upload_length(request, service.assets.max_bytes)
    async with request.form(max_files=1) as form: # 블록을 나가면 임시 파일을 닫는다
        upload = form.get("file")
        if not isinstance(upload, UploadFile):
            raise InvalidRequest("요청 형식이 올바르지 않습니다. file: 이미지 파일이 필요합니다.")
        contents = await upload.read()
        filename = upload.filename or "upload.png"
    ref = await asyncio.to_thread(service.assets.save, filename, contents)
    logger.info("이미지 업로드 완료: %s (%d바이트)", ref.id, len(contents))
    return AssetResponse(image_id=ref.id)


@router.get("/assets/{image_id}", response_class=FileResponse)
async def read_asset(image_id: str, service: ServiceDep) -> FileResponse:
    """검증된 image_id의 이미지를 웹 미리보기용으로 반환."""
    ref = await asyncio.to_thread(service.assets.resolve, image_id)
    return FileResponse(
        ref.path,
        headers={
            "Cache-Control": "private, max-age=3600",
            "X-Content-Type-Options": "nosniff",
        },
    )
