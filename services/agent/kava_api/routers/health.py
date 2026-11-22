"""프로세스와 서비스 준비 상태 확인. /v1 접두어 없이 루트에 둔다."""
from fastapi import APIRouter, HTTPException

from kava_api.api_dependencies import ServiceDep

router = APIRouter(tags=["health"])

INFERENCE_NOT_READY_DETAIL = "추론 서버(KLaVA)가 아직 준비되지 않았습니다."


@router.get("/livez")
def livez() -> dict[str, str]:
    """HTTP 프로세스가 살아 있는지 확인."""
    return {"status": "alive"}


@router.get("/readyz")
def readyz(service: ServiceDep) -> dict[str, str]:
    """에이전트 서비스와 추론 서버가 모두 요청을 처리할 준비가 되었는지 확인.

    에이전트만 살아 있고 추론 서버가 죽어 있으면 질문이 모두 실패하므로 503으로 답한다.
    """
    if not service.inference_ready():
        raise HTTPException(status_code=503, detail=INFERENCE_NOT_READY_DETAIL)
    return {"status": "ready"}
