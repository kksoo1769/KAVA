"""KLaVA 추론 서버"""
from collections.abc import Callable
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI

from kava.paths import REPO_ROOT

# 에이전트와 같은 .env 를 읽는다(KAVA_MAX_IMAGES 처럼 두 서버가 함께 쓰는 값). 이미 설정된 환경 변수가 우선한다.
# 아래 모듈들이 import 될 때 값을 읽으므로 그보다 먼저 불러온다
load_dotenv(REPO_ROOT / ".env", override=False)

from kava.serving.klava_dependencies import KLaVASettings, build_shared_runtime  # noqa: E402
from kava.serving.routers.health import router as health_router  # noqa: E402
from kava.serving.routers.inference import router as inference_router  # noqa: E402


def create_app(
    settings: KLaVASettings | None = None,
    runtime_factory: Callable[[KLaVASettings], object] | None = None,
) -> FastAPI:
    resolved = settings or KLaVASettings.from_env()
    factory = runtime_factory or build_shared_runtime

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        runtime = factory(resolved)
        app.state.runtime = runtime
        app.state.ready = True

        try:
            yield
        finally:
            app.state.ready = False
            runtime.shutdown()

    app = FastAPI(title="KLaVA", lifespan=lifespan)

    app.state.settings = resolved
    app.state.ready = False # lifespan 이전 ready 초기화
    
    app.include_router(health_router)
    app.include_router(inference_router)
    return app


app = create_app()