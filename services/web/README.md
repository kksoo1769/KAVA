# KAVA On-device Web

온디바이스 KAVA를 `localhost`에서 사용하는 한국어 채팅 UI입니다. 브라우저에는 대화 목록의 표시 정보만 저장하고, 실제 메시지와 이미지 상태는 KAVA Agent FastAPI(`services/agent/kava_api`)가 관리합니다.

## 실행

```bash
pnpm install
cp .env.example .env.local
pnpm dev
```

기본 주소는 다음과 같습니다.

- 웹 UI: `http://127.0.0.1:3000`
- KAVA Agent FastAPI: `http://127.0.0.1:8000`
- 내부 KLaVA FastAPI: `http://127.0.0.1:8001`

## 검증

```bash
pnpm build
pnpm exec playwright install chromium
pnpm test:e2e
```

E2E 테스트는 포트 `8100`에 계약용 가짜 Agent API(`e2e/mock-kava-api.mjs`)를 자동으로 띄우므로 실제 8000, 8001 서버를 변경하지 않습니다.

## 백엔드와의 연결

Web UI는 내부 KLaVA 8001을 직접 호출하지 않습니다. UI가 쓰는 `/readyz`, `/v1/assets`, `/v1/sessions/{session_id}`, `/v1/sessions/{session_id}/turns/stream`은 KAVA Agent FastAPI 8000에 있습니다(`services/agent/kava_api/routers/`). Agent API는 KLaVA 8001을 HTTP로 호출하고, OCR은 Apple Vision 프레임워크를 쓰는 로컬 실행 파일(`services/vision/VisionOCR.swift`)로 처리합니다.

`/readyz`는 Agent API와 KLaVA 8001이 모두 준비되어야 200을 돌려줍니다. 이미지 업로드는 `KAVA_CORS_ORIGINS`에 넣은 출처의 페이지에서만 받습니다.

에이전트 그래프의 흐름은 [`../agent/kava_api/graph.md`](../agent/kava_api/graph.md)에 정리되어 있습니다.
