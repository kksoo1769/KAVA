import { createServer } from "node:http";

const sessions = new Map();
const requests = new Map();
let assetSequence = 0;
/** 지금까지 올라온 image_id. 실제 서버처럼 모르는 id는 미리보기도 턴도 404(asset_not_found)다. */
const assets = new Set();
/**
 * 업로드 기록(파일 이름, 상태 코드, image_id). 브라우저 쪽에서는 multipart 본문을 읽기 어려워서,
 * 실패한 파일만 다시 올렸는지 확인하는 테스트가 GET /__e2e/uploads로 이 기록을 본다. 목에만 있다.
 */
const uploads = [];
/** 이름에 이 글자가 든 파일은 업로드가 느리다. 업로드 도중 대화를 바꾸는 테스트가 쓴다. */
const SLOW_UPLOAD_TRIGGER = "slow-upload";
/** 이름에 이 글자가 든 파일은 처음 한 번만 업로드가 실패한다. 다시 보내기 테스트가 쓴다. */
const FLAKY_UPLOAD_TRIGGER = "flaky-upload";
const failedOnce = new Set();
/** 질문에 이 글자가 들어 있으면 답을 1.5초 늦게 낸다. 처리 중인 세션(409)을 만드는 테스트가 쓴다. */
const SLOW_TURN_TRIGGER = "느린 답변";
/**
 * 지금 턴을 처리 중인 세션. 실제 store.lease처럼 같은 세션에 두 번째 턴이 오거나 삭제 요청이
 * 오면 session_busy(409)다. 테스트가 처리 중이 됐는지 기다릴 수 있게 GET /__e2e/busy로도 보여 준다.
 */
const busy = new Set();
const BUSY_PROBLEM = (sessionId) => ({ code: "session_busy", detail: `세션 ${sessionId}가 이미 처리 중입니다.` });
const previewPng = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Y9Z4h8AAAAASUVORK5CYII=",
  "base64",
);

/** 실제 Agent API의 MAX_INPUT_IMAGES. 이보다 많이 넣거나 같은 id를 두 번 넣으면 422다. */
const MAX_IMAGES = 3;
/** 목이 돌려주는 이미지 종류. 넣은 순서대로 붙여, 화면이 장마다 종류를 따로 보여 주는지 확인한다. */
const KINDS = ["photo", "document", "chart"];

const CORS = {
  // playwright.config.ts가 웹 서버 포트를 바꿔 띄울 때 이 출처도 함께 넘긴다.
  "access-control-allow-origin": process.env.KAVA_E2E_WEB_ORIGIN ?? "http://127.0.0.1:3100",
  "access-control-allow-methods": "GET,POST,DELETE,OPTIONS",
  "access-control-allow-headers": "content-type",
};

function json(response, status, body) {
  response.writeHead(status, { "content-type": "application/json; charset=utf-8", ...CORS });
  response.end(JSON.stringify(body));
}

/** 실제 8000이 내는 것과 같은 모양의 SSE 프레임. event 줄, data 줄, 빈 줄. */
function sse(event, data) {
  return `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;
}

/**
 * 개행을 CRLF로 쓰는 SSE 프레임. 실제 백엔드는 LF를 쓰지만 SSE 스펙은 CRLF도 허용하고,
 * 중간에 끼는 프록시나 다른 언어의 서버 구현은 CRLF로 내보낸다. 프레임 구분자를 `\n\n`
 * 리터럴로 찾으면 CRLF 스트림에서는 프레임이 하나도 잘리지 않아 답변이 통째로 사라진다.
 */
function sseCrlf(event, data) {
  return `event: ${event}\r\ndata: ${JSON.stringify(data)}\r\n\r\n`;
}

async function body(request) {
  const chunks = [];
  for await (const chunk of request) chunks.push(chunk);
  return Buffer.concat(chunks);
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * 답변을 델타 조각으로 쪼갠다. 줄 단위로 자르고 개행은 앞 조각 끝에 붙이므로, 들여쓴
 * 줄은 조각이 공백으로 시작한다. 프론트엔드가 선행 공백을 보존하지 못하면 중첩 리스트가
 * 평평해지므로 렌더 결과로 바로 드러난다. 긴 줄은 한 번 더 반으로 갈라, 문장이 여러
 * 델타에 걸쳐 도착해도 호출부의 누적이 제대로 이어지는지 함께 태운다.
 */
function deltaChunks(answer) {
  const lines = answer.split("\n");
  const chunks = [];
  lines.forEach((line, index) => {
    const tail = index === lines.length - 1 ? "" : "\n";
    if (line.length > 28) {
      const cut = Math.ceil(line.length / 2);
      chunks.push(line.slice(0, cut), line.slice(cut) + tail);
    } else {
      chunks.push(line + tail);
    }
  });
  return chunks.filter((chunk) => chunk.length > 0);
}

/**
 * 마크다운 렌더링을 검증하기 위한 덧붙임 블록. 기존 e2e가 의존하는 한 줄 답변 패턴
 * (`로컬 모델 답변: …`, `이미지 문맥에서 답변했습니다: …`)을 건드리지 않으려고 특정 질문에만
 * 반응하는 분기로 둔다. GFM 표, 제목, 중첩 리스트, 인라인 코드, 인용을 모두 담는다.
 * `비고` 열은 일부러 길게 두어 표가 버블 폭을 넘기고 래퍼가 가로 스크롤을 갖게 만든다.
 */
const MARKDOWN_TRIGGER = "마크다운";

/**
 * 얌전하지 않은 서버를 흉내내는 분기. CRLF로 프레임을 끊고, 마지막 done 프레임 뒤에는
 * 빈 줄을 붙이지 않은 채 연결을 닫는다. 둘 다 실제로 있을 수 있는 변형인데, 프론트엔드가
 * 프레임 구분자를 `\n\n`으로만 찾거나 스트림 종료 후 남은 버퍼를 버리면 정상 응답을
 * 받았는데도 "답변을 받지 못한 채 연결이 끊겼습니다"가 뜬다.
 */
const ROUGH_TRIGGER = "거친 스트림";
/*
 * 중첩 리스트를 표보다 앞에 둔다. 델타로 누적된 중간 상태는 done이 오는 순간 원문으로
 * 교체되므로, "선행 공백이 전송 구간에서 살아남았는가"는 스트리밍이 끝나기 전에만 관찰할
 * 수 있다. 들여쓴 줄을 앞쪽에 두면 그 뒤로 표의 긴 줄들이 흐르는 동안 관찰 창이 넉넉하게
 * 열려 있어서, 타이밍에 기대는 어서션이 안정적으로 붙는다.
 */
const MARKDOWN_BLOCK = `### 온디바이스 모델 비교

주의할 점:

- 메모리는 4bit 양자화 기준이다
  - 8bit로 올리면 약 1.8배가 된다
- OCR 정확도는 \`--ocr-merge\` 옵션에 따라 달라진다

| 모델 | 파라미터 | 메모리 | 한국어 | 비고 |
| --- | ---: | ---: | --- | --- |
| KAVA-mini | 2.4B | 3.1 GB | 좋음 | 4bit 양자화 기준이며 OCR 병합 옵션을 켠 상태에서 같은 문서 열 장을 반복 측정한 값이다 |
| KAVA-base | 7.8B | 9.6 GB | 아주 좋음 | 표 렌더링과 장문 요약에서 가장 안정적이고 첫 토큰까지의 지연도 준수한 편이라 기본값으로 쓴다 |
| KAVA-vision | 11.2B | 14.2 GB | 좋음 | 이미지 문맥을 함께 물릴 때 권장하는 구성이며 메모리 여유가 넉넉한 기기에서만 골라야 한다 |

> 위 수치는 문서용 예시 값이다.`;

/**
 * 생각 과정(trace)을 흉내내는 분기. 질문에 이 글자가 들어 있으면 생각 글(reasoning) 조각, 도구
 * 호출의 시작과 끝(tool_start, tool_end), 도구 사이에 끼는 임시 답변 델타를 실제 서버 순서대로
 * 흘리고, done과 세션 조회에 확정된 trace를 싣는다. 첫 도구는 이미지 확대(zoom_in)라 확대본
 * image_id를 주고, 둘째 도구는 웹 검색 실패(ok: false)에 아주 긴 검색어를 담아 좁은 화면 넘침도 본다.
 */
const TRACE_TRIGGER = "도구를 써서";
/**
 * 이 글자도 함께 있으면 스트림을 정해진 자리에서 멈추고 POST /__e2e/release가 올 때까지 기다린다.
 * 멈추는 자리는 순서대로 ① 첫 도구의 tool_start 뒤(tool_end 전), ② done 바로 앞이다. 오류 분기에서는
 * ① 대신 error 이벤트 바로 앞에서 한 번만 멈춘다. 멈춘 동안 테스트가 화면의 중간 상태를 확인한다.
 */
const HOLD_TRIGGER = "결과를 기다려";
/** 이 글자도 함께 있으면 첫 도구를 시작한 뒤 error 이벤트로 턴을 끝낸다. 생각 과정까지 함께 되돌리는지 본다. */
const TRACE_ERROR_TRIGGER = "도구 오류";
/**
 * 실시간 스트림에서 tool_end를 일부러 빼먹는 도구. 화면에는 done이 올 때까지 "실행 중"으로 남고,
 * done의 trace로만 "실패"가 된다. 화면이 done의 trace로 통째로 바꾸는지 이것으로 가린다.
 */
const LIVE_MISSING_TOOL_END = "call_2";
/** 도구를 부르기 전에 모델이 먼저 내보낸 답변 글. done의 answer에는 없으므로 done이 오면 화면에서 사라져야 한다. */
const PRE_TOOL_ANSWER = "확대해서 확인해 볼게요.\n\n";
const LONG_QUERY =
  "2026년 온디바이스 한국어 비전 언어 모델 벤치마크와 양자화 방식별 메모리 사용량 비교 https://example.com/benchmarks/on-device/korean-vision-language-models/quantization/memory-usage-comparison-2026";

/** 멈춰 있는 스트림들. POST /__e2e/release가 앞에서부터 하나씩 푼다. */
const heldStreams = [];

/** 풀어 줄 때까지 기다린다. 테스트가 풀지 않아도 8초 뒤에는 스스로 풀린다. */
function waitForRelease() {
  return new Promise((resolve) => {
    const release = () => {
      clearTimeout(timer);
      const index = heldStreams.indexOf(release);
      if (index >= 0) heldStreams.splice(index, 1);
      resolve();
    };
    const timer = setTimeout(release, 8000);
    heldStreams.push(release);
  });
}

/** 질문이 멈춤을 원하면 풀릴 때까지, 아니면 잠깐만 기다린다. */
function pause(payload, ms) {
  return payload.question.includes(HOLD_TRIGGER) ? waitForRelease() : sleep(ms);
}

/** 실제 TraceStepOut처럼 모든 칸을 채운 단계 하나. */
function traceStep(fields) {
  return { type: "reasoning", text: "", call_id: "", name: "", args: {}, result: "", ok: true, image_id: null, ...fields };
}

/** 확정된 trace. 실제 서버처럼 생각 글은 앞뒤 공백을 다듬은 값이고, 도구 결과는 들여쓴 JSON 글이다. */
function traceFor(zoomImageId) {
  return [
    traceStep({ text: "질문의 숫자가 작아서 확대해서 볼 필요가 있다.\n먼저 오른쪽 위를 확대한다." }),
    traceStep({
      type: "tool",
      call_id: "call_1",
      name: "zoom_in",
      // 실제 zoom_in 인자와 결과 모양이다. image는 몇 번째 입력 이미지인지(1부터)이고, 장 수가 아니라는 걸
      // 화면이 풀어 보이는지 확인하려고 1이 아닌 2를 쓴다. bbox는 이미지 전체를 0~1000으로 본 좌표다.
      args: { bbox: [520, 40, 980, 420], image: 2 },
      result: JSON.stringify({ bbox: [520, 40, 980, 420], image: 2, width: 460, height: 380 }, null, 2),
      image_id: zoomImageId,
    }),
    traceStep({ text: "확대본에서 42가 보인다. 출처를 검색해 한 번 더 확인한다." }),
    traceStep({
      type: "tool",
      call_id: "call_2",
      name: "web_search",
      args: { query: LONG_QUERY },
      result: JSON.stringify({ error: "web_search를 쓸 수 없습니다: 검색 키(TAVILY_API_KEY)가 설정되지 않았습니다." }, null, 2),
      ok: false,
    }),
    traceStep({ text: "검색은 실패했지만 확대본만으로 답할 수 있다." }),
  ];
}

/** TurnRequest가 받는 필드. 실제 스키마가 extra="forbid"라 이 밖의 필드는 모두 422다. */
const TURN_FIELDS = new Set(["request_id", "question", "images", "clear_images"]);

/**
 * 턴 요청 본문을 실제 TurnRequest 스키마처럼 검사한다. 문제가 없으면 null, 있으면 422 본문이다.
 * 모르는 필드를 거절하므로, 프론트엔드가 옛 필드(image, clear_image)를 보내는 회귀도 여기서 잡힌다.
 */
function invalidTurn(payload) {
  const problem = (detail) => ({ code: "invalid_request", detail });
  const unknown = Object.keys(payload).filter((key) => !TURN_FIELDS.has(key));
  if (unknown.length) return problem(`알 수 없는 필드입니다: ${unknown.join(", ")}`);
  const images = payload.images ?? [];
  if (!Array.isArray(images)) return problem("images는 목록이어야 합니다.");
  if (images.length > MAX_IMAGES) return problem(`이미지는 ${MAX_IMAGES}장까지 넣을 수 있습니다.`);
  const ids = images.map((image) => image?.image_id);
  if (ids.some((id) => typeof id !== "string" || !id)) return problem("image_id가 비어 있습니다.");
  if (new Set(ids).size !== ids.length) return problem("같은 이미지를 두 번 넣을 수 없습니다.");
  return null;
}

/** 턴이 지목한 이미지 중 올라온 적 없는 것이 있으면 실제 AssetNotFound와 같은 본문을, 없으면 null을 준다. */
function missingAsset(payload) {
  const missing = (payload.images ?? []).find((image) => !assets.has(image.image_id));
  return missing ? { code: "asset_not_found", detail: `등록되지 않은 이미지입니다: ${missing.image_id}` } : null;
}

/**
 * 한 턴의 상태 변화와 응답 본문. JSON 경로와 SSE 경로가 이 하나를 함께 쓴다.
 * 이미지 규칙은 실제 service.py와 같다. 다른 목록을 주면 새 대화, 같은 목록(같은 id, 같은 순서)이나
 * 빈 목록이면 이어 쓰기, clear_images면 이미지를 떼고 새 대화다. 다른 목록이 clear_images보다 앞선다.
 */
function planTurn(sessionId, payload) {
  // 저장된 상태를 직접 고치지 않고 복사본에서 계산한다. 실제 store처럼 done을 낸 뒤에야
  // 대화에 반영하므로, 답을 만드는 동안 GET은 이 턴이 빠진 확정본을 본다.
  const saved = sessions.get(sessionId) ?? { messages: [], active_images: [] };
  let state = { messages: [...saved.messages], active_images: [...saved.active_images] };
  let historyReset = false;
  const ids = (payload.images ?? []).map((image) => image.image_id);
  const sameImages =
    ids.length === state.active_images.length && ids.every((id, index) => id === state.active_images[index].image_id);
  if (ids.length && !sameImages) {
    state = { messages: [], active_images: ids.map((id, index) => ({ image_id: id, kind: KINDS[index] })) };
    historyReset = true;
  } else if (payload.clear_images) {
    state = { messages: [], active_images: [] };
    historyReset = true;
  }
  // 답 끝에 이미지 장 수를 붙여, 테스트가 서버가 실제로 몇 장을 붙들고 있는지 화면으로 확인하게 한다.
  const headline = state.active_images.length
    ? `이미지 문맥에서 답변했습니다: ${payload.question} (이미지 ${state.active_images.length}장)`
    : `로컬 모델 답변: ${payload.question}`;
  const answer = payload.question.includes(MARKDOWN_TRIGGER) ? `${headline}\n\n${MARKDOWN_BLOCK}` : headline;
  let trace = [];
  if (payload.question.includes(TRACE_TRIGGER)) {
    // 실제 서버처럼 확대본을 자산 저장소에 올려 id를 붙인다. 그래서 GET /v1/assets/{id}로 볼 수 있다.
    assetSequence += 1;
    const zoomImageId = `zoom-${assetSequence}`;
    assets.add(zoomImageId);
    trace = traceFor(zoomImageId);
  }
  // 실제 MessageOut처럼 user 발화와 생각 과정이 없는 답의 trace는 빈 목록이다.
  state.messages.push({ role: "user", content: payload.question, trace: [] }, { role: "assistant", content: answer, trace });
  const result = {
    session_id: sessionId,
    answer,
    turn_count: state.messages.length / 2,
    history_reset: historyReset,
    active_images: state.active_images,
    trace,
  };
  return { state, result };
}

/** 계산해 둔 턴을 대화에 반영하고, 같은 request_id로 다시 오면 같은 답을 주도록 기억한다. */
function commitTurn(sessionId, payload, plan) {
  sessions.set(sessionId, plan.state);
  requests.set(`${sessionId}:${payload.request_id}`, plan.result);
}

/**
 * 확정된 trace를 실시간 이벤트로 흘려보낸다. 끝까지 보냈으면 true, 중간에 error로 끝냈으면 false다.
 * 일부러 done의 trace와 다르게 보낸다. LIVE_MISSING_TOOL_END 도구는 tool_end가 빠져 있다.
 * 생각 글은 실제 모델처럼 줄바꿈으로 시작하고 두 조각으로 나눠 보낸다. 화면이 조각을 한 블록으로
 * 이어 붙이고 앞 공백을 다듬는지, 도구 결과 뒤의 생각 글을 새 블록으로 여는지가 여기서 드러난다.
 */
async function streamTrace(response, trace, payload, encode) {
  for (const step of trace) {
    if (step.type === "reasoning") {
      const text = `\n${step.text}`;
      const cut = Math.ceil(text.length / 2);
      for (const piece of [text.slice(0, cut), text.slice(cut)]) {
        response.write(encode("reasoning", { text: piece }));
        await sleep(60);
      }
      continue;
    }
    if (step.call_id === "call_1") {
      response.write(encode("delta", { text: PRE_TOOL_ANSWER }));
      await sleep(40);
    }
    response.write(encode("progress", { label: "도구를 사용하는 중" }));
    response.write(encode("tool_start", { call_id: step.call_id, name: step.name, args: step.args }));
    if (payload.question.includes(TRACE_ERROR_TRIGGER)) {
      await pause(payload, 120);
      response.end(encode("error", { code: "upstream_failure", detail: "모델 응답이 중간에 끊겼습니다." }));
      return false;
    }
    if (step.call_id === LIVE_MISSING_TOOL_END) {
      await sleep(60);
      continue;
    }
    await (step.call_id === "call_1" ? pause(payload, 150) : sleep(150));
    response.write(
      encode("tool_end", { call_id: step.call_id, name: step.name, ok: step.ok, result: step.result, image_id: step.image_id }),
    );
    await sleep(60);
  }
  response.write(encode("progress", { label: "답변을 작성하는 중" }));
  return true;
}

/** 계산한 턴을 progress, delta, done 프레임으로 흘려보낸다. 대화 반영은 done 직전에 한다. */
async function streamPlannedTurn(response, sessionId, payload) {
  const plan = planTurn(sessionId, payload);
  const rough = payload.question.includes(ROUGH_TRIGGER);
  const encode = rough ? sseCrlf : sse;

  // 프레임을 따로따로 흘려보낸다. 한 덩어리로 보내면 프론트엔드의 버퍼 이어붙이기
  // 경로가 한 번도 실행되지 않아 e2e가 통과해도 실제 동작을 보증하지 못한다.
  for (const label of ["이미지 종류를 확인하는 중", "답변을 작성하는 중"]) {
    response.write(encode("progress", { label }));
    await sleep(90);
  }

  if (plan.result.trace.length) {
    // error로 끝났으면 대화에 반영하지 않는다. 실제 서버도 실패한 턴은 저장하지 않는다.
    if (!(await streamTrace(response, plan.result.trace, payload, encode))) return;
  }

  // 이어서 답변을 토큰 델타처럼 조각내 흘려보낸다. 백엔드가 아직 delta를 보내지 않으므로
  // 프론트엔드의 수신 구조를 검증할 수 있는 곳은 지금 이 목뿐이다.
  for (const [index, text] of deltaChunks(plan.result.answer).entries()) {
    const frame = encode("delta", { text });
    if (index === 0) {
      // 첫 프레임은 일부러 두 번의 write로 쪼갠다. chunk 경계가 SSE 프레임 중간에
      // 떨어지는 경우인데, streamTurn의 "미완 조각을 버퍼에 되돌려 다음 chunk와 이어
      // 붙이기" 경로는 오직 이때만 실행된다. 지금까지 어느 테스트도 이 경로를 태우지
      // 않아서, 그 로직이 깨져도 e2e는 초록으로 통과했다.
      // 자르는 위치는 `data: {"t` 바로 뒤로 잡는다. ASCII 구간이라 두 조각을 각각
      // UTF-8로 인코딩해도 멀티바이트 문자가 반토막 나지 않는다.
      const cut = frame.indexOf("data:") + 8;
      response.write(frame.slice(0, cut));
      await sleep(25);
      response.write(frame.slice(cut));
    } else {
      response.write(frame);
    }
    await sleep(55);
  }

  if (payload.question.includes(SLOW_TURN_TRIGGER)) await sleep(1500);
  if (plan.result.trace.length && payload.question.includes(HOLD_TRIGGER)) await waitForRelease();
  // done을 내기 직전에 대화에 반영한다. 본문은 JSON 경로와 같은 것을 그대로 쓴다. rough 모드에서는
  // 프레임을 닫는 빈 줄을 빼고 그대로 연결을 끊어, 마지막 프레임이 버퍼에 갇히는 상황을 재현한다.
  commitTurn(sessionId, payload, plan);
  response.write(rough ? encode("done", plan.result).replace(/\r\n\r\n$/, "") : sse("done", plan.result));
  response.end();
}

const server = createServer(async (request, response) => {
  if (request.method === "OPTIONS") return json(response, 204, {});
  const url = new URL(request.url ?? "/", "http://127.0.0.1:8100");
  if (url.pathname === "/readyz") return json(response, 200, { status: "ready" });
  if (request.method === "GET" && url.pathname === "/__e2e/uploads") return json(response, 200, uploads);
  if (request.method === "GET" && url.pathname === "/__e2e/busy") return json(response, 200, [...busy]);
  // 서버가 대화를 잃어버린 상황(저장 기능을 쓰기 전에 나눈 대화)을 만든다. 이후 GET은 404다.
  const forgetMatch = url.pathname.match(/^\/__e2e\/forget-session\/([^/]+)$/);
  if (request.method === "POST" && forgetMatch) {
    const forgotten = sessions.delete(decodeURIComponent(forgetMatch[1]));
    return json(response, 200, { forgotten });
  }
  if (request.method === "POST" && url.pathname === "/__e2e/release") {
    // 멈춘 스트림이 없으면 409다. 테스트가 멈춤을 확인하기 전에 풀려고 하면 바로 드러난다.
    const release = heldStreams.shift();
    if (!release) return json(response, 409, { code: "nothing_held", detail: "멈춰 있는 스트림이 없습니다." });
    release();
    return json(response, 200, { released: true });
  }
  if (request.method === "POST" && url.pathname === "/v1/assets") {
    const raw = (await body(request)).toString("latin1");
    const name = /filename="([^"]*)"/.exec(raw)?.[1] ?? "";
    if (name.includes(SLOW_UPLOAD_TRIGGER)) await sleep(1500);
    if (name.includes(FLAKY_UPLOAD_TRIGGER) && !failedOnce.has(name)) {
      failedOnce.add(name);
      uploads.push({ name, status: 500, image_id: null });
      return json(response, 500, { code: "internal_error", detail: "서버 내부 오류가 발생했습니다." });
    }
    assetSequence += 1;
    const imageId = `asset-${assetSequence}`;
    assets.add(imageId);
    uploads.push({ name, status: 201, image_id: imageId });
    return json(response, 201, { image_id: imageId });
  }
  const assetMatch = url.pathname.match(/^\/v1\/assets\/([^/]+)$/);
  if (request.method === "GET" && assetMatch) {
    if (!assets.has(decodeURIComponent(assetMatch[1]))) {
      return json(response, 404, { code: "asset_not_found", detail: "등록되지 않은 이미지입니다." });
    }
    response.writeHead(200, {
      "content-type": "image/png",
      "cache-control": "private, max-age=3600",
      ...CORS,
    });
    return response.end(previewPng);
  }

  const turnMatch = url.pathname.match(/^\/v1\/sessions\/([^/]+)\/turns$/);
  const streamMatch = url.pathname.match(/^\/v1\/sessions\/([^/]+)\/turns\/stream$/);
  const sessionMatch = url.pathname.match(/^\/v1\/sessions\/([^/]+)$/);
  if (request.method === "POST" && turnMatch) {
    const payload = JSON.parse((await body(request)).toString("utf8"));
    const invalid = invalidTurn(payload);
    if (invalid) return json(response, 422, invalid);
    const missing = missingAsset(payload);
    if (missing) return json(response, 404, missing);
    const sessionId = decodeURIComponent(turnMatch[1]);
    const replay = requests.get(`${sessionId}:${payload.request_id}`);
    if (replay) return json(response, 200, replay);
    if (busy.has(sessionId)) return json(response, 409, BUSY_PROBLEM(sessionId));
    busy.add(sessionId);
    try {
      const plan = planTurn(sessionId, payload);
      if (payload.question.includes(SLOW_TURN_TRIGGER)) await sleep(1500);
      commitTurn(sessionId, payload, plan);
      return json(response, 200, plan.result);
    } finally {
      busy.delete(sessionId);
    }
  }
  if (request.method === "POST" && streamMatch) {
    const payload = JSON.parse((await body(request)).toString("utf8"));
    // 실제 서버처럼 검사 오류는 스트림을 열기 전에 일반 422 응답으로 돌려준다.
    const invalid = invalidTurn(payload);
    if (invalid) return json(response, 422, invalid);
    const sessionId = decodeURIComponent(streamMatch[1]);
    response.writeHead(200, {
      "content-type": "text/event-stream; charset=utf-8",
      "cache-control": "no-cache",
      ...CORS,
    });
    const replay = requests.get(`${sessionId}:${payload.request_id}`);
    if (replay) return response.end(sse("done", replay));
    // 처리 중인 세션과 모르는 이미지는 실제 서버처럼 스트림을 연 뒤 error 이벤트로 알린다.
    // 서비스가 세션을 잠그고 이미지를 찾는 시점이 스트림 안이라 상태 코드는 이미 200으로 나갔다.
    if (busy.has(sessionId)) return response.end(sse("error", BUSY_PROBLEM(sessionId)));
    const missing = missingAsset(payload);
    if (missing) return response.end(sse("error", missing));
    busy.add(sessionId);
    try {
      await streamPlannedTurn(response, sessionId, payload);
    } finally {
      busy.delete(sessionId);
    }
    return;
  }
  if (request.method === "GET" && sessionMatch) {
    const sessionId = decodeURIComponent(sessionMatch[1]);
    const state = sessions.get(sessionId);
    if (!state) return json(response, 404, { code: "session_not_found", detail: "세션이 없습니다." });
    return json(response, 200, {
      session_id: sessionId,
      turn_count: state.messages.length / 2,
      messages: state.messages,
      active_images: state.active_images,
      has_ocr_cache: false,
    });
  }
  if (request.method === "DELETE" && sessionMatch) {
    const sessionId = decodeURIComponent(sessionMatch[1]);
    if (busy.has(sessionId)) return json(response, 409, BUSY_PROBLEM(sessionId));
    const deleted = sessions.delete(sessionId);
    return json(response, 200, { session_id: sessionId, deleted });
  }
  return json(response, 404, { detail: "not found" });
});

server.listen(8100, "127.0.0.1");
