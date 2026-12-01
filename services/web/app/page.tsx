"use client";

import { ChangeEvent, KeyboardEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { flushSync } from "react-dom";

import Markdown from "./components/Markdown";
import TraceSection, {
  applyTraceEvent,
  hasVisibleTrace,
  normalizeTrace,
  toArgs,
  toImageId,
  type TraceEvent,
  type TraceStep,
} from "./components/TraceSection";

type Role = "user" | "assistant";

type ChatMessage = {
  id: string;
  role: Role;
  content: string;
  /** 이 질문과 함께 새로 보낸 이미지들의 이름(보낸 순서). 이미지를 바꾸지 않은 후속 질문에는 없다. */
  imageNames?: string[];
  /** 지금 델타를 받아 자라고 있는 어시스턴트 메시지 표식. done이 오면 false로 내린다. */
  streaming?: boolean;
  /**
   * 이 답을 만든 생각 과정(생각 글과 도구 사용). 스트리밍 중에는 이벤트로 받아 쌓은 임시 목록이고,
   * done이 오면 서버가 확정한 trace로 통째로 바뀐다. 사용자 메시지와 생각 과정이 없는 답은 비어 있다.
   */
  trace?: TraceStep[];
};

type SessionSummary = {
  id: string;
  title: string;
  updatedAt: number;
  /**
   * 이 대화에서 턴을 한 번이라도 끝까지 받았는지. 서버에 기록이 있어야 하는 대화인지 가리는 데 쓴다.
   * 이 칸이 생기기 전에 저장된 목록에는 없으므로, 그때는 제목이 바뀌었는지로 대신 판단한다(isUsedSession).
   */
  used?: boolean;
};

/**
 * 화면에 보이는 이미지 한 장. 아직 올리지 않은 파일은 imageId가 없고 file이 있다.
 * 올렸거나 서버가 알려 준 이미지는 imageId가 있다. key는 React 목록과 빼기 버튼용이다.
 * 세션 조회로 되살린 이미지는 원래 파일 이름을 알 수 없어 fileName이 없고, 화면에서는
 * 지금 묶음 안의 자리로 이름을 붙인다(imageName).
 */
type AttachedImage = {
  key: string;
  fileName?: string;
  previewUrl: string;
  imageId?: string;
  file?: File;
  kind?: string | null;
};

/** 서버가 알려 주는 대화의 이미지 한 장. 넣은 순서대로 오고, 아직 분류 전이면 kind가 null이다. */
type ServerImage = { image_id: string; kind: string | null };

type SessionResponse = {
  session_id: string;
  turn_count: number;
  /** trace는 assistant 발화의 생각 과정이다. 모양을 믿지 않고 normalizeTrace로 다듬어 쓴다. */
  messages: Array<{ role: Role; content: string; trace?: unknown }>;
  active_images: ServerImage[];
  has_ocr_cache: boolean;
};

type TurnResponse = {
  session_id: string;
  answer: string;
  turn_count: number;
  history_reset: boolean;
  active_images: ServerImage[];
  /** 이번 답의 확정된 생각 과정. answer처럼 스트리밍 중에 쌓은 임시 목록을 통째로 대신한다. */
  trace?: unknown;
};

type ProblemDetail = {
  code?: string;
  detail?: string;
};

const API_BASE = (process.env.NEXT_PUBLIC_KAVA_API_URL ?? "http://127.0.0.1:8000").replace(/\/$/, "");
const SESSION_STORAGE_KEY = "kava.local.sessions.v1";
/** 한 대화에 넣을 수 있는 이미지 수. Agent API(schemas.py의 MAX_INPUT_IMAGES)가 이보다 많으면 422로 거절한다. */
const MAX_IMAGES = 3;
const NAVIGATION_LOCKED = "답변을 받는 동안에는 대화를 바꾸거나 지울 수 없습니다.";
const KIND_LABELS: Record<string, string> = { photo: "사진", document: "문서", table: "표", chart: "차트" };

async function fetchWithTimeout(input: RequestInfo | URL, init: RequestInit = {}, timeoutMs = 10_000) {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(input, { ...init, signal: controller.signal });
  } finally {
    window.clearTimeout(timer);
  }
}

function makeId(prefix: string) {
  return `${prefix}_${crypto.randomUUID()}`;
}

function assetUrl(imageId: string) {
  return `${API_BASE}/v1/assets/${encodeURIComponent(imageId)}`;
}

/** 두 이미지 묶음이 같은 이미지를 같은 순서로 담았는지 본다. 아직 올리지 않은 파일이 하나라도 있으면 다른 묶음이다. */
function sameImageSet(a: AttachedImage[], b: AttachedImage[]) {
  return a.length === b.length && a.every((image, index) => Boolean(image.imageId) && image.imageId === b[index].imageId);
}

/**
 * 서버가 알려 준 이미지 목록을 화면용으로 바꾼다. 이미 알고 있던 이미지(방금 보낸 파일 등)는
 * 이름과 미리보기 주소를 이어 쓴다. 새로 고른 파일은 브라우저가 이미 그린 object URL을 그대로
 * 쓰는 편이 안전하다. 턴 직후 서버 주소로 바꾸면 Agent 조회가 잠시 늦을 때 미리보기가 깨진다.
 */
function fromServer(images: ServerImage[], known: AttachedImage[]): AttachedImage[] {
  return images.map((image) => {
    const match = known.find((item) => item.imageId === image.image_id);
    return {
      key: match?.key ?? makeId("image"),
      fileName: match?.fileName,
      previewUrl: match?.previewUrl ?? assetUrl(image.image_id),
      imageId: image.image_id,
      file: match?.file,
      kind: image.kind,
    };
  });
}

/**
 * 화면에 쓸 이미지 이름. 이름을 모르는 이미지는 묶음 안의 자리로 부른다. 자리는 빼거나 넣을 때
 * 바뀌므로 저장해 두지 않고 그릴 때마다 계산한다. 그래서 한 장을 빼면 번호도 따라 당겨진다.
 */
function imageName(image: AttachedImage, index: number) {
  return image.fileName ?? `연결된 이미지 ${index + 1}`;
}

function newSession(): SessionSummary {
  return { id: makeId("session"), title: "새 대화", updatedAt: Date.now(), used: false };
}

/**
 * 서버에 기록이 남아 있어야 하는 대화인지. 턴을 끝까지 받은 적이 없는 새 대화는 서버가 404로
 * 답하는 것이 정상이다. used 칸이 없는 예전 목록은 첫 턴이 끝나야 제목이 바뀌므로 제목으로 판단한다.
 */
function isUsedSession(session: SessionSummary | undefined) {
  if (!session) return false;
  return session.used ?? session.title !== "새 대화";
}

/**
 * 이미지 미리보기 한 장. 보통은 previewUrl을 그대로 쓰지만, 그게 blob: 주소이고 이미 서버에 올린
 * 이미지(imageId 있음)라면 불러오지 못했을 때 서버의 같은 이미지로 바꿔 다시 불러온다.
 * blob: 주소는 이 화면이 해제하면(개발 중 Fast Refresh가 정리 effect를 돌리는 경우 등) 더는 열리지
 * 않는데, 상태에는 그 주소가 그대로 남아 패널을 다시 열 때 미리보기가 깨지기 때문이다.
 * 아직 올리지 않은 이미지나 서버 주소까지 실패하면 예전처럼 숨기고 옆의 안내 문구를 보인다.
 * 부르는 쪽은 key에 previewUrl과 imageId를 함께 넣는다. 주소가 바뀌거나, 실패한 뒤 업로드가 끝나
 * imageId가 생기면 새로 그려 blob: 주소부터 다시 시도하고 서버 주소로 넘어갈 수 있게 한다.
 */
function PreviewImage({ image, alt }: { image: AttachedImage; alt: string }) {
  const [fromServerAsset, setFromServerAsset] = useState(false);
  const canFallBack = image.previewUrl.startsWith("blob:") && Boolean(image.imageId);
  const src = fromServerAsset && image.imageId ? assetUrl(image.imageId) : image.previewUrl;
  return (
    // 로컬 object URL과 동적인 Agent 주소는 Next Image 최적화 경로를 거치지 않는다.
    // eslint-disable-next-line @next/next/no-img-element
    <img
      src={src}
      alt={alt}
      onError={(event) => {
        if (!fromServerAsset && canFallBack) setFromServerAsset(true);
        else event.currentTarget.hidden = true;
      }}
    />
  );
}

function titleFrom(question: string) {
  const compact = question.trim().replace(/\s+/g, " ");
  return compact.length > 32 ? `${compact.slice(0, 32)}…` : compact;
}

function friendlyError(reason: unknown) {
  if (reason instanceof DOMException && reason.name === "AbortError") {
    return "KAVA 응답 시간이 초과되었습니다. 로컬 모델 상태를 확인하세요.";
  }
  if (reason instanceof TypeError && /fetch/i.test(reason.message)) {
    return `KAVA Agent API에 연결할 수 없습니다. ${API_BASE} 서버를 확인하세요.`;
  }
  return reason instanceof Error ? reason.message : "요청을 처리하지 못했습니다.";
}

async function readProblem(response: Response) {
  try {
    const body = (await response.json()) as ProblemDetail;
    return body.detail || `요청이 실패했습니다 (${response.status})`;
  } catch {
    return `요청이 실패했습니다 (${response.status})`;
  }
}

async function fetchSession(sessionId: string): Promise<SessionResponse | null> {
  const response = await fetchWithTimeout(`${API_BASE}/v1/sessions/${encodeURIComponent(sessionId)}`);
  if (response.status === 404) return null;
  if (!response.ok) throw new Error(await readProblem(response));
  return response.json();
}

/** 서버가 오류 상태 코드로 답한 경우. 연결 자체가 안 된 경우(TypeError, 시간 초과)와 구별하려고 따로 둔다. */
class ServerError extends Error {}

/**
 * 서버에서 대화를 지운다. 404(session_not_found)는 이미 지워진 것으로 보고 성공으로 친다.
 * 그 밖의 오류 상태 코드는 ServerError로, 연결 실패는 fetch가 던진 그대로 올려 보낸다.
 */
async function deleteRemoteSession(sessionId: string) {
  const response = await fetchWithTimeout(`${API_BASE}/v1/sessions/${encodeURIComponent(sessionId)}`, {
    method: "DELETE",
  });
  if (response.status === 404) return;
  if (!response.ok) throw new ServerError(await readProblem(response));
}

async function uploadAsset(file: File): Promise<string> {
  const form = new FormData();
  form.append("file", file);
  const response = await fetchWithTimeout(`${API_BASE}/v1/assets`, { method: "POST", body: form }, 120_000);
  if (!response.ok) throw new Error(await readProblem(response));
  const body = (await response.json()) as { image_id?: string };
  if (!body.image_id) throw new Error("이미지 등록 응답에 image_id가 없습니다.");
  return body.image_id;
}

type SseFrame = { event: string; data: Record<string, unknown> };

/**
 * SSE 프레임 구분자는 빈 줄 하나다. 다만 개행이 LF일지 CRLF일지는 서버와 중간 프록시가
 * 정하므로 둘 다 받아야 한다. 프레임 분할과 줄 분할이 같은 규칙을 쓰도록 상수로 묶어 둔다.
 */
const FRAME_SEPARATOR = /\r?\n\r?\n/;
const LINE_SEPARATOR = /\r?\n/;

/** SSE 프레임 하나를 event 이름과 data(JSON)로 나눈다. 읽을 것이 없으면 null이다. */
function parseFrame(frame: string): SseFrame | null {
  let event = "message";
  const dataLines: string[] = [];
  for (const line of frame.split(LINE_SEPARATOR)) {
    if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:")) {
      // SSE 스펙이 버리는 것은 "콜론 바로 뒤 공백 한 칸"뿐이다. trim()으로 양쪽을 다 깎으면
      // 토큰 델타의 선행 공백이 함께 사라지는데, 그 공백이 마크다운에서 리스트 들여쓰기와
      // 코드 블록(4칸 인덴트) 판정을 좌우한다. 즉 오류 없이 렌더 결과만 조용히 깨진다.
      const value = line.slice(5);
      dataLines.push(value.startsWith(" ") ? value.slice(1) : value);
    }
  }
  if (!dataLines.length) return null;
  try {
    return { event, data: JSON.parse(dataLines.join("\n")) as Record<string, unknown> };
  } catch {
    return null;
  }
}

/** streamTurn이 이벤트마다 부르는 함수들. 누적과 화면 갱신은 모두 호출부가 한다. */
type StreamHandlers = {
  onProgress: (label: string) => void;
  onDelta: (text: string) => void;
  /** 생각 글 조각(reasoning)과 도구 호출의 시작과 끝(tool_start, tool_end). */
  onTrace: (event: TraceEvent) => void;
};

/**
 * 한 턴을 스트리밍으로 처리한다. 진행 단계는 onProgress로, 토큰 조각은 onDelta로, 생각 글과
 * 도구 사용은 onTrace로 알리고 최종 답변을 반환한다. 누적은 호출부가 한다. 여기서 문자열을 모아 두지 않는 덕분에
 * 화면 갱신 방식(어느 메시지에 붙일지, 얼마나 자주 그릴지)을 호출부가 정할 수 있다.
 *
 * EventSource는 GET만 되고 본문을 못 보내므로 fetch로 직접 읽는다. chunk 경계는 SSE 프레임
 * 경계와 무관해서 `data:` 줄 하나가 두 chunk에 걸쳐 쪼개져 올 수 있다. 그래서 버퍼에 모아
 * 두고 빈 줄이 나온 데까지만 잘라 쓰고, 남은 조각은 다음 chunk와 이어 붙인다.
 *
 * done 이벤트의 answer가 최종 진실이다. 누적한 델타는 기다리는 동안 보여 주기 위한
 * 임시 표현일 뿐이고, done이 오면 answer로 통째로 교체한다. 백엔드가 툴 호출 태그를
 * 흘렸거나 델타 몇 개가 유실됐어도 턴이 끝나는 순간 스스로 교정되는 구조다.
 */
async function streamTurn(
  sessionId: string,
  payload: {
    request_id: string;
    question: string;
    images?: Array<{ image_id: string }>;
    clear_images?: boolean;
  },
  handlers: StreamHandlers,
): Promise<TurnResponse> {
  const controller = new AbortController();
  // 타임아웃은 스트림을 다 읽을 때까지 걸어 둔다. abort는 읽는 중에도 reader.read()를 깨운다.
  const timer = window.setTimeout(() => controller.abort(), 600_000);
  try {
    const response = await fetch(`${API_BASE}/v1/sessions/${encodeURIComponent(sessionId)}/turns/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    if (!response.ok) throw new Error(await readProblem(response));
    if (!response.body) throw new Error("스트리밍 응답을 읽을 수 없습니다.");

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let result: TurnResponse | null = null;

    /**
     * 프레임 하나를 소비한다. done 프레임이면 최종 응답을 돌려주고, 그 밖에는 null이다.
     * 반환값으로 넘기는 이유는 클로저에서 바깥 변수를 대입하면 타입 좁히기가 어긋나서다.
     */
    const consume = (frame: string): TurnResponse | null => {
      const parsed = parseFrame(frame);
      if (!parsed) return null;
      const data = parsed.data;
      if (parsed.event === "progress") handlers.onProgress(String(data.label ?? ""));
      else if (parsed.event === "delta") handlers.onDelta(String(data.text ?? ""));
      else if (parsed.event === "reasoning") handlers.onTrace({ type: "reasoning", text: String(data.text ?? "") });
      else if (parsed.event === "tool_start") {
        handlers.onTrace({
          type: "tool_start",
          call_id: String(data.call_id ?? ""),
          name: String(data.name ?? ""),
          args: toArgs(data.args),
        });
      } else if (parsed.event === "tool_end") {
        handlers.onTrace({
          type: "tool_end",
          call_id: String(data.call_id ?? ""),
          name: String(data.name ?? ""),
          ok: data.ok !== false,
          result: String(data.result ?? ""),
          image_id: toImageId(data.image_id),
        });
      } else if (parsed.event === "done") return parsed.data as unknown as TurnResponse;
      else if (parsed.event === "error") {
        // 상태 코드는 이미 200으로 나갔으므로 오류가 이벤트로 온다. 여기서 예외로
        // 바꿔 던져 기존 오류 처리 흐름(배너 표시, 질문 되돌리기)을 그대로 태운다.
        throw new Error(String(parsed.data.detail ?? "요청을 처리하지 못했습니다."));
      }
      // 그 밖의 이벤트 이름은 조용히 흘려보낸다. 백엔드가 나중에 새 이벤트를 추가해도
      // 구버전 프론트가 깨지지 않는 것이 SSE를 쓰는 이유 중 하나다.
      return null;
    };

    try {
      let streamEnded = false;
      while (!result && !streamEnded) {
        const { done, value } = await reader.read();
        if (done) {
          streamEnded = true;
          buffer += decoder.decode(); // 걸쳐 있던 멀티바이트 잔여분을 마지막으로 비운다
        } else {
          buffer += decoder.decode(value, { stream: true });
        }

        const frames = buffer.split(FRAME_SEPARATOR);
        // 스트림이 끝났으면 남은 조각도 완결된 프레임으로 본다. 서버가 마지막 프레임 뒤에
        // 빈 줄을 붙이지 않으면 done 프레임이 buffer에 갇힌 채 루프가 끝나는데, 그러면
        // 정상 응답인데도 "연결이 끊겼습니다"로 오인한다. 아직 읽는 중이면 마지막 조각은
        // 덜 온 프레임이므로 버퍼에 되돌려 다음 chunk와 이어 붙인다.
        buffer = streamEnded ? "" : (frames.pop() ?? "");
        for (const frame of frames) {
          const finished = consume(frame);
          if (finished) result = finished;
        }
      }
    } finally {
      await reader.cancel().catch(() => {});
    }

    // done도 error도 없이 끊긴 스트림은 성공이 아니다. 서버가 죽었거나 연결이 끊긴 경우다.
    if (!result) throw new Error("답변을 받지 못한 채 연결이 끊겼습니다. 다시 시도해 주세요.");
    return result;
  } finally {
    window.clearTimeout(timer);
  }
}

export default function Home() {
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [activeSessionId, setActiveSessionId] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [question, setQuestion] = useState("");
  // 서버가 지금 대화에 붙여 둔 이미지들(넣은 순서). 마지막 턴의 응답이나 세션 조회로만 바뀐다.
  const [activeImages, setActiveImages] = useState<AttachedImage[]>([]);
  // 다음 턴에 보낼 이미지 묶음. null이면 붙어 있는 이미지를 그대로 이어 쓴다는 뜻이다.
  // 사용자가 이미지를 넣거나 빼는 순간 activeImages를 복사해 고친 목록이 여기에 들어간다.
  const [draftImages, setDraftImages] = useState<AttachedImage[] | null>(null);
  const [attachNotice, setAttachNotice] = useState(""); // 장 수 제한 등 첨부에 대한 안내 문구
  const [imagePanelOpen, setImagePanelOpen] = useState(false);
  // 업로드부터 done까지 한 턴을 보내는 중인지. 이 동안에는 대화 전환, 새 대화, 삭제를 막는다.
  const [sending, setSending] = useState(false);
  // 서버에 삭제 요청을 보내 놓고 답을 기다리는 중인지. 이 동안 보내기를 막아, 지우는 대화에
  // 턴이 들어가 서버에만 남는 대화가 생기지 않게 한다.
  const [deleting, setDeleting] = useState(false);
  // 첫 세션 조회가 끝난(성공이든 404든 오류든) 대화 id. 열린 대화와 같아야 보낼 수 있다.
  // 조회 전에 보내면 그 조회 결과를 낡은 것으로 버리게 되어 이전 대화 기록이 화면에서 사라진다.
  const [loadedSessionId, setLoadedSessionId] = useState("");
  // 서버가 404로 답했는데 턴을 끝낸 적이 있는 대화의 id. 빈 화면 대신 기록이 없다는 안내를 띄운다.
  const [missingSessionId, setMissingSessionId] = useState("");
  const [progress, setProgress] = useState(""); // 지금 진행 중인 단계 문구. 빈 문자열이면 표시하지 않는다
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [backendState, setBackendState] = useState<"checking" | "ready" | "offline">("checking");
  const [error, setError] = useState("");
  const fileInputRef = useRef<HTMLInputElement>(null);
  const attachButtonRef = useRef<HTMLButtonElement>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);
  // 보내기 중복 방지. 상태 값은 다음 렌더까지 바뀌지 않아 같은 틱에 두 번 누르면 둘 다 통과하므로,
  // 바로 바뀌는 ref로 먼저 막는다.
  const sendingRef = useRef(false);
  const deletingRef = useRef(false); // 삭제 중복 방지와 삭제 중 보내기 막기. 이유는 sendingRef와 같다
  // 보내기를 시작할 때마다 1씩 올린다. 세션 조회는 시작할 때의 값을 들고 있다가, 응답이 왔을 때
  // 값이 달라졌으면(그사이 턴을 보냈으면) 낡은 결과로 보고 버린다.
  const turnEpochRef = useRef(0);
  // 최신 대화 목록과 열린 대화. 삭제처럼 await 뒤에 목록을 고치는 작업이 낡은 클로저 값을 쓰지 않게 둔다.
  const sessionsRef = useRef<SessionSummary[]>([]);
  const activeSessionRef = useRef("");
  const noticeTimerRef = useRef(0);
  // 이 화면이 만든 object URL들. 어느 목록에서도 쓰지 않게 된 것만 골라 해제한다.
  const ownedUrlsRef = useRef(new Set<string>());
  const messagesRef = useRef<HTMLDivElement>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const messageCountRef = useRef(0); // 자동 스크롤에서 "새 메시지"와 "내용만 자람"을 구분한다
  const scrolledSessionRef = useRef(""); // 대화를 갈아탄 순간을 알아내 끝으로 점프시킨다

  /**
   * 첨부 안내를 바꾼다. 안내 영역(role="status")은 늘 화면에 두고 글자만 바꿔야 화면 낭독기가
   * 읽는다. 같은 문구를 다시 넣으면 DOM이 바뀌지 않아 다시 읽히지 않으므로, 한 번 비운 뒤
   * 잠깐 있다가 채운다. 비우는 호출은 기다리던 채우기도 함께 취소한다.
   */
  const announceAttach = useCallback((text: string) => {
    window.clearTimeout(noticeTimerRef.current);
    setAttachNotice("");
    if (text) noticeTimerRef.current = window.setTimeout(() => setAttachNotice(text), 60);
  }, []);

  useEffect(() => () => window.clearTimeout(noticeTimerRef.current), []);

  const resetImageDraft = useCallback(() => {
    setDraftImages(null);
    announceAttach("");
  }, [announceAttach]);

  /**
   * 대화 목록을 최신 목록 기준으로 고치고 저장한 뒤 새 목록을 돌려준다. 삭제 요청을 기다리는 동안
   * 목록이 바뀌었을 수 있으므로 클릭 당시의 sessions 대신 ref의 최신 값을 고친다.
   */
  const updateSessions = useCallback((update: (prev: SessionSummary[]) => SessionSummary[]) => {
    const next = update(sessionsRef.current);
    sessionsRef.current = next;
    setSessions(next);
    localStorage.setItem(SESSION_STORAGE_KEY, JSON.stringify(next));
    return next;
  }, []);

  /** 다른 대화를 연다. 이전 대화의 메시지, 오류, 이미지는 비우고 새 대화의 내용은 세션 조회가 채운다. */
  const openSession = useCallback((sessionId: string) => {
    // 버튼이 잠기기 직전(보내기와 같은 틱)에 눌린 클릭도 막는다. 상태 값은 아직 안 바뀌었으므로 ref를 본다.
    if (sendingRef.current) return;
    activeSessionRef.current = sessionId;
    setActiveSessionId(sessionId);
    setMessages([]);
    // 새로 연 대화는 아직 조회 전이다. 이전에 이 대화를 조회해 둔 값이 남아 있으면 조회가 끝나기 전에
    // 보내기가 켜지고, 보낸 뒤 도착한 조회 결과가 낡은 것으로 버려져 이전 기록이 화면에서 사라진다.
    // 기록 없음 안내도 같은 이유로 비운다. 둘 다 이번 조회가 끝나면 다시 정해진다.
    setLoadedSessionId("");
    setMissingSessionId("");
    setError("");
    setActiveImages([]);
    resetImageDraft();
    setImagePanelOpen(false);
  }, [resetImageDraft]);

  const addSession = useCallback(() => {
    if (sendingRef.current) return;
    const session = newSession();
    updateSessions((prev) => [session, ...prev]);
    openSession(session.id);
    setSidebarOpen(false);
  }, [openSession, updateSessions]);

  // 붙어 있는 이미지와 보낼 이미지 어느 쪽에도 남지 않은 object URL을 해제한다. 상태가 바뀐
  // 뒤에 한곳에서 정리하므로, 보내기와 빼기와 대화 전환이 각자 소유권을 따로 챙기지 않아도 된다.
  useEffect(() => {
    const inUse = new Set([...activeImages, ...(draftImages ?? [])].map((image) => image.previewUrl));
    for (const url of ownedUrlsRef.current) {
      if (!inUse.has(url)) {
        URL.revokeObjectURL(url);
        ownedUrlsRef.current.delete(url);
      }
    }
  }, [activeImages, draftImages]);

  useEffect(() => {
    const owned = ownedUrlsRef.current;
    return () => {
      for (const url of owned) URL.revokeObjectURL(url);
      owned.clear();
    };
  }, []);

  useEffect(() => {
    let saved: SessionSummary[] = [];
    try {
      saved = JSON.parse(localStorage.getItem(SESSION_STORAGE_KEY) ?? "[]");
    } catch {
      saved = [];
    }
    if (saved.length) {
      // Client-only navigation metadata is restored once after hydration.
      updateSessions(() => saved);
      activeSessionRef.current = saved[0].id;
      // eslint-disable-next-line react-hooks/set-state-in-effect
      setActiveSessionId(saved[0].id);
    } else {
      const first = newSession();
      updateSessions(() => [first]);
      activeSessionRef.current = first.id;
      setActiveSessionId(first.id);
    }
  }, [updateSessions]);

  useEffect(() => {
    let cancelled = false;
    async function checkBackend() {
      try {
        const response = await fetchWithTimeout(`${API_BASE}/readyz`, {}, 3_000);
        if (!cancelled) setBackendState(response.ok ? "ready" : "offline");
      } catch {
        if (!cancelled) setBackendState("offline");
      }
    }
    checkBackend();
    const timer = window.setInterval(checkBackend, 10_000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    if (!activeSessionId || backendState === "checking") return;
    if (backendState === "offline") return;
    // 보내는 중에 연결 상태가 바뀌어 다시 불려도 조회하지 않는다. 서버는 끝나지 않은 턴을 뺀
    // 확정본을 돌려주므로, 그대로 받으면 화면의 질문과 자라는 답이 지워진다.
    if (sendingRef.current) return;
    const epoch = turnEpochRef.current;
    let cancelled = false;
    fetchSession(activeSessionId)
      .then((session) => {
        // 조회를 시작한 뒤 턴을 보냈다면 이 응답은 그 턴보다 낡았다. 화면이 더 최신이므로 버린다.
        if (cancelled) return;
        setLoadedSessionId(activeSessionId);
        if (sendingRef.current || turnEpochRef.current !== epoch) return;
        // 대화 목록은 이 effect의 의존성이 아니므로 ref의 최신 값으로 본다.
        const summary = sessionsRef.current.find((item) => item.id === activeSessionId);
        setMissingSessionId(session === null && isUsedSession(summary) ? activeSessionId : "");
        // 서버 사본에는 이미지 칩 이름이 없다. 같은 자리의 같은 발화면 화면에 있던 칩을 이어 붙인다.
        setMessages((prev) =>
          (session?.messages ?? []).map((message, index) => {
            const shown = prev[index];
            const same = shown && shown.role === message.role && shown.content === message.content;
            return {
              id: makeId("message"),
              role: message.role,
              content: message.content,
              imageNames: same ? shown.imageNames : undefined,
              trace: normalizeTrace(message.trace),
            };
          }),
        );
        const restored = session?.active_images ?? [];
        setActiveImages((current) => fromServer(restored, current));
      })
      .catch((reason: Error) => {
        if (cancelled) return;
        setLoadedSessionId(activeSessionId);
        // 조회가 실패했으면 서버에 기록이 있는지 모른다. 기록이 없다고 단정하는 안내는 내린다.
        setMissingSessionId("");
        if (!sendingRef.current && turnEpochRef.current === epoch) setError(friendlyError(reason));
      })
    return () => {
      cancelled = true;
    };
  }, [activeSessionId, backendState]);

  useEffect(() => {
    const previousCount = messageCountRef.current;
    const previousSession = scrolledSessionRef.current;
    messageCountRef.current = messages.length;
    scrolledSessionRef.current = activeSessionId;
    const isNewMessage = messages.length !== previousCount;

    // 다른 대화를 열었거나 빈 화면이 처음 채워진 순간은 가드를 건너뛰고 무조건 끝으로 붙인다.
    // 대화를 열면 최신 메시지가 보여야 하고, 이때는 "바닥 근처인가" 판정이 의미가 없다.
    const jumpToEnd = activeSessionId !== previousSession || (previousCount === 0 && messages.length > 0);

    if (!jumpToEnd) {
      // 실제로 스크롤되는 요소를 찾는다. 지금 레이아웃은 .messages에 overflow가 없어 문서가
      // 스크롤되지만, 나중에 .messages에 overflow-y를 주더라도 그대로 동작하게 둘 다 본다.
      const pane = messagesRef.current;
      const scroller = pane && pane.scrollHeight > pane.clientHeight + 1 ? pane : document.scrollingElement;
      if (!scroller) return;

      // 사용자가 위로 올려 과거를 읽고 있으면 끌어내리지 않는다. 바닥에서 이 거리 안쪽이면
      // "따라가는 중"으로 본다. 한 줄 높이보다 넉넉해야 마지막 줄이 자랄 때 판정이 흔들리지 않는다.
      const NEAR_BOTTOM_PX = 120;
      const distanceToBottom = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight;
      if (distanceToBottom > NEAR_BOTTOM_PX) return;
    }

    // 메시지 개수가 바뀐 순간(새 턴 시작, 첫 델타로 답변 버블 등장)만 smooth로 부드럽게 붙인다.
    // 델타로 내용만 자라는 동안 smooth를 쓰면 매 토큰마다 목표가 새로 잡혀 애니메이션이
    // 목적지에 닿지 못하고 계속 재시작하며 떨린다. 그래서 그때는 auto로 즉시 붙인다.
    // 대화를 새로 여는 점프도 애니메이션 없이 즉시 끝으로 보낸다.
    const behavior = !jumpToEnd && isNewMessage ? "smooth" : "auto";
    messagesEndRef.current?.scrollIntoView({ behavior });
  }, [activeSessionId, messages, sending]);

  const activeSession = useMemo(
    () => sessions.find((session) => session.id === activeSessionId),
    [activeSessionId, sessions],
  );

  /*
   * 이미지 묶음의 세 가지 상태. 사용자가 손대지 않았으면 붙어 있는 이미지를 이어 쓰고(unchanged),
   * 넣거나 뺐으면 다음 턴에 새 목록을 보내 새 대화로 시작하고(changed), 전부 뺐으면 이미지를
   * 떼어 낸다(clearing). 서버도 같은 기준(같은 id, 같은 순서)으로 이어 쓸지 새로 시작할지 정한다.
   */
  const nextImages = draftImages ?? activeImages;
  const imagesChanged = draftImages !== null && !sameImageSet(draftImages, activeImages);
  const clearingImages = imagesChanged && nextImages.length === 0;
  // 해제를 누른 동안에도 무엇이 떨어져 나가는지 보이도록, 붙어 있던 이미지를 흐리게 남겨 둔다.
  const dockImages = clearingImages ? activeImages : nextImages;
  const activeImageIds = new Set(activeImages.map((image) => image.imageId));
  const limitNotice = `이미지는 최대 ${MAX_IMAGES}장까지 넣을 수 있습니다. 다른 이미지를 넣으려면 먼저 한 장을 빼 주세요.`;

  function openFilePicker() {
    if (nextImages.length >= MAX_IMAGES) {
      announceAttach(limitNotice);
      return;
    }
    fileInputRef.current?.click();
  }

  function selectFiles(event: ChangeEvent<HTMLInputElement>) {
    const files = Array.from(event.target.files ?? []);
    event.target.value = ""; // 같은 파일을 다시 골라도 change가 일어나게 비워 둔다
    // 보내는 중에 고른 파일은 받지 않는다. 받아도 done이 묶음을 비우면서 말없이 사라진다.
    if (!files.length || sendingRef.current) return;

    // 이미 묶음에 있는 파일(이름, 크기, 수정 시각이 모두 같은 파일)은 건너뛴다. 그대로 두면
    // 같은 그림이 따로 올라가 서로 다른 id를 받으므로 서버도 중복을 알아채지 못한다.
    const isSameFile = (a: File, b: File) => a.name === b.name && a.size === b.size && a.lastModified === b.lastModified;
    const fresh: File[] = [];
    const skipped: string[] = [];
    const known = nextImages.flatMap((image) => (image.file ? [image.file] : []));
    for (const file of files) {
      if ([...known, ...fresh].some((other) => isSameFile(other, file))) skipped.push(file.name);
      else fresh.push(file);
    }

    // 지금 보이는 묶음 뒤에 이어 붙인다. 자리가 모자라면 고른 순서대로 앞에서부터 받는다.
    const room = Math.max(MAX_IMAGES - nextImages.length, 0);
    const accepted = fresh.slice(0, room);
    const notices: string[] = [];
    if (skipped.length) notices.push(`이미 넣은 이미지는 건너뛰었습니다: ${skipped.join(", ")}.`);
    if (fresh.length && !accepted.length) notices.push(limitNotice);
    else if (accepted.length < fresh.length) {
      notices.push(`이미지는 최대 ${MAX_IMAGES}장까지 넣을 수 있어 고른 ${fresh.length}장 중 앞의 ${accepted.length}장만 넣었습니다.`);
    }
    announceAttach(notices.join(" "));
    if (!accepted.length) return;

    const added = accepted.map((file): AttachedImage => {
      const previewUrl = URL.createObjectURL(file);
      ownedUrlsRef.current.add(previewUrl);
      return { key: makeId("image"), fileName: file.name, previewUrl, file };
    });
    setDraftImages([...nextImages, ...added]);
    setImagePanelOpen(true);
  }

  function removeImage(key: string) {
    const index = nextImages.findIndex((image) => image.key === key);
    const remaining = nextImages.filter((image) => image.key !== key);
    // 누른 버튼이 사라지면 초점이 문서 맨 앞으로 떨어진다. 화면을 먼저 갱신한 뒤 바로 옆 카드의
    // 빼기 버튼으로, 남은 카드가 없으면 첨부 버튼으로 초점을 옮긴다.
    flushSync(() => setDraftImages(remaining));
    announceAttach("");
    const neighbour = remaining[index] ?? remaining[index - 1];
    const neighbourButton = neighbour
      ? document.querySelector<HTMLButtonElement>(`[data-remove-key="${neighbour.key}"]`)
      : null;
    (neighbourButton ?? attachButtonRef.current ?? composerRef.current)?.focus();
  }

  function imageDetail(image: AttachedImage) {
    if (!image.imageId || !activeImageIds.has(image.imageId)) {
      return image.file ? `${Math.ceil(image.file.size / 1024).toLocaleString()} KB · 전송 대기` : "전송 대기";
    }
    return image.kind ? (KIND_LABELS[image.kind] ?? image.kind) : "종류 확인 전";
  }

  async function sendMessage() {
    const trimmed = question.trim();
    if (!trimmed || !activeSessionId || sendingRef.current || deletingRef.current) return;
    if (loadedSessionId !== activeSessionId) return;
    sendingRef.current = true;
    turnEpochRef.current += 1;

    // 보내는 동안에는 대화를 바꿀 수 없으므로 이 턴의 결과는 언제나 지금 열린 대화의 것이다.
    const sessionId = activeSessionId;
    // 클릭한 순간의 묶음을 붙잡아 둔다. 보내는 동안에는 넣기와 빼기 버튼이 잠겨 있다.
    const imagesToSend = imagesChanged && !clearingImages ? nextImages : null;
    const clearing = clearingImages;
    const previousActiveImages = activeImages;

    const optimisticUser: ChatMessage = {
      id: makeId("message"),
      role: "user",
      content: trimmed,
      imageNames: imagesToSend?.map((image, index) => imageName(image, index)),
    };
    // 델타를 이어붙일 자리를 미리 만들어 둔다. content가 빈 문자열인 동안에는 이 버블을
    // 그리지 않고 pending 버블이 대신 서 있다가, 첫 델타가 오면 여기가 자라기 시작한다.
    const placeholder: ChatMessage = {
      id: makeId("message"),
      role: "assistant",
      content: "",
      streaming: true,
    };
    // 오직 롤백용 스냅샷이다. 화면 갱신은 아래부터 전부 함수형 갱신으로 하는데, 델타가
    // 도착하는 동안 이 배열은 이미 낡은 값이 되므로 성공 경로에서 쓰면 델타가 통째로 날아간다.
    const previousMessages = messages;
    setMessages([...messages, optimisticUser, placeholder]);
    setQuestion("");
    setSending(true);
    setError("");
    setProgress("");

    try {
      // 아직 올리지 않은 파일만 보이는 순서대로 올린다. 올린 id는 묶음에 바로 적어 두므로,
      // 턴이 실패해 다시 보낼 때는 이미 올린 이미지를 또 올리지 않는다.
      const sentImages: AttachedImage[] = [];
      const imageIds: string[] = [];
      if (imagesToSend) {
        // 진행 문구의 분모는 이번에 실제로 올릴 파일 수다. 이미 올린 이미지는 세지 않는다.
        const uploadCount = imagesToSend.filter((image) => !image.imageId && image.file).length;
        let uploaded = 0;
        for (const image of imagesToSend) {
          if (image.imageId || !image.file) {
            if (image.imageId) imageIds.push(image.imageId);
            sentImages.push(image);
            continue;
          }
          uploaded += 1;
          setProgress(`이미지를 올리는 중 (${uploaded}/${uploadCount})`);
          const imageId = await uploadAsset(image.file);
          imageIds.push(imageId);
          sentImages.push({ ...image, imageId });
          setDraftImages((prev) => prev?.map((item) => (item.key === image.key ? { ...item, imageId } : item)) ?? prev);
        }
        setProgress("");
      }

      const result = await streamTurn(
        sessionId,
        {
          request_id: makeId("turn"),
          question: trimmed,
          ...(imagesToSend ? { images: imageIds.map((imageId) => ({ image_id: imageId })) } : {}),
          ...(clearing ? { clear_images: true } : {}),
        },
        {
          onProgress: setProgress,
          onDelta: (text) => {
            // 누적은 여기서 한다. id로 placeholder를 찾아 이어붙인다.
            setMessages((prev) =>
              prev.map((message) =>
                message.id === placeholder.id
                  ? { ...message, content: message.content + text }
                  : message,
              ),
            );
          },
          onTrace: (event) => {
            // 생각 과정도 같은 placeholder에 쌓는다. 블록을 나누고 도구 결과를 맞추는 규칙은 applyTraceEvent에 있다.
            setMessages((prev) =>
              prev.map((message) =>
                message.id === placeholder.id
                  ? { ...message, trace: applyTraceEvent(message.trace ?? [], event) }
                  : message,
              ),
            );
          },
        },
      );
      // done의 answer와 trace가 최종 진실이다. 누적한 델타와 생각 과정을 신뢰하지 않고 통째로
      // 교체하므로, 델타가 유실됐거나 툴 호출 태그가 섞여 나왔거나 tool_end를 놓쳐 "실행 중"으로
      // 남은 도구가 있어도 턴이 끝나는 순간 교정된다.
      const assistant: ChatMessage = {
        ...placeholder,
        content: result.answer,
        trace: normalizeTrace(result.trace),
        streaming: false,
      };
      setMessages((prev) =>
        result.history_reset
          ? [optimisticUser, assistant]
          : prev.map((message) => (message.id === placeholder.id ? assistant : message)),
      );
      // 서버가 돌려준 목록이 진실이다. 방금 보낸 파일과 원래 붙어 있던 이미지는 이름과
      // 미리보기를 이어 쓰고, 어느 목록에도 남지 않은 object URL은 정리 effect가 해제한다.
      setActiveImages(fromServer(result.active_images ?? [], [...sentImages, ...previousActiveImages]));
      // 이 턴으로 서버에 대화가 생겼다. 기록 없음 안내가 남아 있으면 내린다.
      setMissingSessionId("");
      resetImageDraft();
      // 패널은 답을 가리지 않게 접는다. 이미지는 오른쪽 위 탭에서 언제든 다시 펼칠 수 있다.
      setImagePanelOpen(false);

      const now = Date.now();
      updateSessions((prev) =>
        prev
          .map((session) =>
            session.id === sessionId
              ? {
                  ...session,
                  title: session.title === "새 대화" ? titleFrom(trimmed) : session.title,
                  updatedAt: now,
                  used: true,
                }
              : session,
          )
          .sort((a, b) => b.updatedAt - a.updatedAt),
      );
    } catch (reason) {
      // 낙관적으로 넣은 user 메시지와 델타를 받던 placeholder를 스냅샷으로 함께 걷어낸다.
      setMessages(previousMessages);
      setQuestion(trimmed);
      setError(friendlyError(reason));
    } finally {
      sendingRef.current = false;
      setSending(false);
      setProgress("");
    }
  }

  function onComposerKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void sendMessage();
    }
  }

  /** 대화를 지운다. 목록에서 실제로 뺐으면 true, 막혔거나 서버가 거절해 남겼으면 false다. */
  async function removeSession(sessionId: string, title: string): Promise<boolean> {
    if (sendingRef.current || deletingRef.current) return false;
    deletingRef.current = true;
    setDeleting(true);
    try {
      await deleteRemoteSession(sessionId);
    } catch (reason) {
      // 서버가 오류로 답했으면(처리 중인 대화의 409 등) 목록에서도 지우지 않는다. 화면에서만
      // 사라지면 서버에 남은 대화를 다시 찾을 길이 없다.
      if (reason instanceof ServerError) {
        setError(`"${title}" 대화를 지우지 못했습니다. ${friendlyError(reason)}`);
        return false;
      }
      // 서버에 닿지 못한 경우(연결 끊김, 시간 초과)는 지운다. 온디바이스 백엔드가 꺼져 있어도
      // 대화 목록 정리는 할 수 있어야 한다.
    } finally {
      deletingRef.current = false;
      setDeleting(false);
    }
    setError(""); // 앞서 실패했던 삭제 오류가 남아 있지 않게 지운다
    // 삭제 요청을 기다리는 동안 목록이 바뀌었을 수 있으므로 최신 목록 기준으로 고친다.
    const next = updateSessions((prev) => {
      const rest = prev.filter((session) => session.id !== sessionId);
      return rest.length ? rest : [newSession()];
    });
    if (sessionId === activeSessionRef.current) openSession(next[0].id);
    return true;
  }

  /** 기록 없음 안내의 버튼. 지우고 나면 누른 버튼이 사라지므로 초점을 입력창으로 옮긴다. */
  async function removeMissingSession() {
    if (await removeSession(activeSessionId, activeSession?.title ?? "새 대화")) composerRef.current?.focus();
  }

  const statusLabel = backendState === "ready" ? "KAVA 준비됨" : backendState === "checking" ? "연결 확인 중" : "백엔드 연결 안 됨";

  /**
   * 답변 글이나 생각 과정 중 하나라도 도착하기 전까지만 pending 버블을 세운다. 그 뒤로는 자라는
   * 답변 버블 자체가 진행 상황을 보여 주므로, 둘을 같이 띄우면 KAVA가 두 번 답하는 것처럼 보인다.
   * 진행 단계 문구(progress)는 pending 버블에 두다가, 생각 과정이 보이기 시작하면 그 머리글로
   * 옮긴다. 생각 과정 없이 답변 본문만 흐를 때는 "답변을 작성하는 중"을 덧붙이지 않는다.
   * 본문이 이미 흐르고 있는데 그 문구를 붙이는 것은 정보가 아니라 소음이다.
   */
  const hasOutput = (message: ChatMessage) => message.content.length > 0 || hasVisibleTrace(message.trace);
  const isBlankPlaceholder = (message: ChatMessage) => Boolean(message.streaming) && !hasOutput(message);
  const showPending = sending && !messages.some((message) => message.streaming && hasOutput(message));
  const panelOpen = imagePanelOpen && dockImages.length > 0;
  const tabLabel = dockImages.length > 1 ? `이미지 ${dockImages.length}장` : "이미지";
  const historyLoaded = loadedSessionId === activeSessionId;
  // 이 대화의 조회가 끝났고 백엔드가 지금 연결돼 있을 때만 기록 없음 안내를 띄운다. 조회 중이거나
  // 연결이 끊긴 동안에는 서버에 기록이 있는지 알 수 없으므로, 낡은 판단을 보여 주지 않는다.
  const showMissingSession =
    historyLoaded && backendState === "ready" && missingSessionId === activeSessionId && messages.length === 0;
  const sendBlockedReason = deleting
    ? "대화를 지우는 동안에는 보낼 수 없습니다."
    : !historyLoaded && backendState === "ready"
      ? "대화를 불러오는 중입니다."
      : undefined;
  const imageCount = dockImages.length;
  const panelStatus = clearingImages
    ? { title: "다음 턴부터 이미지 문맥 해제", hint: "보내면 이미지 없이 새 대화로 시작합니다" }
    : imagesChanged
      ? {
          title: `보낼 이미지 ${imageCount}장`,
          hint: imageCount > 1 ? "다음 질문과 함께 번호 순서대로 보냅니다" : "다음 질문과 함께 보냅니다",
        }
      : {
          title: imageCount > 1 ? `KLaVA가 보는 현재 이미지 ${imageCount}장` : "KLaVA가 보는 현재 이미지",
          hint: `최대 ${MAX_IMAGES}장까지 넣을 수 있습니다`,
        };

  return (
    <main className="app-shell">
      <button
        className="mobile-menu"
        type="button"
        aria-label="대화 목록 열기"
        onClick={() => setSidebarOpen(true)}
      >
        ☰
      </button>

      {sidebarOpen && <button className="sidebar-scrim" aria-label="대화 목록 닫기" onClick={() => setSidebarOpen(false)} />}

      <aside className={`sidebar ${sidebarOpen ? "sidebar-open" : ""}`} aria-label="대화 목록">
        <div className="brand-row">
          <div className="brand-mark" aria-hidden="true">K</div>
          <div>
            <strong>KAVA</strong>
            <span>Local Vision Assistant</span>
          </div>
          <button className="close-sidebar" type="button" aria-label="대화 목록 닫기" onClick={() => setSidebarOpen(false)}>×</button>
        </div>

        {/*
          답을 받는 동안에는 대화를 바꾸거나 만들거나 지우지 못하게 잠근다. 턴의 결과가 언제나 열린
          대화에 들어가고, 서버가 처리 중인 대화를 지우려다 409를 받는 일도 없다. 잠근 이유는
          버튼의 title과 목록 위의 안내 문구로 알린다.
        */}
        <button
          className="new-chat"
          type="button"
          onClick={addSession}
          disabled={sending}
          title={sending ? NAVIGATION_LOCKED : undefined}
          aria-describedby={sending ? "navigation-locked" : undefined}
        >
          <span aria-hidden="true">＋</span> 새 대화
        </button>

        <nav className="session-list" aria-label="저장된 대화">
          <p className="section-label">최근 대화</p>
          {sending && <p className="navigation-locked" id="navigation-locked">{NAVIGATION_LOCKED}</p>}
          {sessions.map((session) => (
            <div className={`session-row ${session.id === activeSessionId ? "active" : ""}`} key={session.id}>
              <button
                type="button"
                onClick={() => { if (session.id !== activeSessionId) openSession(session.id); setSidebarOpen(false); }}
                disabled={sending}
                title={sending ? NAVIGATION_LOCKED : undefined}
              >
                <span className="session-icon" aria-hidden="true">◇</span>
                <span>{session.title}</span>
              </button>
              <button
                className="delete-chat"
                type="button"
                aria-label={`${session.title} 삭제`}
                onClick={() => void removeSession(session.id, session.title)}
                disabled={sending || deleting}
                title={sending ? NAVIGATION_LOCKED : undefined}
              >
                ×
              </button>
            </div>
          ))}
        </nav>

      </aside>

      <section className="chat-panel">
        <header className="chat-header">
          <div>
            <strong>{activeSession?.title ?? "새 대화"}</strong>
            <span>{activeImages.length ? `이미지 ${activeImages.length}장 문맥 사용 중` : "텍스트 대화"}</span>
          </div>
          <div className={`connection-pill ${backendState}`}>
            <span aria-hidden="true" /> {statusLabel}
          </div>
        </header>

        {imageCount > 0 && (
          <aside className="image-dock" aria-label="현재 이미지">
            <button
              className={`image-tab ${panelOpen ? "open" : ""}`}
              type="button"
              // 접근 가능한 이름에 화면 글자("이미지 N장")를 그대로 넣는다. 음성으로 화면 글자를 말해
              // 누르는 사용자도 찾을 수 있다. aria-controls는 패널이 실제로 있을 때만 가리킨다.
              aria-label={`${tabLabel} 미리보기 ${panelOpen ? "닫기" : "열기"}`}
              aria-expanded={panelOpen}
              aria-controls={panelOpen ? "current-image-panel" : undefined}
              onClick={() => setImagePanelOpen(!panelOpen)}
            >
              <span className="image-tab-thumb" aria-hidden="true">
                <PreviewImage
                  key={`tab-${dockImages[0].previewUrl}-${dockImages[0].imageId ?? ""}`}
                  image={dockImages[0]}
                  alt=""
                />
                <span>▧</span>
              </span>
              <span>{tabLabel}</span>
              <span aria-hidden="true">{panelOpen ? "▴" : "▾"}</span>
            </button>

            {panelOpen && (
              <section className={`image-panel ${clearingImages ? "muted" : ""}`} id="current-image-panel">
                <ol className={`image-panel-list count-${imageCount}`} aria-label="이미지 순서">
                  {dockImages.map((image, index) => (
                    <li className="image-card" key={image.key}>
                      <div className="image-panel-frame">
                        <PreviewImage
                          key={`${image.previewUrl}-${image.imageId ?? ""}`}
                          image={image}
                          alt={`${imageName(image, index)} 미리보기`}
                        />
                        <div className="image-preview-fallback"><span aria-hidden="true">▧</span>미리보기를 불러올 수 없습니다</div>
                        {imageCount > 1 && <span className="image-order" aria-hidden="true">{index + 1}</span>}
                        {!clearingImages && (
                          <button
                            className="image-remove"
                            type="button"
                            // 이름이 같은 파일이 둘이어도 버튼을 구별할 수 있게 자리를 앞에 붙인다.
                            aria-label={`${index + 1}번째 이미지 ${imageName(image, index)} 빼기`}
                            data-remove-key={image.key}
                            onClick={() => removeImage(image.key)}
                            disabled={sending}
                          >
                            ×
                          </button>
                        )}
                      </div>
                      <div className="image-card-meta">
                        <strong title={imageName(image, index)}>{imageName(image, index)}</strong>
                        <span>{imageDetail(image)}</span>
                      </div>
                    </li>
                  ))}
                </ol>
                <div className="image-panel-meta">
                  {/* 해제, 되돌리기 등으로 상태 문구가 바뀌면 화면 낭독기가 읽도록 알림 영역으로 둔다. */}
                  <div aria-live="polite"><strong>{panelStatus.title}</strong><span>{panelStatus.hint}</span></div>
                  {clearingImages ? (
                    <button type="button" onClick={resetImageDraft} disabled={sending}>유지</button>
                  ) : imagesChanged ? (
                    <button type="button" onClick={resetImageDraft} disabled={sending}>
                      {activeImages.length ? "되돌리기" : "취소"}
                    </button>
                  ) : (
                    <button type="button" onClick={() => setDraftImages([])} disabled={sending}>해제</button>
                  )}
                </div>
              </section>
            )}
          </aside>
        )}

        <div className="messages" aria-live="polite" ref={messagesRef}>
          {showMissingSession ? (
            // 목록에는 있는데 서버에 기록이 없는 대화. 빈 첫 화면을 보이면 대화가 말없이 사라진 것처럼
            // 보이므로 이유를 알리고 목록에서 지울 수 있게 한다. 새로 질문하면 이 대화로 새로 시작한다.
            <div className="missing-session">
              <div className="missing-session-mark" aria-hidden="true">!</div>
              <h1>대화 기록이 없습니다</h1>
              <p>
                이 대화 기록을 서버에서 찾을 수 없습니다. 서버가 저장 기능을 쓰기 전에 나눈 대화일 수 있습니다.
              </p>
              <p className="missing-session-hint">아래에서 새로 질문하면 이 대화에서 처음부터 다시 시작합니다.</p>
              <button
                type="button"
                onClick={() => void removeMissingSession()}
                disabled={sending || deleting}
              >
                목록에서 지우기
              </button>
            </div>
          ) : messages.length === 0 ? (
            <section className="empty-state">
              <div className="hero-mark" aria-hidden="true">K</div>
              <p className="eyebrow">PRIVATE · LOCAL · KOREAN</p>
              <h1>무엇을 함께 살펴볼까요?</h1>
              <p>질문을 입력하거나 이미지를 첨부하세요.</p>
              <div className="suggestions">
                {["이 문서의 핵심을 요약해줘", "표에서 가장 큰 값을 찾아줘", "이미지의 장면을 설명해줘"].map((suggestion) => (
                  <button type="button" key={suggestion} onClick={() => setQuestion(suggestion)}>{suggestion}<span aria-hidden="true">↗</span></button>
                ))}
              </div>
            </section>
          ) : (
            <div className="message-column">
              {messages.map((message) =>
                // 아직 한 글자도 못 받은 placeholder는 건너뛴다. 빈 버블 대신 pending 버블이 선다.
                isBlankPlaceholder(message) ? null : (
                  <article className={`message ${message.role}${message.streaming ? " streaming" : ""}`} key={message.id}>
                    <div className="avatar" aria-hidden="true">{message.role === "assistant" ? "K" : "나"}</div>
                    <div className="message-body">
                      <strong>{message.role === "assistant" ? "KAVA" : "사용자"}</strong>
                      {message.imageNames?.length ? (
                        <div className="inline-image-chips">
                          {message.imageNames.map((name, index) => (
                            <span className="inline-image-chip" key={`${index}-${name}`} title={name}>
                              <span aria-hidden="true">▧ </span>
                              <span className="inline-image-chip-name">{name}</span>
                            </span>
                          ))}
                        </div>
                      ) : null}
                      {message.role === "assistant" && (
                        <TraceSection
                          steps={message.trace}
                          live={Boolean(message.streaming)}
                          progress={message.streaming ? progress : ""}
                          imageUrl={assetUrl}
                        />
                      )}
                      {message.role === "assistant" ? (
                        // 스트리밍 중에도 그대로 마크다운으로 렌더한다. 닫히지 않은 코드펜스나
                        // 미완성 표 같은 부분 마크다운이 들어와도 remark가 그 시점의 최선으로
                        // 해석하고, 다음 델타에서 전체를 다시 파싱하며 자연히 교정된다.
                        <Markdown content={message.content} />
                      ) : (
                        // 사용자 메시지는 계속 평문이다. `#`으로 시작하는 질문이 제목으로 변해
                        // 버리는 것도 이상하고, 사용자 입력 역시 신뢰 경계 밖이라 마크다운
                        // 파서까지 태워 렌더 표면을 넓힐 이유가 없다.
                        <p>{message.content}</p>
                      )}
                    </div>
                  </article>
                ),
              )}
              {showPending && (
                <article className="message assistant pending" aria-label="KAVA가 답변을 생성하고 있습니다">
                  <div className="avatar" aria-hidden="true">K</div>
                  <div className="message-body">
                    <strong>KAVA</strong>
                    <div className="pending-row">
                      <div className="thinking"><i /><i /><i /></div>
                      {/* key를 문구로 두어 단계가 바뀔 때마다 페이드 인이 다시 돈다 */}
                      {progress && <span className="progress-label" key={progress}>{progress}</span>}
                    </div>
                  </div>
                </article>
              )}
              <div ref={messagesEndRef} />
            </div>
          )}
        </div>

        <footer className="composer-wrap">
          {error && <div className="error-banner" role="alert"><span>!</span>{error}</div>}
          {imagesChanged && !clearingImages && messages.length > 0 && (
            <p className="attachment-warning">이미지 묶음을 바꿔 보내면 이전 대화 문맥이 초기화됩니다.</p>
          )}
          {/* 비어 있어도 늘 두는 안내 영역. 처음부터 있어야 글자가 바뀔 때 화면 낭독기가 읽는다. */}
          <p className="attachment-warning attachment-notice" role="status">{attachNotice}</p>

          <div className="composer">
            <textarea
              ref={composerRef}
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              onKeyDown={onComposerKeyDown}
              placeholder={backendState === "offline" ? "백엔드를 실행한 뒤 질문하세요" : "KAVA에게 메시지 보내기"}
              aria-label="메시지 입력"
              rows={1}
              disabled={sending}
            />
            <div className="composer-actions">
              <div>
                <button ref={attachButtonRef} className="icon-button" type="button" aria-label="이미지 첨부" onClick={openFilePicker} disabled={sending}>＋</button>
                {/* 실제로 누르는 것은 위 ＋ 버튼이다. 숨은 입력은 탭 순서와 낭독 대상에서 빼고, 보내는 중에는 잠근다. */}
                <input
                  ref={fileInputRef}
                  className="visually-hidden"
                  type="file"
                  accept="image/*"
                  multiple
                  onChange={selectFiles}
                  disabled={sending}
                  tabIndex={-1}
                  aria-hidden="true"
                />
                <span>{nextImages.length ? `이미지 ${nextImages.length}/${MAX_IMAGES}` : `이미지 최대 ${MAX_IMAGES}장`}</span>
              </div>
              <button
                className="send-button"
                type="button"
                aria-label="메시지 보내기"
                onClick={() => void sendMessage()}
                disabled={!question.trim() || sending || deleting || !historyLoaded}
                title={sendBlockedReason}
              >
                ↑
              </button>
            </div>
          </div>
          <p className="local-note">KAVA는 로컬 모델의 출력을 표시합니다. 중요한 정보는 원본과 대조하세요.</p>
        </footer>
      </section>
    </main>
  );
}
