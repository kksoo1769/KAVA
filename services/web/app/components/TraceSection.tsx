"use client";

import { memo, useId, useState } from "react";

/**
 * 생각 과정의 한 단계. 서버의 TraceStepOut과 같은 평평한 모양이다. type이 "reasoning"이면
 * text만, "tool"이면 나머지 칸만 뜻이 있다. running은 화면 전용 표식으로, tool_start는 받았지만
 * tool_end를 아직 못 받은 도구에만 붙는다. 서버가 보내는 값에는 없다.
 */
export type TraceStep = {
  type: "reasoning" | "tool";
  text: string;
  call_id: string;
  name: string;
  args: Record<string, unknown>;
  result: string;
  ok: boolean;
  image_id: string | null;
  running?: boolean;
};

/** 스트림으로 오는 생각 과정 이벤트 하나. SSE 이벤트 이름(reasoning, tool_start, tool_end)과 같다. */
export type TraceEvent =
  | { type: "reasoning"; text: string }
  | { type: "tool_start"; call_id: string; name: string; args: Record<string, unknown> }
  | { type: "tool_end"; call_id: string; name: string; ok: boolean; result: string; image_id: string | null };

const EMPTY_STEP: TraceStep = {
  type: "reasoning",
  text: "",
  call_id: "",
  name: "",
  args: {},
  result: "",
  ok: true,
  image_id: null,
};

/** 도구 인자는 객체여야 한다. 배열이나 원시 값이 오면 빈 객체로 본다. */
export function toArgs(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : {};
}

export function toImageId(value: unknown): string | null {
  return typeof value === "string" && value ? value : null;
}

/**
 * 서버가 준 trace(done 응답이나 세션 조회)를 화면용 목록으로 다듬는다. 모양이 어긋난 단계는
 * 버리고 빠진 칸은 기본값으로 채운다. 서버 값이 기준이므로 running 표식은 붙이지 않는다.
 */
export function normalizeTrace(raw: unknown): TraceStep[] {
  if (!Array.isArray(raw)) return [];
  return raw.flatMap((item): TraceStep[] => {
    if (!item || typeof item !== "object") return [];
    const step = item as Record<string, unknown>;
    if (step.type !== "reasoning" && step.type !== "tool") return [];
    return [
      {
        type: step.type,
        text: String(step.text ?? ""),
        call_id: String(step.call_id ?? ""),
        name: String(step.name ?? ""),
        args: toArgs(step.args),
        result: String(step.result ?? ""),
        ok: step.ok !== false,
        image_id: toImageId(step.image_id),
      },
    ];
  });
}

/**
 * 스트리밍 중에 받은 이벤트 하나를 생각 과정 목록에 반영한 새 목록을 돌려준다.
 *
 * 생각 글 조각은 마지막 단계도 생각 글이면 거기에 이어 붙인다. 도구 이벤트가 끼면 마지막 단계가
 * 도구가 되므로, 도구 결과 뒤에 새로 오는 생각 글은 자연히 새 블록이 된다. tool_end는 같은
 * call_id의 도구 단계를 찾아 결과로 바꾸고, 못 찾으면(tool_start 유실) 완성된 단계로 덧붙인다.
 * 이 목록은 기다리는 동안의 임시 표현이고 done의 trace가 오면 통째로 교체된다.
 */
export function applyTraceEvent(trace: TraceStep[], event: TraceEvent): TraceStep[] {
  if (event.type === "reasoning") {
    const last = trace[trace.length - 1];
    if (last?.type === "reasoning") return [...trace.slice(0, -1), { ...last, text: last.text + event.text }];
    return [...trace, { ...EMPTY_STEP, type: "reasoning", text: event.text }];
  }
  if (event.type === "tool_start") {
    return [
      ...trace,
      { ...EMPTY_STEP, type: "tool", call_id: event.call_id, name: event.name, args: event.args, running: true },
    ];
  }
  let index = -1;
  for (let i = trace.length - 1; i >= 0; i -= 1) {
    if (trace[i].type === "tool" && trace[i].call_id === event.call_id) {
      index = i;
      break;
    }
  }
  const finished: TraceStep = {
    ...EMPTY_STEP,
    type: "tool",
    call_id: event.call_id,
    name: event.name || (index >= 0 ? trace[index].name : ""),
    args: index >= 0 ? trace[index].args : {},
    result: event.result,
    ok: event.ok,
    image_id: event.image_id,
  };
  if (index < 0) return [...trace, finished];
  return trace.map((step, i) => (i === index ? finished : step));
}

/** 화면에 그릴 단계만 고른다. 공백뿐인 생각 글(줄바꿈 조각만 먼저 온 경우 등)은 그리지 않는다. */
function visibleSteps(steps: TraceStep[] | undefined) {
  return (steps ?? []).filter((step) => step.type === "tool" || step.text.trim().length > 0);
}

/** 그릴 것이 있는 생각 과정인지. 이게 거짓이면 생각 과정 칸 자체를 두지 않는다. */
export function hasVisibleTrace(steps: TraceStep[] | undefined) {
  return visibleSteps(steps).length > 0;
}

const TOOL_LABELS: Record<string, string> = {
  zoom_in: "이미지 확대",
  web_search: "웹 검색",
  calculate: "계산",
  date_calc: "날짜 계산",
  statistics: "통계 계산",
  count_text: "글자 세기",
  convert_unit: "단위 변환",
};

/** 인자 값 하나를 한 줄 글로 만든다. 너무 길면 줄이고, 전체는 title로 볼 수 있다. */
function argText(value: unknown) {
  const text = typeof value === "string" ? value : JSON.stringify(value) ?? String(value);
  return text.length > 240 ? `${text.slice(0, 240)}…` : text;
}

function ToolResult({ step }: { step: TraceStep }) {
  const resultId = useId();
  // 실패한 도구는 오류 문구가 곧 요점이라 처음부터 펼쳐 둔다. 성공 결과는 길 수 있어 접어 둔다.
  const [open, setOpen] = useState(!step.ok);
  return (
    <div className="trace-result">
      <button
        type="button"
        className="trace-result-toggle"
        aria-expanded={open}
        aria-controls={open ? resultId : undefined}
        onClick={() => setOpen(!open)}
      >
        <span className="trace-chevron" aria-hidden="true" />
        {open ? "결과 접기" : "결과 보기"}
      </button>
      {open && (
        <pre className="trace-result-body" id={resultId}>
          {step.result}
        </pre>
      )}
    </div>
  );
}

/** context는 링크 이름 앞에 붙일 도구 설명이다. 확대가 여러 번이어도 링크끼리 구별되게 한다. */
function ZoomCrop({ src, context }: { src: string; context: string }) {
  const [enlarged, setEnlarged] = useState(false);
  const [broken, setBroken] = useState(false);
  return (
    <div className={`trace-crop${enlarged ? " enlarged" : ""}`}>
      {broken ? (
        <span className="trace-crop-fallback">확대 이미지를 불러올 수 없습니다</span>
      ) : (
        <button
          type="button"
          className="trace-crop-thumb"
          aria-label={enlarged ? "확대 이미지 작게 보기" : "확대 이미지 크게 보기"}
          onClick={() => setEnlarged(!enlarged)}
        >
          {/* Agent가 주는 동적 주소라 Next Image 최적화 경로를 거치지 않는다. */}
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={src} alt="도구가 확대한 이미지" onError={() => setBroken(true)} />
        </button>
      )}
      <a
        className="trace-crop-link"
        href={src}
        target="_blank"
        rel="noopener noreferrer"
        aria-label={`${context} 결과를 새 탭에서 열기`}
      >
        새 탭에서 열기<span aria-hidden="true"> ↗</span>
      </a>
    </div>
  );
}

/**
 * zoom_in 인자를 사람이 읽을 말로 풀기 위한 값. image가 null이면 값이 있지만 1 이상의 정수가 아니라는
 * 뜻이다. 이때는 번호를 지어내지 않고 원래 값을 인자 목록에 그대로 보인다. 상자가 숫자 네 개가 아니면 box는 null이다.
 */
type ZoomArgs = { image: number | null; box: [number, number, number, number] | null; boxKey: string | null };

/**
 * zoom_in 인자를 읽는다. image는 몇 번째 입력 이미지를 확대했는지(1부터)이고 장 수가 아니다. 인자가
 * 없으면 도구의 기본값인 1이다. 상자는 실제 도구가 쓰는 bbox를 먼저 보고, 학습 형식의 bbox_2d도 받는다.
 * 좌표는 이미지 전체를 가로세로 0~1000으로 본 값이다.
 */
function readZoomArgs(args: Record<string, unknown>): ZoomArgs {
  const value = args.image;
  const image =
    value === undefined ? 1 : typeof value === "number" && Number.isInteger(value) && value >= 1 ? value : null;
  const boxKey = "bbox" in args ? "bbox" : "bbox_2d" in args ? "bbox_2d" : null;
  const raw = boxKey ? args[boxKey] : null;
  const box =
    Array.isArray(raw) && raw.length === 4 && raw.every((value) => typeof value === "number" && Number.isFinite(value))
      ? (raw as [number, number, number, number])
      : null;
  return { image, box, boxKey };
}

type ToolStepProps = {
  step: TraceStep;
  /** 이 생각 과정 안에서 몇 번째 도구인지(1부터). 같은 도구를 여러 번 불러도 이름이 겹치지 않게 쓴다. */
  order: number;
  imageUrl: (imageId: string) => string;
};

function ToolStep({ step, order, imageUrl }: ToolStepProps) {
  const state = step.running ? "running" : step.ok ? "ok" : "failed";
  const stateLabel = step.running ? "실행 중" : step.ok ? "완료" : "실패";
  const label = TOOL_LABELS[step.name];
  // zoom_in은 인자를 그대로 보이면 "image: 1"을 "이미지 1장"으로 오해하기 쉽다. 풀어 쓴 문장으로 보이고,
  // 풀어 쓴 인자(image와 읽을 수 있는 상자)는 아래 일반 인자 목록에서 뺀다. 원래 결과 JSON은 결과 토글에 그대로 있다.
  const zoom = step.name === "zoom_in" ? readZoomArgs(step.args) : null;
  const args = Object.entries(step.args).filter(
    ([key]) => !zoom || !((key === "image" && zoom.image !== null) || (zoom.box && key === zoom.boxKey)),
  );
  return (
    <li className={`trace-step trace-tool ${state}`}>
      <div className="trace-tool-head">
        <strong>{label ?? step.name}</strong>
        {label && <code className="trace-tool-name">{step.name}</code>}
        <span className={`trace-state ${state}`}>
          <span className="trace-state-mark" aria-hidden="true" />
          {stateLabel}
        </span>
      </div>
      {zoom && (
        <div className="trace-zoom">
          <p className="trace-zoom-summary">
            {zoom.image !== null ? `${zoom.image}번 이미지에서 이 영역을 확대` : "이미지에서 이 영역을 확대"}
          </p>
          {zoom.box && (
            <p className="trace-zoom-area">
              <span className="trace-zoom-label">영역</span>
              <span>
                가로 {zoom.box[0]}~{zoom.box[2]}, 세로 {zoom.box[1]}~{zoom.box[3]}
                <span className="trace-zoom-scale"> (이미지 전체를 0~1000으로 본 좌표)</span>
              </span>
            </p>
          )}
        </div>
      )}
      {args.length > 0 && (
        <dl className="trace-args" title={JSON.stringify(step.args, null, 2)}>
          {args.map(([key, value]) => (
            <div key={key}>
              <dt>{key}</dt>
              <dd>{argText(value)}</dd>
            </div>
          ))}
        </dl>
      )}
      {step.image_id && (
        // 주소가 바뀌면 새로 그려, 앞 주소에서 실패한 표시(broken)와 크게 보기 상태를 남기지 않는다.
        <ZoomCrop
          key={step.image_id}
          src={imageUrl(step.image_id)}
          context={`도구 ${order} ${label ?? step.name}`}
        />
      )}
      {!step.running && step.result && <ToolResult step={step} />}
    </li>
  );
}

type TraceSectionProps = {
  steps: TraceStep[] | undefined;
  /** 이 답변이 아직 스트리밍 중인지. 도는 동안은 펼쳐 두고, 끝나는 순간 접는다. */
  live: boolean;
  /** 지금 진행 단계 문구. 스트리밍 중에만 머리글에 보여 준다. */
  progress?: string;
  imageUrl: (imageId: string) => string;
};

/**
 * 답변 위에 놓는 접이식 "생각 과정" 칸. 생각 글과 도구 사용을 일어난 순서대로 보여 준다.
 *
 * 사용자가 손대지 않았으면 펼침 상태는 live를 따른다. 스트리밍 중에는 펼쳐서 생각이 자라는
 * 모습을 보여 주고, done이 오면 접어서 답변이 앞에 서게 한다. 스트리밍 중에 사용자가 머리글을 눌렀거나
 * 목록 안을 누르거나 초점을 옮겼으면(결과 펼치기, 확대본 크게 보기, 키보드로 둘러보기 등) done이 와도
 * 그 상태를 그대로 둔다. 읽던 목록이 갑자기 사라지면 읽던 자리와 펼쳐 둔 결과, 초점을 잃기 때문이다.
 * 그래서 저절로 접힐 때는 초점이 목록 안에 있을 수 없다. 세션 조회로 되살린 답변은 처음부터 live가
 * 거짓이라 접힌 채로 시작한다.
 */
function TraceSection({ steps, live, progress, imageUrl }: TraceSectionProps) {
  const bodyId = useId();
  // 사용자가 직접 고른 펼침 상태. null이면 아직 손대지 않았다는 뜻이고, 그동안은 live를 따른다.
  const [choice, setChoice] = useState<boolean | null>(null);
  const [wasLive, setWasLive] = useState(live);
  if (wasLive !== live) {
    setWasLive(live);
    if (live) setChoice(null);
  }
  const open = choice ?? live;
  // 목록 안을 누르거나 초점을 옮긴 것도 "펼쳐 두겠다"는 선택으로 본다. 이미 고른 상태는 덮지 않는다.
  const keepOpen = () => {
    if (choice === null) setChoice(true);
  };

  const shown = visibleSteps(steps);
  if (!shown.length) return null;

  const tools = shown.filter((step) => step.type === "tool");
  const failed = tools.filter((step) => !step.running && !step.ok).length;
  const toolSummary = tools.length
    ? `도구 ${tools.length}번 사용${failed ? `, ${failed}번 실패` : ""}`
    : "도구 사용 없음";
  const summary = live ? progress || (tools.length ? toolSummary : "") : toolSummary;
  const lastIndex = shown.length - 1;

  return (
    // 메시지마다 이름 붙은 영역(landmark)이 생기지 않게 평범한 div로 둔다. 이름은 머리글 버튼이 준다.
    <div className={`trace${live ? " live" : ""}`}>
      <button
        type="button"
        className="trace-toggle"
        aria-expanded={open}
        aria-controls={open ? bodyId : undefined}
        onClick={() => setChoice(!open)}
      >
        {live ? (
          <span className="trace-dots" aria-hidden="true"><i /><i /><i /></span>
        ) : (
          <span className="trace-mark" aria-hidden="true" />
        )}
        <span className="trace-title">{live ? "생각하는 중" : "생각 과정"}</span>
        {summary && (
          // key를 문구로 두어 진행 단계가 바뀔 때마다 페이드 인이 다시 돈다
          <span className="trace-summary" key={summary}>{summary}</span>
        )}
        <span className="trace-chevron" aria-hidden="true" />
      </button>
      {open && (
        // 답변 목록 전체가 aria-live라서, 토큰마다 자라는 생각 글까지 낭독되면 소음이 된다.
        // 단계 목록만 낭독 대상에서 빼고, 진행 상황은 위 머리글의 문구로 알린다.
        <ol className="trace-steps" id={bodyId} aria-live="off" onClick={keepOpen} onFocus={keepOpen}>
          {shown.map((step, index) =>
            step.type === "reasoning" ? (
              <li className="trace-step trace-thought-step" key={`thought-${index}`}>
                <p className={`trace-thought${live && index === lastIndex ? " typing" : ""}`}>{step.text.trim()}</p>
              </li>
            ) : (
              <ToolStep
                key={`tool-${step.call_id || index}`}
                step={step}
                order={tools.indexOf(step) + 1}
                imageUrl={imageUrl}
              />
            ),
          )}
        </ol>
      )}
    </div>
  );
}

/**
 * 메시지 목록은 토큰이 올 때마다 전체가 다시 그려진다. 지난 답변의 생각 과정은 steps 배열과
 * imageUrl이 그대로라 memo로 다시 그리지 않는다. 지금 자라는 답변만 새로 그린다.
 */
export default memo(TraceSection);
