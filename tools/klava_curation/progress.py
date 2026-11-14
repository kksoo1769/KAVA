"""Periodic progress lines for the terminal, without inference or run-lock mutation."""
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import argparse
import fcntl
import json
from pathlib import Path
import sqlite3
import sys
import threading
import time


TERMINAL = {"completed", "quality_hold", "awaiting_user", "planned", "runtime_error", "usage_limit"}
PHASES = {"prepare_originals": "원본 검수 준비",
    "judge_originals": "원본 판정", "write_candidate": "복구·합성본 작성", "review_candidate": "독립 검수",
    "diagnose": "부족 진단", "prepare": "합성 준비", "quantity": "수량 계획", "interpret": "최종 해석",
    "audit_chunk": "원본 검수·복구", "synthesize_chunk": "합성", "audit_loops": "감독·회고", "synthesis_loops": "감독·회고", "index": "원본·이미지 인덱싱",
    "independent_review": "독립 검수"}
STATUS = {"running": "진행 중", "indexing": "인덱싱 중", "not_started": "실행 전", "completed": "완료",
    "quality_hold": "완료·일부 보류", "awaiting_user": "입력 대기", "planned": "계획 완료",
    "runtime_error": "중단", "usage_limit": "사용량 제한으로 중단", "indexed": "원본 준비 완료"}


@contextmanager
def readonly(path):
    db = sqlite3.connect("file:" + str(Path(path).resolve()) + "?mode=ro", uri=True, timeout=2)
    try:
        yield db
    finally:
        db.close()


def json_file(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def snapshot(work, active=False):
    work = Path(work)
    lock = work / "run.lock"
    if lock.exists():
        with lock.open("r") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
                fcntl.flock(handle, fcntl.LOCK_UN)
            except BlockingIOError:
                active = True
    report = json_file(work / "report.json", {})
    runtime = json_file(work / "runtime-status.json", {})
    result = {"checked_at": datetime.now(timezone.utc).isoformat(), "work": str(work.resolve()),
        "status": "running" if active else runtime.get("status", report.get("status", "not_started")),
        "phase": None, "total_original_rows": None, "indexed_rows": 0, "judged_rows": 0,
        "finalized_original_rows": 0, "quality_approved_outcomes": 0, "held_outcomes": 0,
        "synthesis_attempts": 0, "calls": {}, "known_tokens": {}, "models": {},
        "missing_usage_calls": 0, "reused_source_judgments": 0, "reused_final_outcomes": 0,
        "failure_records": 0, "unreviewed_rows": 0, "historical_calls": 0, "historical_unresolved_calls": 0}
    result['deterministic_dispositions'] = 0
    result['representative_rows'] = None
    if result["status"] == "settled":
        result["status"] = report.get("status", "not_started")
    result["reason"] = runtime.get("reason", report.get("error")) if not active else None
    state = report.get("state", {})
    result["phase"] = next(iter(report.get("next_nodes", [])), None)
    summary = state.get("inventory", {}).get("summary", {})
    inv = json_file(work / "inventory.json", {})
    summary = inv.get("summary", summary)
    corpus = work / "inventory.sqlite"
    if corpus.exists():
        with readonly(corpus) as db:
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "corpus_meta" in tables:
                row = db.execute("SELECT value FROM corpus_meta WHERE key='summary'").fetchone()
                if row:
                    summary = json.loads(row[0])
                result["indexed_rows"] = db.execute("SELECT COALESCE(MAX(ordinal),0) FROM corpus_rows").fetchone()[0]
                result["finalized_original_rows"] = db.execute("SELECT COUNT(*) FROM judgments").fetchone()[0]
                if 'audit_queue' in tables:
                    result['representative_rows'] = db.execute('SELECT COUNT(*) FROM audit_queue').fetchone()[0]
                    result['deterministic_dispositions'] = db.execute('SELECT COUNT(*) FROM dispositions').fetchone()[0]
                result["quality_approved_outcomes"] = db.execute("SELECT COUNT(*) FROM results WHERE status='approved'").fetchone()[0]
                result["held_outcomes"] = db.execute("SELECT COUNT(*) FROM results WHERE status!='approved'").fetchone()[0]
                result["synthesis_attempts"] = db.execute("SELECT COUNT(*) FROM results WHERE is_new=1").fetchone()[0]
                row = db.execute("SELECT value FROM corpus_meta WHERE key='index_complete'").fetchone()
                result["index_complete"] = bool(row and json.loads(row[0]))
    if "original_rows" in summary:
        result["total_original_rows"] = summary["original_rows"]
    elif summary.get("pilot_rows") is not None:
        result["total_original_rows"] = summary["pilot_rows"]
    journal = work / "journal.sqlite"
    if journal.exists():
        with readonly(journal) as db:
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            result["calls"] = dict(db.execute("SELECT status,COUNT(*) FROM calls GROUP BY status"))
            result["judged_rows"] = db.execute("SELECT COUNT(*) FROM artifacts WHERE kind='original_judgment'").fetchone()[0]
            result["decisions"] = dict(db.execute("SELECT json_extract(payload,'$.decision'),COUNT(*) FROM artifacts WHERE kind='original_judgment' GROUP BY 1"))
            result["failure_records"] = db.execute("SELECT COUNT(*) FROM artifacts WHERE kind='item_failure'").fetchone()[0]
            result["unreviewed_rows"] = db.execute("SELECT COUNT(*) FROM artifacts WHERE kind='original_judgment' AND json_extract(payload,'$.audit_completed')=0").fetchone()[0]
            call_source = "calls"
            if "prior_calls" in tables:
                result["historical_calls"] = db.execute("SELECT COUNT(*) FROM prior_calls").fetchone()[0]
                result["historical_unresolved_calls"] = db.execute("SELECT COUNT(*) FROM prior_calls WHERE status IN ('intent','uncertain','failed')").fetchone()[0]
                call_source = "(SELECT request,response FROM calls UNION ALL SELECT request,response FROM prior_calls)"
            if "original_rows" not in summary:
                result["finalized_original_rows"] = len(state.get("inventory", {}).get("rows", [])) if state.get("status") in ("completed", "quality_hold") else 0
                result["quality_approved_outcomes"] = len(state.get("approved", []))
                result["held_outcomes"] = len(state.get("held", []))
            row = db.execute("SELECT node FROM calls ORDER BY started DESC LIMIT 1").fetchone()
            if row:
                result["phase"] = row[0]
            for model, count, missing, input_tokens, output_tokens, cached, total in db.execute(f"""
                SELECT json_extract(request,'$.model[0]'),COUNT(*),
                    SUM(CASE WHEN json_extract(response,'$.token_usage') IS NULL THEN 1 ELSE 0 END),
                    SUM(json_extract(response,'$.token_usage.input')),SUM(json_extract(response,'$.token_usage.output')),
                    SUM(json_extract(response,'$.token_usage.cached')),SUM(json_extract(response,'$.token_usage.total'))
                FROM {call_source} GROUP BY 1"""):
                result["models"][model] = {"calls": count, "missing_usage_calls": missing,
                    "input": input_tokens or 0, "output": output_tokens or 0, "cached": cached or 0, "total": total or 0}
                result["missing_usage_calls"] += missing
            totals = Counter()
            for model in result["models"].values():
                totals.update({k: model[k] for k in ("input", "output", "cached", "total")})
            result["known_tokens"] = dict(totals)
            for (payload,) in db.execute("SELECT payload FROM events WHERE kind='approval_reused'"):
                kind = json.loads(payload)["kind"]
                result["reused_source_judgments" if kind == "source" else "reused_final_outcomes"] += 1
    if not active and result["status"] == "not_started" and result.get("index_complete"):
        result.update(status="indexed", phase="index")
    plan = json_file(work / "plan.json", state.get("plan", {}))
    result["synthesis_attempt_target"] = plan.get("scheduled_attempts", plan.get("max_new_attempts"))
    if result["total_original_rows"]:
        denominator = result['representative_rows'] if result['representative_rows'] is not None else result['total_original_rows']
        result["judged_percent"] = 100 * result["judged_rows"] / denominator if denominator else 100
        result["finalized_percent"] = 100 * result["finalized_original_rows"] / denominator if denominator else 100
    else:
        result["judged_percent"] = result["finalized_percent"] = None
    return result


def format_progress(value, compact=False):
    now = datetime.fromisoformat(value["checked_at"]).astimezone().strftime("%H:%M:%S")
    total = value.get('representative_rows') if value.get('representative_rows') is not None else value["total_original_rows"]
    denominator = f"{total:,}" if total is not None else "집계 중"
    percent = f" ({value['finalized_percent']:.4f}%)" if value["finalized_percent"] is not None else ""
    calls = value["calls"]
    count = sum(calls.values())
    pending = calls.get("intent", 0) + calls.get("uncertain", 0)
    phase = PHASES.get(value["phase"], value["phase"] or "원본 인덱싱")
    if compact:
        running = calls.get('intent', 0) if value['status'] == 'running' else 0
        uncertain = calls.get('uncertain', 0) + calls.get('intent', 0) - running + value.get('historical_unresolved_calls', 0)
        line = (f"[{now}] {STATUS.get(value['status'], value['status'])} · {phase} | "
            f"판정 {value['judged_rows']:,}/{denominator} · 커밋 {value['finalized_original_rows']:,} | "
            f"승인 {value['quality_approved_outcomes']:,} · 보류 {value['held_outcomes']:,} | "
            f"호출 완료 {calls.get('completed', 0):,} · 진행 {running:,} · 미확정 {uncertain:,}")
        if value.get('reason'):
            line += ' | ' + value['reason']
        return line
    line = (f"[{now}] {STATUS.get(value['status'], value['status'])} · {phase} | "
        f"원본 판정 {value['judged_rows']:,}/{denominator} · 최종 처리 {value['finalized_original_rows']:,}/{denominator}{percent} | "
        f"승인 결과 {value['quality_approved_outcomes']:,} · 보류 {value['held_outcomes']:,} | "
        f"호출 {count:,} (완료 {calls.get('completed', 0):,}, 미확정 {pending:,}) | "
        f"확인 토큰 {value['known_tokens'].get('total', 0):,} · 재사용 {value['reused_source_judgments']:,}행")
    if value["missing_usage_calls"]:
        line += f" · 사용량 미확인 {value['missing_usage_calls']}회"
    if value.get("synthesis_attempt_target") is not None:
        line += f" · 합성 시도 {value['synthesis_attempts']:,}/{value['synthesis_attempt_target']:,}"
    if value.get("failure_records"):
        line += f" · 실패 보류 {value['failure_records']:,}건(미검수 {value['unreviewed_rows']:,}행)"
    if value.get("historical_calls"):
        line += f" · 이전 호출 {value['historical_calls']:,}회(미해결 {value['historical_unresolved_calls']:,})"
    if value.get("reason"):
        line += f" | 사유: {value['reason']}"
    if value.get('representative_rows') is not None:
        line += f" · 결정적 처리 {value['deterministic_dispositions']:,}행(의미 검수 제외)"
    return line


class ProgressPrinter:
    def __init__(self, work, interval=30, enabled=True, stream=None, active=True, change_only=False, compact=False, persist=True, batch_only=False):
        self.work, self.interval, self.enabled = Path(work), interval, enabled
        self.stream = stream or sys.stderr
        self.active = active
        self.compact, self.persist = compact, persist
        self.batch_only = batch_only
        self.stop = threading.Event()
        self.thread = None
        self.change_only = change_only
        self.last_signature = None
        self.last_output = 0

    def emit(self, force=False):
        try:
            value = snapshot(self.work, active=self.active)
            if self.persist:
                self.work.mkdir(parents=True, exist_ok=True)
                path = self.work / "session-progress.json"
                tmp = path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
                tmp.replace(path)
            signature = (value['status'], value['phase'], int(value.get('finalized_percent') or 0),
                         value.get('failure_records'), value.get('reason'))
            if self.batch_only:
                signature = (value['status'], value['finalized_original_rows'], value['synthesis_attempts'], value.get('reason'))
            heartbeat = self.interval if self.batch_only else 300
            if force or (not self.change_only and not self.batch_only) or signature != self.last_signature or time.monotonic() - self.last_output >= heartbeat:
                print(format_progress(value, self.compact), file=self.stream, flush=True)
                self.last_signature, self.last_output = signature, time.monotonic()
            return value
        except (OSError, sqlite3.Error, ValueError, KeyError) as exc:
            print(f"[진행 조회 지연] {type(exc).__name__}", file=self.stream, flush=True)
            return {}

    def loop(self):
        while not self.stop.wait(min(30, self.interval) if self.batch_only else self.interval):
            self.emit()

    def __enter__(self):
        if self.enabled:
            self.emit()
            self.thread = threading.Thread(target=self.loop, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *_):
        if self.enabled:
            self.stop.set()
            self.thread.join()
            self.active = False
            self.emit(force=True)


def main():
    parser = argparse.ArgumentParser(description="모델 호출 없이 큐레이션 진행 상태를 주기적으로 출력")
    parser.add_argument("--work", required=True)
    parser.add_argument("--interval", type=float, default=30)
    parser.add_argument("--once", action="store_true")
    parser.add_argument('--format', choices=['full', 'compact'], default='full')
    parser.add_argument('--mode', choices=['heartbeat', 'batches'], default='heartbeat')
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("interval must be positive")
    progress = ProgressPrinter(args.work, args.interval, active=False, stream=sys.stdout, compact=args.format == 'compact', persist=False, batch_only=args.mode == 'batches')
    while True:
        value = progress.emit()
        if args.once or value.get("status") in TERMINAL:
            break
        progress.stop.wait(min(30, args.interval) if args.mode == 'batches' else args.interval)


if __name__ == "__main__":
    main()
