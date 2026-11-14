"""Public entrypoint. All inference commands invoke the same durable graph."""
import argparse
import json
from pathlib import Path

from .contracts import Config
from .data import inventory, save
from .graph import Engine
from .backends import ModelBackend
from .efficiency import token_plan
from .full import FullEngine
from .tool_support import capabilities, verify_service, ADAPTER_TO_FUNCTION
from .progress import ProgressPrinter


def main():
    parser = argparse.ArgumentParser(description="LangGraph가 통제하는 KLaVA 데이터 큐레이션")
    parser.add_argument("command", choices=["inspect", "capabilities", "verify-tool-service", "recommend", "plan", "budget", "schedule", "preflight", "run", "resume", "report", "export", "migrate", "request-stop", "requeue-failed", "prepare-synthesis", "release-claims", "verify-models", "authorize-retry", "acknowledge-hold", "register-audit-run", "retire-audit-run", "set-recipe-plan"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--selection", help="목표 선택 또는 준비 단계 답변 JSON. resume 또는 plan에만 사용")
    parser.add_argument("--output", help="별도 학습본 내보내기 경로")
    parser.add_argument("--original-rows", type=int, help="budget 전용: 계획할 원본 행 수. 실증 한도를 변경하지 않음")
    parser.add_argument("--new-attempts", type=int, help="budget 전용: 신규 후보 시도 수")
    parser.add_argument("--text-rows", type=int, default=0, help="schedule 전용: 대표 행 중 텍스트 행 수")
    parser.add_argument("--repair-rate", type=float, default=0.5, help="schedule 전용: 실측 복구율 또는 가정")
    parser.add_argument("--adapter",choices=sorted(ADAPTER_TO_FUNCTION),help="verify-tool-service 전용")
    parser.add_argument("--image",help="서비스 검증용 실제 이미지")
    parser.add_argument("--query",help="검색 서비스 검증 검색어")
    parser.add_argument("--progress-interval", type=float, default=30, help="진행 출력 주기(초), 기본 30")
    parser.add_argument("--no-progress", action="store_true", help="주기적 stderr 진행 출력 비활성화")
    parser.add_argument('--progress-mode', choices=['changes','heartbeat','batches'], default='changes', help='changes: 단계 변화, heartbeat: 매 주기, batches: 배치 완료와 지정 주기에 출력')
    parser.add_argument('--progress-format', choices=['full','compact'], default='full', help='진행 출력의 상세 또는 한 줄 요약 형식')
    parser.add_argument("--from-work", help="migrate 전용: 보존할 이전 전수 실행")
    parser.add_argument("--apply", action="store_true", help="requeue-failed 전용: 계획을 실제 재검수 대기열에 기록")
    parser.add_argument("--include-uncertain", action="store_true",
                        help="requeue-failed 전용: 출력 여부가 불확실한 호출의 보류 행도 명시적으로 포함")
    parser.add_argument("--held-reason", action="append",
                        help="requeue-failed 전용: 이 사유로 보류된 원본 수정 행을 판정 재사용으로 다시 수정(반복 가능)")
    parser.add_argument("--reaudit-held-reason", action="append",
                        help="requeue-failed 전용: 이 사유로 보류된 원본 수정 행을 판정부터 새로 검수(반복 가능)")
    parser.add_argument("--local-failure", action="append",
                        help="requeue-failed 전용: 로컬 모델 호출이 이 코드(model_timeout, server_error 등)로 실패해 보류된 행을 다시 처리(반복 가능)")
    parser.add_argument("--approved-bbox-changed", action="store_true",
                        help="requeue-failed 전용: 원본에 없는 좌표를 쓰거나 원본 좌표를 원본보다 많이 쓴 승인 수정 행을 판정 재사용으로 다시 수정(좌표를 지우기만 한 행은 제외, 커밋 때 이전 승인을 대체)")
    parser.add_argument("--source-code", help="migrate 전용: 이전 실행 해시에 묶인 하네스 소스")
    parser.add_argument("--call-id", help="authorize-retry 전용: 다시 보낼 것을 사용자가 승인한 호출 id")
    parser.add_argument("--plan-file", help="set-recipe-plan 전용: 사용자가 정한 레시피 계획 JSON 경로")
    parser.add_argument("--reason", help="사용자 결정 원문(authorize-retry·acknowledge-hold·retire-audit-run 등) 또는 등록 근거")
    parser.add_argument("--abandon", action="store_true",
                        help="release-claims 전용: 끝나지 않은 합성 실행을 포기하고 claim을 해제한다")
    parser.add_argument("--partial-synthesis", action="store_true",
                        help="export 전용: 배치 경계에서 멈춘 합성 전용 실행의 커밋된 승인 행만 내보낸다")
    parser.add_argument("--historical", action="store_true",
                        help="migrate 전용: 모델 배치가 다른 이전 실행의 완료 판정을 과거 기록으로 이어받는다(부분 효과는 재사용하지 않음)")
    parser.add_argument("--allow-loader-change", action="store_true",
                        help="migrate 전용: 로더·도구 구현 변경을 명시적으로 허용(부분 후보 라벨 재검사·export 재검사 전제)")
    parser.add_argument("--stop-after-batches", type=int, help="전수 run/resume: 지정한 수의 배치를 커밋한 뒤 정상 중단")
    args = parser.parse_args()
    config = Config.model_validate_json(Path(args.config).read_text())
    if args.progress_interval <= 0:
        parser.error("--progress-interval은 양수여야 합니다.")
    if args.stop_after_batches is not None and (args.stop_after_batches < 1 or config.execution_mode != "full" or args.command not in ("run", "resume")):
        parser.error("--stop-after-batches는 전수 run/resume에서 양수로 지정합니다.")
    if args.partial_synthesis and args.command != "export":
        parser.error("--partial-synthesis는 export에서만 사용합니다.")
    if args.abandon and args.command != "release-claims":
        parser.error("--abandon은 release-claims에서만 사용합니다.")
    work = Path(args.work).resolve()
    if work.is_relative_to(Path(config.repo_root).resolve()) or work.is_relative_to(Path(config.data_root).resolve()):
        parser.error("작업 경로는 저장소와 원본 데이터 밖이어야 합니다.")
    with ProgressPrinter(work, args.progress_interval, compact=args.progress_format == 'compact', batch_only=args.progress_mode == 'batches', change_only=args.progress_mode == 'changes', enabled=not args.no_progress and
            args.command in ("inspect", "recommend", "plan", "run", "resume", "export")):
        execute(args, config, parser)


def execute(args, config, parser):
    if args.command == "requeue-failed":
        from .requeue import apply, plan
        from .local_backend import FAILURE_CODES
        if set(args.local_failure or ()) - set(FAILURE_CODES):
            parser.error("--local-failure 코드는 다음 가운데 하나입니다: " + ", ".join(FAILURE_CODES))
        if args.apply:
            result = apply(args.work, args.include_uncertain, args.held_reason or (), args.approved_bbox_changed,
                           args.reaudit_held_reason or (), args.local_failure or ())
        else:
            value = plan(args.work, args.include_uncertain, args.held_reason or (), args.approved_bbox_changed,
                         args.reaudit_held_reason or (), args.local_failure or ())
            result = {**{k: v for k, v in value.items() if k != "requests"}, "requeued_rows": len(value["requests"]),
                      "applied": False, "model_calls": 0}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if args.apply or args.include_uncertain or args.held_reason or args.approved_bbox_changed or args.reaudit_held_reason or args.local_failure:
        parser.error("--apply/--include-uncertain/--held-reason/--reaudit-held-reason/--approved-bbox-changed/--local-failure는 requeue-failed에서만 사용합니다.")
    if args.command == "migrate":
        if not args.from_work or not args.source_code:
            parser.error("migrate에는 --from-work와 --source-code가 필요합니다.")
        from .migration import migrate
        result = migrate(config, args.work, args.from_work, args.source_code,
                         allow_loader_change=args.allow_loader_change, historical=args.historical)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if args.historical and args.command != "migrate":
        parser.error("--historical은 migrate에서만 사용합니다.")
    if args.command in ("register-audit-run", "retire-audit-run"):
        # Shared audit-run record next to the approval registry: one active audit run per corpus. No model call.
        import fcntl
        import sqlite3
        from . import lineage
        from .approvals import registry_path
        work = Path(args.work).resolve()
        if not args.reason:
            parser.error(args.command + "에는 --reason(등록 근거 또는 사용자 결정 원문)이 필요합니다.")
        if (work / "run.lock").exists() or args.command == "register-audit-run":
            lock = (work / "run.lock").open("a")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error("실행 중인 작업입니다(run.lock 사용 중).")
        registry = registry_path(config, work, True)
        if args.command == "register-audit-run":
            # An audit run made before the record existed: its bound config names the corpus.
            with sqlite3.connect("file:" + str(work / "journal.sqlite") + "?mode=ro", uri=True) as db:
                bound = json.loads(db.execute("SELECT value FROM meta WHERE key='binding'").fetchone()[0])["config"]
            if bound.get("execution_mode") != "full" or bound.get("synthesis_only"):
                parser.error("전수 검수 실행만 등록합니다.")
            lineage.register(registry, bound, work, args.reason)
        else:
            lineage.retire(registry, work, args.reason)
        print(json.dumps({"status": "recorded", "audit_runs": lineage.runs(registry), "model_calls": 0},
                         ensure_ascii=False, indent=2))
        return
    if args.command == "set-recipe-plan":
        # The user's recipe plan for a synthesis run, before its first synthesis batch (--plan-file: {"weights":
        # {recipe: multiplier}, "excluded": [recipe]}; --reason: the user's words). No model call.
        import fcntl
        if not args.reason or not args.plan_file:
            parser.error("set-recipe-plan에는 --plan-file과 사용자의 --reason이 필요합니다.")
        work = Path(args.work).resolve()
        if not (work / "run.lock").is_file():
            parser.error("실행 폴더가 아닙니다(run.lock 없음). --work에는 <BASE>/run을 줍니다: " + str(work))
        lock = (work / "run.lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("실행 중인 작업에는 적용할 수 없습니다(run.lock 사용 중).")
        try:
            plan = json.loads(Path(args.plan_file).read_text())
        except (OSError, ValueError) as exc:
            parser.error("계획 파일을 읽지 못했습니다: " + type(exc).__name__)
        if not isinstance(plan, dict):
            parser.error('계획 파일은 {"weights": {...}, "excluded": [...]} 형식의 객체여야 합니다.')
        from .full import set_recipe_plan
        try:
            result = set_recipe_plan(config, work, plan.get("weights") or {}, plan.get("excluded") or [], args.reason)
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps({"status": "recipe_plan_set", **result, "model_calls": 0}, ensure_ascii=False, indent=2))
        return
    if args.command == "acknowledge-hold":
        # The user read a supervisor or retrospective pause and decided to continue (reason in the user's words).
        # Only the pause that stopped the run is answered: a supervisor pause restarts the reject window, a
        # retrospective pause marks that retrospective as answered. No model call.
        import fcntl
        import sqlite3
        import time as _time
        if not args.reason:
            parser.error("acknowledge-hold에는 사용자의 --reason이 필요합니다.")
        work = Path(args.work).resolve()
        status_path = work / "runtime-status.json"
        status = json.loads(status_path.read_text()) if status_path.exists() else {}
        reason = status.get("reason")
        if status.get("status") != "awaiting_user" or reason not in ("supervisor_reject_rate_exceeded",
                                                                     "retrospective_requests_user_decision"):
            parser.error("감독·회고 정지 상태가 아닙니다: " + json.dumps(status, ensure_ascii=False))
        if not (work / "inventory.sqlite").exists() or not (work / "journal.sqlite").exists():
            parser.error("실행 폴더가 아닙니다(inventory.sqlite·journal.sqlite 없음).")
        lock = (work / "run.lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("실행 중인 작업에는 적용할 수 없습니다(run.lock 사용 중).")
        with sqlite3.connect("file:" + str(work / "inventory.sqlite") + "?mode=rw", uri=True) as db:
            meta = dict(db.execute("SELECT key,value FROM corpus_meta WHERE key IN ('supervision_ack_rowid','retrospective_acks')"))
            record = {"reason": args.reason, "pause": reason, "at": _time.time()}
            if reason == "supervisor_reject_rate_exceeded":
                # The status file may be stale (a killed process never rewrites it): the window must still be over the limit.
                after = json.loads(meta.get("supervision_ack_rowid", "0"))
                from .corpus import SUPERVISION_WINDOW
                recent = [d for (d,) in db.execute(SUPERVISION_WINDOW, (after, config.supervision_window))]
                if not (len(recent) >= config.supervision_min_samples
                        and recent.count("reject") / len(recent) > config.supervision_max_reject_rate):
                    parser.error("감독 거절률이 상한을 넘은 상태가 아닙니다(상태 파일이 오래되었을 수 있습니다).")
                record["supervision_ack_rowid"] = db.execute("SELECT COALESCE(MAX(rowid),0) FROM supervision").fetchone()[0]
            else:
                latest = db.execute("SELECT batch,payload FROM tuning ORDER BY rowid DESC LIMIT 1").fetchone()
                acks = json.loads(meta.get("retrospective_acks", "[]"))
                if not (latest and json.loads(latest[1]).get("pause") and latest[0] not in acks):
                    parser.error("답하지 않은 회고 정지 요청이 없습니다(상태 파일이 오래되었을 수 있습니다).")
                acks.append(latest[0])
                record["retrospective_acks"] = acks
        # The user's decision is recorded first; the inventory change follows.
        with sqlite3.connect("file:" + str(work / "journal.sqlite") + "?mode=rw", uri=True) as db:
            db.execute("INSERT INTO artifacts VALUES(?,?,?)", ("hold-acknowledgement:" + str(_time.time_ns()),
                       "user_hold_acknowledgement", json.dumps(record, ensure_ascii=False)))
        with sqlite3.connect("file:" + str(work / "inventory.sqlite") + "?mode=rw", uri=True) as db:
            for key in ("supervision_ack_rowid", "retrospective_acks"):
                if key in record:
                    db.execute("INSERT OR REPLACE INTO corpus_meta VALUES(?,?)", (key, json.dumps(record[key])))
        print(json.dumps({"status": "hold_acknowledged", **record, "model_calls": 0}, ensure_ascii=False))
        return
    if args.command == "authorize-retry":
        # The user explicitly accepts resending one call whose effect is unknown (e.g. a run-level judgment that
        # timed out). The old call stays in the journal as abandoned; the resume sends it once under a new id.
        import fcntl
        import sqlite3
        import time as _time
        if not args.call_id or not args.reason:
            parser.error("authorize-retry에는 --call-id와 사용자의 --reason이 필요합니다.")
        work = Path(args.work).resolve()
        lock = (work / "run.lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("실행 중인 작업에는 재전송을 승인할 수 없습니다(run.lock 사용 중).")
        with sqlite3.connect(work / "journal.sqlite") as db:
            row = db.execute("SELECT status FROM calls WHERE id=?", (args.call_id,)).fetchone()
            if not row or row[0] not in ("intent", "uncertain", "failed"):
                parser.error("재전송을 승인할 수 있는 호출이 아닙니다: " + (row[0] if row else "없음"))
            db.execute("UPDATE calls SET status='abandoned_unknown' WHERE id=?", (args.call_id,))
            db.execute("INSERT OR REPLACE INTO artifacts VALUES(?,?,?)", ("retry:" + args.call_id, "explicit_retry_authorization",
                       json.dumps({"previous_status": row[0], "reason": args.reason, "authorized_at": _time.time()}, ensure_ascii=False)))
        print(json.dumps({"status": "retry_authorized", "call_id": args.call_id, "previous_status": row[0], "model_calls": 0},
                         ensure_ascii=False))
        return
    if args.command == "release-claims":
        # An aborted synthesis run never reaches finalize; release its unused image claims explicitly.
        # Works without the run's binding (no engine, no model backend).
        import fcntl
        import sqlite3
        from .approvals import ApprovalRegistry
        work = Path(args.work).resolve()
        lock = (work / "run.lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("실행 중인 작업의 claim은 해제할 수 없습니다(run.lock 사용 중).")
        status = json.loads((work / "report.json").read_text()).get("status") if (work / "report.json").exists() else None
        if status not in ("completed", "quality_hold") and not args.abandon:
            parser.error("끝나지 않은 실행입니다. 이 경로를 다시 쓰지 않을 때만 --abandon으로 해제합니다.")
        if args.abandon:
            # Written before the claims go: a relaunch would otherwise use images another run may now own.
            save(work / "ABANDONED.json", {"reason": args.reason or "release-claims --abandon",
                                           "at": __import__("time").time()})
        registry = ApprovalRegistry(config, work, True)
        from .corpus import approved_images
        with sqlite3.connect("file:" + str(work / "inventory.sqlite") + "?mode=ro", uri=True) as db:
            kept = approved_images(db)
        ledger = sqlite3.connect(Path(registry.path).parent / "synthesis-claims.sqlite", timeout=60)
        try:
            with ledger:
                claimed = [sha for (sha,) in ledger.execute("SELECT sha FROM claims WHERE work=?", (str(work),))]
                released = [sha for sha in claimed if sha not in kept]
                ledger.executemany("DELETE FROM claims WHERE sha=? AND work=?", [(sha, str(work)) for sha in released])
        finally:
            ledger.close()
        print(json.dumps({"status": "released", "work": str(work), "released": len(released),
                          "kept_approved": len(claimed) - len(released), "model_calls": 0}, ensure_ascii=False))
        return
    if args.command == "prepare-synthesis":
        if not args.from_work or args.source_code:
            parser.error("prepare-synthesis에는 --from-work만 필요합니다.")
        from .synthesis import prepare_synthesis
        print(json.dumps(prepare_synthesis(config, args.work, args.from_work), ensure_ascii=False, indent=2))
        return
    if args.from_work or args.source_code:
        parser.error("--from-work/--source-code는 migrate·prepare-synthesis에서만 사용합니다.")
    engine_type = FullEngine if config.execution_mode == "full" else Engine
    if args.command not in ("budget", "schedule") and (args.original_rows is not None or args.new_attempts is not None):
        parser.error("계획 행 수 옵션은 budget에서만 사용합니다.")
    if args.partial_synthesis and args.command != "export":
        parser.error("--partial-synthesis는 export에서만 사용합니다.")
    if args.abandon and args.command != "release-claims":
        parser.error("--abandon은 release-claims에서만 사용합니다.")
    work = Path(args.work).resolve()
    if work.is_relative_to(Path(config.repo_root).resolve()) or work.is_relative_to(Path(config.data_root).resolve()):
        parser.error("작업 경로는 저장소와 원본 데이터 밖이어야 합니다.")
    if args.selection and args.command not in ("resume", "plan"):
        parser.error("--selection은 resume/plan에서만 사용합니다.")
    if args.command != "verify-tool-service" and any((args.adapter,args.image,args.query)):
        parser.error("서비스 옵션은 verify-tool-service에서만 사용합니다.")
    if args.command == "verify-tool-service":
        if not args.adapter:
            parser.error("verify-tool-service에는 --adapter가 필요합니다.")
        result=verify_service(config,work,args.adapter,args.image,args.query)
        result={"status":result["status"],"service":result["service"],"verification_file":str(work/"service-verification.json")}
    elif args.command == "request-stop":
        if config.execution_mode != "full" or not (work / "journal.sqlite").is_file():
            parser.error("request-stop에는 기존 전수 작업 경로가 필요합니다.")
        result = {"status": "stop_requested", "reason": "user_requested_batch_boundary", "work": str(work)}
        save(work / "stop-after-batch.json", result)
    elif args.command == "capabilities":
        result = capabilities(config.repo_root,config.tool_services)
        save(work / "tool-capabilities.json", result)
    elif args.command == "schedule":
        if args.original_rows is None:
            parser.error('schedule에는 --original-rows 대표 행 수가 필요합니다.')
        from .schedule import schedule_plan
        result = schedule_plan(args.original_rows, args.text_rows, args.new_attempts or 0,
            config.concurrency, config.target_days, config.persistent_workers,
            config.text_audit_batch_size, args.repair_rate)
        save(work / 'schedule-plan.json', result)
    elif args.command == "budget":
        if not config.efficiency_baseline_report:
            parser.error("budget에는 efficiency_baseline_report가 필요합니다.")
        result = token_plan(json.loads(Path(config.efficiency_baseline_report).read_text()),
                            args.original_rows if args.original_rows is not None else config.original_limit,
                            args.new_attempts if args.new_attempts is not None else config.new_image_limit,
                            config.planning_token_budget)
        from .data import digest
        result["baseline_sha256"] = digest(config.efficiency_baseline_report)
        save(work / "token-plan.json", result)
    elif args.command == "inspect":
        if config.execution_mode == "full":
            engine = engine_type(config, work)
            try:
                result = engine.corpus.index()
                result = {**result, **engine.corpus.select()}
                engine.corpus.set_meta("summary", result)
                engine.corpus.db.commit()
                save(work / "inventory.json", {"summary": result, "row_storage": "inventory.sqlite"})
            finally:
                engine.close()
        else:
            result = inventory(config, work)["summary"]
    elif args.command == "verify-models":
        from .backends import verify_models
        result = verify_models(config, work)
        if result["status"] != "passed":
            print(json.dumps(result, ensure_ascii=False, indent=2))
            raise SystemExit(2)
    elif args.command == "preflight":
        try:
            result = ModelBackend(config, work).preflight()
        except Exception as exc:
            result = {"status": "blocked", "reason": str(exc)}
            save(work / "preflight.json", result)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            raise SystemExit(2)
        save(work / "preflight.json", result)
    elif args.command == "plan":
        engine = engine_type(config, work)
        try:
            selection = json.loads(Path(args.selection).read_text()) if args.selection else None
            result = engine.run(resume=selection, stop_after_plan=True)
            result = {"status": result["status"], "plan": result["state"].get("plan"),
                      "pending_input": result["pending_input"]}
        finally:
            engine.close()
    else:
        if args.command == "recommend" and (config.selection or config.full_selection):
            parser.error("recommend는 목표 선택 전 진단입니다. 선택된 설정에는 run을 사용하세요.")
        if args.command == "export" and not args.output:
            parser.error("export에는 --output이 필요합니다.")
        engine = engine_type(config, work)
        try:
            if args.command == "report":
                status_path = work / "runtime-status.json"
                status = json.loads(status_path.read_text()) if status_path.exists() else {}
                result = engine.report(status=status.get("status") if status.get("status") != "settled" else None,
                                       error=status.get("reason"))
            elif args.command == "export":
                result = engine.export(args.output, partial=True) if args.partial_synthesis else engine.export(args.output)
            else:
                selection = json.loads(Path(args.selection).read_text()) if args.selection else None
                result = engine.run(resume=selection, **({"stop_after_batches": args.stop_after_batches} if args.stop_after_batches is not None else {}))
            if "state" in result:
                result = {"status": result["status"], "next_nodes": result["next_nodes"],
                          "pending_input": result["pending_input"], "usage": result["usage"]["models"],
                          "report": str(work / "report.md")}
        finally:
            engine.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
