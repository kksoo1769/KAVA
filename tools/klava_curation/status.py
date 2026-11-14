"""Read-only status for the operator: shared ledgers, every run folder, one run's costs and loops.
Never calls a model and never writes.

$PY -m tools.klava_curation.status --runs <root>          every run folder under <root>: kind, step, state, next step
$PY -m tools.klava_curation.status [--work <BASE>/run] [--rejections N] [--full] [--receipt-models]
--full adds per-role call costs and result counts; --receipt-models lists the models, providers and account kinds of the
run's completed receipts (its own and inherited), which a model registry must list before migrating the run. Both scan
whole tables (minutes on a multi-million-row run).
"""
import argparse
import json
from pathlib import Path
import sqlite3

TAVILY = str(Path.home() / ".local/state/klava-curation/tavily-credits.sqlite")


def readonly(path):
    return sqlite3.connect("file:" + str(path) + "?mode=ro", uri=True, timeout=30)


def table(db, query, parameters=()):
    try:
        return db.execute(query, parameters).fetchall()
    except sqlite3.OperationalError:
        return []  # a table that does not exist yet


def ledgers(tavily=TAVILY):
    value = {}
    if Path(tavily).exists():
        with readonly(tavily) as db:
            value["tavily"] = dict(table(db, "SELECT status,COUNT(*) FROM searches GROUP BY status"))
    return value


def run_status(work, rejections=10, full=False):
    work = Path(work)
    value = {"work": str(work)}
    for name in ("runtime-status.json", "supervision.json"):
        if (work / name).exists():
            value[name] = json.loads((work / name).read_text())
    if (work / "manifest-appended.json").exists():  # training manifests that grew after indexing; new lines not in this run
        try:
            value["manifest_appended"] = json.loads((work / "manifest-appended.json").read_text())
        except (OSError, ValueError) as exc:
            value["manifest_appended"] = {"unreadable": type(exc).__name__}
    if (work / "retrospective.json").exists():
        value["retrospective_latest"] = json.loads((work / "retrospective.json").read_text()).get("latest")
    if full and (work / "journal.sqlite").exists():
        with readonly(work / "journal.sqlite") as db:
            value["calls_by_role"] = [{"role": role, "status": status, "calls": n, "cost_usd": round(cost or 0, 4)}
                for role, status, n, cost in table(db, """SELECT json_extract(request,'$.role'),status,COUNT(*),
                    SUM(COALESCE(json_extract(response,'$.cost_usd'),0)) FROM calls GROUP BY 1,2 ORDER BY 1,2""")]
    if (work / "inventory.sqlite").exists():
        with readonly(work / "inventory.sqlite") as db:
            if full:
                value["results"] = dict(table(db, "SELECT status,COUNT(*) FROM results GROUP BY status"))
            logged = table(db, "SELECT batch,kind,stats FROM batch_log ORDER BY rowid")
            value["batches_logged"] = len(logged)
            value["last_batch"] = logged[-1][0] if logged else None
            # Counts after supervisor holds, summed from the per-batch log (cheap; no scan of results).
            totals = {"attempts": 0, "approved": 0, "held": 0}
            reasons = {}
            for _, _, stats in logged:
                for entry in json.loads(stats).get("operation", {}).values():
                    for key in totals:
                        totals[key] += entry[key]
                    for reason, count in entry["held_reasons"].items():
                        reasons[reason] = reasons.get(reason, 0) + count
            value["logged_totals"] = totals
            value["top_held_reasons"] = dict(sorted(reasons.items(), key=lambda kv: -kv[1])[:10])
            # Held rows: rejections, and (records of earlier runs) screening rejections a confirming model could not check.
            value["recent_supervisor_rejections"] = [
                {"result_id": r, "operation": op, "severity": sev, "decision": d, "reasons": json.loads(payload).get("reasons", []),
                 **({"screening_reasons": json.loads(payload)["screening"].get("reasons", [])} if "screening" in json.loads(payload) else {})}
                for r, op, sev, d, payload in table(db, """SELECT result_id,operation,severity,decision,payload FROM supervision
                    WHERE decision='reject' OR json_extract(payload,'$.unconfirmed_rejection') ORDER BY rowid DESC LIMIT ?""", (rejections,))]
    return value


def receipt_models(work):
    """Completed receipts of a run's journal by model, effort, provider and account kind (inherited calls included)."""
    counts = {}
    with readonly(Path(work) / "journal.sqlite") as db:
        for name in ("calls", "prior_calls"):
            for model, effort, provider, auth, n in table(db, """SELECT json_extract(response,'$.model'),json_extract(response,'$.effort'),
                    json_extract(response,'$.model_provider'),json_extract(response,'$.auth_type'),COUNT(*)
                    FROM %s WHERE status='completed' GROUP BY 1,2,3,4""" % name):
                key = (model, effort, provider, auth)
                counts[key] = counts.get(key, 0) + n
    return [{"model": m, "effort": e, "model_provider": p, "auth_type": a, "calls": n}
            for (m, e, p, a), n in sorted(counts.items(), key=lambda kv: -kv[1])]


def held(lock):
    """True when a process holds the run lock (the run is executing).

    Read from /proc/locks instead of taking the lock: a probe holding it for a moment would make a run that
    starts at that moment fail with run_already_active.
    """
    import os
    if not lock.exists():
        return False
    stat = lock.stat()
    key = "%02x:%02x:%d" % (os.major(stat.st_dev), os.minor(stat.st_dev), stat.st_ino)
    try:
        return any(line.split()[1] == "FLOCK" and key in line.split() for line in Path("/proc/locks").read_text().splitlines()
                   if len(line.split()) > 5)
    except OSError:
        return None  # unknown


def step(base, synthesis, record=None):
    """The runner step a folder has reached, from the files each step leaves (see the runner templates)."""
    run = base / "run"
    if (run / "ABANDONED.json").exists():
        return "abandoned", None
    if record and record.get("state") != "active":
        return record["state"], None  # a superseded or retired audit run never runs again
    if (base / "UNUSED.json").exists() and not record:
        # Set aside before it held claims or judgments (e.g. a failed prepare); a label only, the runner does not check
        # it. An active audit run keeps its real step: the lineage ledger still counts it.
        return "unused", None
    if not (base / "frozen-runtime" / "FROZEN.json").exists():
        return "config_only", "--freeze"
    if run.exists() and not (run / "inventory.sqlite").exists() or (
            not synthesis and (run / "inventory.sqlite").exists() and not (run / "migration.json").exists()):
        return "partial_prepare", "use a new folder (a failed prepare is not resumed)"
    if not (run / "inventory.sqlite").exists():
        return "frozen", "--prepare --from <audit run folder>"
    if synthesis and not (run / "plan.json").exists():
        return "prepared", "--verify-models (and --verify-search when web_search is used), then --plan"
    if not (run / ".first-check-done").exists():
        if synthesis:
            return "planned", "--stop-after-batches 1 (first check)"
        return "prepared", "--verify-models, then --stop-after-batches N (first check; N = ceil(requeued / batch_size) + 1)"
    if (base / "export").exists():
        return "exported", None
    return "first_check_done", "no argument (continue)"


def overview(root):
    from .lineage import runs
    folders, recorded = [], {}
    for base in sorted(p for p in Path(root).iterdir() if (p / "config.json").is_file()):
        try:
            config = json.loads((base / "config.json").read_text())
            if config.get("approval_registry") and config["approval_registry"] not in recorded:
                recorded[config["approval_registry"]] = {r["work"]: r for r in runs(config["approval_registry"])}
        except (OSError, ValueError, sqlite3.Error) as exc:
            folders.append({"folder": str(base), "error": type(exc).__name__ + ": " + str(exc)[:200]})
            continue
        synthesis = bool(config.get("synthesis_only"))
        entry = recorded.get(config.get("approval_registry"), {}).get(str((base / "run").resolve()))
        name, following = step(base, synthesis, entry)
        value = {"folder": str(base), "kind": "synthesis" if synthesis else "audit", "step": name, "next_runner_step": following,
                 "executing": held(base / "run" / "run.lock")}
        for label, path in (("runner", base / "runner-status.json"), ("runtime", base / "run" / "runtime-status.json")):
            if path.exists():
                state = json.loads(path.read_text())
                value[label] = {k: state[k] for k in ("status", "reason", "next", "checked_at") if state.get(k)}
        if (base / "run" / "synthesis-base.json").exists():
            value["synthesis_source"] = json.loads((base / "run" / "synthesis-base.json").read_text()).get("synthesis_base")
        if (base / "run" / "migration.json").exists():
            value["audit_source"] = json.loads((base / "run" / "migration.json").read_text()).get("source_work")
        if entry:
            value["audit_record"] = {k: entry[k] for k in ("state", "successor") if entry[k]}
        if (base / "run" / "inventory.sqlite").exists():
            with readonly(base / "run" / "inventory.sqlite") as db:
                logged = table(db, "SELECT COUNT(*) FROM batch_log")
                value["batches_logged"] = logged[0][0] if logged else 0
        folders.append(value)
    audit_runs = [r for entries in recorded.values() for r in entries.values()]
    return {"runs": folders, "audit_runs_recorded": audit_runs}


def main():
    parser = argparse.ArgumentParser(description="읽기 전용 운영 상태(모델 호출 없음)")
    parser.add_argument("--runs", help="작업 폴더들의 상위 폴더: 폴더마다 종류·단계·상태·다음 runner 단계")
    parser.add_argument("--work", help="실행 폴더(<BASE>/run). 생략하면 공용 원장만")
    parser.add_argument("--rejections", type=int, default=10, help="최근 감독 거절 표본 수")
    parser.add_argument("--full", action="store_true", help="역할별 호출·비용과 결과 수(전체 표 조회, 큰 실행에서는 수 분)")
    parser.add_argument("--receipt-models", action="store_true",
                        help="--work 실행의 완료 영수증에 남은 모델·공급자·계정 종류(이관 전 레지스트리 점검, 전체 표 조회)")
    parser.add_argument("--tavily", default=TAVILY)
    args = parser.parse_args()
    value = {"ledgers": ledgers(args.tavily)}
    if args.runs:
        value.update(overview(args.runs))
    if args.work:
        value["run"] = run_status(args.work, args.rejections, args.full)
        if args.receipt_models:
            value["run"]["receipt_models"] = receipt_models(args.work)
    print(json.dumps(value, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
