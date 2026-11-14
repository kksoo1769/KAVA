"""Offline requeue of rows held because a model call gave no usable judgment or result.

No model call is made here. The command selects held representatives whose
audit call completed without judging the row, or whose audit, draft or
independent review failed in a way the user names, and asks the next run to
process them again before the main cursor advances:

* ``reaudit``: the original audit failed, so the row is judged from scratch.
* ``repair``: the audit completed and only draft/review failed, so the
  completed judgment (with its receipt journal) is reused and only the
  recovery path runs again.

Ambiguous effects (``uncertain``/``intent``) may have produced output that was
never received. They are excluded unless the user explicitly includes them;
the original quarantined record is preserved either way.

``reaudit_held_reasons`` requeues holds with those reasons for a fresh judgment instead of reusing the old one.
``local_codes`` requeues holds whose local model call failed with one of those codes (local_backend.FAILURE_CODES, e.g.
model_timeout, server_error): such a call bills nothing, so the user may ask for it to be sent again.
``approved_bbox_changed`` also requeues approved original recoveries that added or moved a box relative to the
original row (the box guard did not exist yet; deleting boxes, e.g. with a removed question-answer pair, is allowed);
their commit replaces the earlier approval.
"""
from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import sqlite3

from .data import boxes_preserved, encode, save

AMBIGUOUS = ("uncertain", "intent")


def classify(failure, include_uncertain, local_codes=()):
    code = ((failure or {}).get("service_error") or {}).get("code")
    if failure and failure.get("status") == "failed" and code in local_codes:
        return "local_failure:" + code
    if failure and failure.get("status") == "completed" and failure.get("reason") == "audit_did_not_judge_each_row_once":
        return "audit_incomplete_completed_call"
    if include_uncertain and failure and failure.get("status") in AMBIGUOUS:
        return "ambiguous_effect_explicitly_included"
    # A call of an earlier run that ended without a recorded result is quarantined instead of resent; the user may
    # include it like any ambiguous effect.
    if include_uncertain and failure and failure.get("reason") == "historical_effect_quarantined_no_automatic_retry":
        return "historical_effect_explicitly_included"
    return None


def receipt_work(journal, work, call_id):
    """Journal that holds the completed audit call; None when it cannot be proven."""
    if not call_id:
        return None
    if journal.execute("SELECT 1 FROM calls WHERE id=? AND status='completed'", (call_id,)).fetchone():
        return str(work)
    for (origin,) in journal.execute("SELECT origin FROM prior_calls WHERE id=? AND status='completed'", (call_id,)):
        path = Path(origin) / "journal.sqlite"
        if path.is_file():
            with sqlite3.connect("file:" + str(path) + "?mode=ro", uri=True) as db:
                if db.execute("SELECT 1 FROM calls WHERE id=? AND status='completed'", (call_id,)).fetchone():
                    return str(origin)
    return None


def bbox_changed(result):
    """An approved single-original recovery that added or moved a box (data.boxes_preserved: its values hold a
    sub-multiset of the original's value boxes, its thinks cite only original boxes)."""
    job = result["job"]
    sources = job.get("sources") or []
    if job.get("new") or len(sources) != 1 or job.get("operation") not in ("repair", "think"):
        return False
    original = (sources[0].get("row") or {}).get("conversations")
    return not boxes_preserved((result.get("row") or {}).get("conversations"), original)


def plan(work, include_uncertain=False, held_reasons=(), approved_bbox_changed=False, reaudit_held_reasons=(), local_codes=()):
    work = Path(work).resolve()
    inventory = sqlite3.connect("file:" + str(work / "inventory.sqlite") + "?mode=ro", uri=True)
    journal = sqlite3.connect("file:" + str(work / "journal.sqlite") + "?mode=ro", uri=True)
    try:
        ordinals = dict(inventory.execute("SELECT id,ordinal FROM corpus_rows"))
        queued = {o for (o,) in inventory.execute("SELECT ordinal FROM audit_queue")}
        pending = {o for (o,) in inventory.execute("SELECT ordinal FROM retry_queue WHERE batch IS NULL")} if inventory.execute(
            "SELECT 1 FROM sqlite_master WHERE name='retry_queue'").fetchone() else set()
        judgments = {i: json.loads(p) for i, p in inventory.execute("SELECT id,payload FROM judgments")}
        requests, skipped = {}, Counter()

        for row_id, judgment in judgments.items():
            if judgment.get("audit_completed") is not False:
                continue
            reason = classify(judgment.get("failure"), include_uncertain, local_codes)
            if reason:
                requests[row_id] = {"mode": "reaudit", "reason": reason, "assessment": None}
            else:
                skipped["unreviewed_" + str((judgment.get("failure") or {}).get("status"))] += 1

        for status, payload in inventory.execute("SELECT status,payload FROM results"):
            result = json.loads(payload)
            failure = result.get("failure")
            job = result["job"]
            sources = job.get("source_ids") or [s.get("row_id") for s in job.get("sources", [])]
            if status == "approved":
                if not (approved_bbox_changed and bbox_changed(result)):
                    continue
                reason = "approved:bbox_changed_in_repair"
            elif failure:
                reason = classify(failure, include_uncertain, local_codes)
                if not reason or job.get("new") or len(sources) != 1:
                    skipped["held_" + str(failure.get("role")) + "_" + str(failure.get("status"))] += 1
                    continue
            else:
                # A hold the user named (e.g. a harness check defect): the completed judgment is reused, only the
                # recovery (draft and independent review) runs again.
                hit = sorted(set(result.get("reasons", [])) & set(held_reasons))
                fresh = sorted(set(result.get("reasons", [])) & set(reaudit_held_reasons))
                if not hit and not fresh:
                    continue
                if job.get("new") or len(sources) != 1 or job.get("operation") not in ("repair", "think"):
                    skipped["held_reason_not_a_single_original_recovery"] += 1
                    continue
                if fresh:
                    # The judgment itself led to the hold (e.g. its feedback asks to fix boxes that must stay):
                    # the user asked for a fresh judgment instead of reusing it. A fresh judgment wins over any
                    # repair request for the same row, whichever result is read first.
                    requests[sources[0]] = {"mode": "reaudit", "reason": "held:" + fresh[0], "assessment": None}
                    continue
                reason = "held:" + hit[0]
            row_id = sources[0]
            if row_id in requests:
                continue
            judgment = judgments.get(row_id)
            if not judgment or judgment.get("audit_completed") is False or judgment.get("approval_reuse"):
                skipped["repair_without_reusable_judgment"] += 1
                continue
            # `work` is the run directory that holds journal.sqlite, as in approvals.proof.
            origin = judgment.get("receipt_work")
            if origin and not (Path(origin) / "journal.sqlite").exists():
                origin = None  # the recorded run folder is gone; look the receipt up in this run's own ledgers
            origin = origin or receipt_work(journal, work, judgment.get("call_id"))
            if origin is None:
                # A completed judgment is never judged again; without a provable receipt the row stays held.
                skipped["repair_audit_receipt_unproven"] += 1
                continue
            requests[row_id] = {"mode": "repair", "reason": reason, "assessment": {**judgment, "receipt_work": origin}}

        selected = {}
        for row_id, request in requests.items():
            ordinal = ordinals.get(row_id)
            if ordinal is None or ordinal not in queued:
                skipped["not_a_queued_representative"] += 1
            elif ordinal in pending:
                skipped["already_requeued"] += 1
            else:
                selected[ordinal] = {**request, "row_id": row_id}
        return {"work": str(work), "include_uncertain": include_uncertain, "held_reasons": sorted(held_reasons),
                "local_failure_codes": sorted(local_codes),
                "approved_bbox_changed": approved_bbox_changed, "reaudit_held_reasons": sorted(reaudit_held_reasons),
                "requests": selected,
                "counts": dict(Counter(r["mode"] + ":" + r["reason"] for r in selected.values()).most_common()),
                "skipped": dict(skipped)}
    finally:
        inventory.close()
        journal.close()


def apply(work, include_uncertain=False, held_reasons=(), approved_bbox_changed=False, reaudit_held_reasons=(), local_codes=()):
    work = Path(work).resolve()
    lock = (work / "run.lock").open("a")
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("run_already_active: stop the run before requeueing")
        value = plan(work, include_uncertain, held_reasons, approved_bbox_changed, reaudit_held_reasons, local_codes)
        requested = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(work / "inventory.sqlite") as db:
            db.execute("""CREATE TABLE IF NOT EXISTS retry_queue(ordinal INTEGER PRIMARY KEY, mode TEXT NOT NULL,
                reason TEXT NOT NULL, assessment TEXT, requested TEXT NOT NULL, batch TEXT)""")
            # A row requeued again after an earlier retry batch gets a fresh request.
            db.executemany("INSERT OR REPLACE INTO retry_queue VALUES(?,?,?,?,?,NULL)", (
                (ordinal, r["mode"], r["reason"], encode(r["assessment"]) if r["assessment"] else None, requested)
                for ordinal, r in value["requests"].items()))
        record = {**{k: v for k, v in value.items() if k != "requests"}, "requested_at": requested,
                  "requeued_rows": len(value["requests"]), "model_calls": 0,
                  "row_ids": sorted(r["row_id"] for r in value["requests"].values())}
        save(work / ("requeue-" + requested.replace(":", "").replace("+", "Z")[:17] + ".json"), record)
        return {k: v for k, v in record.items() if k != "row_ids"}
    finally:
        lock.close()
