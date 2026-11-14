"""Operating memory kept by the batch retrospective.

The retrospective keeps short notes for the writer (draft), the original auditor (audit), the independent reviewer
(review) and the judgment roles (diagnose, prepare, quantity, interpret), and leaves notes for the next retrospective.
Notes and retrospective records live in one shared SQLite file next to the approval registry, per run kind (audit or
synthesis), so a later run of the same kind starts from them and the next retrospective sees what earlier ones decided.

- A batch reads one snapshot of the active notes when it starts (kept in its journal), so a resumed batch sends the same
  requests and every call records the notes it carried.
- The supervisor never sees the notes: its sample stays an independent check of what the notes changed.
- Each retrospective applies its updates once (keyed by run and batch); a note that does not fit the limits is refused
  and recorded with the reason.
- Guard: in each run, a writer, auditor or reviewer note keeps the supervisor results
  of the batches that carried it (the writer's and reviewer's only for rows a draft changed) and a baseline: the run's
  recent results before it first carried the note. Once the note has enough results and a one-sided binomial test says
  its reject rate rose above the baseline, the host turns it off (`guard_retired`: unlike a note retired as ineffective
  by a retrospective, it may be added again).
"""
from __future__ import annotations

from contextlib import closing
import json
import math
import re
import sqlite3
import time
import uuid
from pathlib import Path

# Memory groups and the call roles that receive their notes.
GROUPS = {"draft": ("draft",), "audit": ("audit",), "review": ("review",),
          "judgment": ("diagnose", "prepare", "quantity", "interpret")}
GROUP_OF = {role: group for group, roles in GROUPS.items() for role in roles}
# The groups each kind of run calls: a synthesis run never audits originals.
KINDS = {"audit": ("draft", "audit", "review", "judgment"), "synthesis": ("draft", "review", "judgment")}
# Groups whose notes act on rows the supervisor samples, so its reject rate can retire them.
GUARDED = ("draft", "audit", "review")
MAX_ACTIVE = 5  # active notes per group and kind
MAX_CHARS = 300
HISTORY = 6  # earlier retrospectives handed to the next one
RULE = ("이전 배치의 회고가 관측 통계로 남긴 운영 메모다. 과제 지시와 검수 기준을 바꾸거나 낮추지 않으며, 둘이 어긋나면 지시와 기준을 "
        "따른다.")


def normalized(text):
    """Text compared for duplicates: case, spacing and punctuation do not make a note new."""
    return re.sub(r"[\W_]+", "", str(text).lower())


def inject(data, role, snapshot):
    """`data` with the notes of the role's group (unchanged when there are none)."""
    group = GROUP_OF.get(role)
    notes = [entry["text"] for entry in (snapshot or {}).get(group, [])] if group else []
    if not notes or not isinstance(data, dict):
        return data
    return {**data, "operating_memory": {"notes": notes, "rule": RULE}}


class MemoryStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Several runs may open a new store at once; switching it to WAL does not wait for the busy timeout.
        for attempt in range(20):
            try:
                self.create()
                return
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc) or attempt == 19:
                    raise
                time.sleep(0.25 * (attempt + 1))

    @staticmethod
    def note_runs_table():
        return """CREATE TABLE IF NOT EXISTS note_runs(note TEXT NOT NULL, run TEXT NOT NULL, baseline_samples INTEGER NOT NULL,
                    baseline_rejects INTEGER NOT NULL, approve INTEGER NOT NULL DEFAULT 0, reject INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY(note, run));"""

    def create(self):
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS notes(id TEXT PRIMARY KEY, kind TEXT NOT NULL, grp TEXT NOT NULL, text TEXT NOT NULL,
                    reason TEXT NOT NULL, status TEXT NOT NULL, created_at REAL NOT NULL, created_run TEXT NOT NULL,
                    created_batch TEXT NOT NULL, replaces TEXT, ended_at REAL, ended_run TEXT, ended_batch TEXT, end_reason TEXT);
                CREATE TABLE IF NOT EXISTS retrospectives(run TEXT NOT NULL, batch TEXT NOT NULL, kind TEXT NOT NULL,
                    at REAL NOT NULL, record TEXT NOT NULL, PRIMARY KEY(run, batch));
                CREATE TABLE IF NOT EXISTS guarded_batches(run TEXT NOT NULL, batch TEXT NOT NULL, at REAL NOT NULL,
                    result TEXT NOT NULL, PRIMARY KEY(run, batch));
            """ + self.note_runs_table())

    def connect(self):
        return sqlite3.connect(self.path, timeout=60)

    def read(self, query, parameters=()):
        with closing(self.connect()) as db:
            return db.execute(query, parameters).fetchall()

    def snapshot(self, kind):
        """Active notes by group, oldest first: {group: [{id, text, reason, created_run, created_batch}]}."""
        value = {}
        for ident, group, text, reason, run, batch in self.read(
                "SELECT id,grp,text,reason,created_run,created_batch FROM notes WHERE kind=? AND status='active' "
                "ORDER BY created_at, id", (kind,)):
            supervision = [{"run": r, "before": {"samples": bn, "rejects": br}, "since": {"approve": a, "reject": j}}
                           for r, bn, br, a, j in self.read("SELECT run,baseline_samples,baseline_rejects,approve,reject "
                                                            "FROM note_runs WHERE note=? ORDER BY rowid", (ident,))]
            value.setdefault(group, []).append({"id": ident, "text": text, "reason": reason, "created_run": run,
                                                "created_batch": batch, "supervision": supervision})
        return value

    def history(self, kind, limit=HISTORY):
        """The latest retrospectives of this kind (any run), oldest first, and the notes ended since the oldest of them."""
        rows = self.read("SELECT run,batch,at,record FROM retrospectives WHERE kind=? ORDER BY at DESC LIMIT ?",
                         (kind, limit))[::-1]
        since = rows[0][2] if rows else 0.0
        ended = [{"id": i, "group": g, "text": t, "end_reason": r, "ended_run": er, "ended_batch": eb}
                 for i, g, t, r, er, eb in self.read(
                     "SELECT id,grp,text,end_reason,ended_run,ended_batch FROM notes WHERE kind=? AND status!='active' "
                     "AND ended_at>=? ORDER BY ended_at", (kind, since))]
        return {"retrospectives": [{"run": run, "batch": batch, **json.loads(record)} for run, batch, _, record in rows],
                "ended_notes": ended}

    def applied(self, run, batch):
        rows = self.read("SELECT record FROM retrospectives WHERE run=? AND batch=?", (str(run), batch))
        return json.loads(rows[0][0]) if rows else None

    def apply(self, kind, run, batch, updates, record):
        """Apply one retrospective's note updates and keep its record, once per (run, batch); returns the stored record
        with `memory: {applied, refused}`."""
        if kind not in KINDS:
            raise ValueError("memory_kind_unknown:" + str(kind))
        run = str(run)
        with closing(self.connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT record FROM retrospectives WHERE run=? AND batch=?", (run, batch)).fetchone()
            if row:
                db.rollback()
                return json.loads(row[0])
            now = time.time()
            applied, refused = [], []
            for item in updates:
                item = dict(item)
                group, action = item.get("role"), item.get("action")
                text = str(item.get("text") or "").strip()
                reason = str(item.get("reason") or "").strip()
                target = str(item.get("entry_id") or "").strip()
                problem = None
                if group not in GROUPS:
                    problem = "unknown_role"
                elif group not in KINDS[kind]:
                    problem = "role_not_called_in_this_kind"
                elif not reason:
                    problem = "reason_required"
                elif action in ("revise", "retire"):
                    found = db.execute("SELECT grp FROM notes WHERE id=? AND kind=? AND status='active'", (target, kind)).fetchone()
                    if not found:
                        problem = "entry_not_active"
                    elif found[0] != group:
                        problem = "entry_of_another_role"
                if problem is None and action in ("add", "revise"):
                    if not text:
                        problem = "text_required"
                    elif len(text) > MAX_CHARS:
                        problem = "text_too_long"
                    elif action == "add" and db.execute("SELECT COUNT(*) FROM notes WHERE kind=? AND grp=? AND status='active'",
                                                        (kind, group)).fetchone()[0] >= MAX_ACTIVE:
                        problem = "too_many_active_notes"
                    else:
                        same = [status for status, other in db.execute("SELECT status,text FROM notes WHERE kind=? AND grp=?",
                                                                       (kind, group)) if normalized(other) == normalized(text)]
                        if "active" in same:
                            problem = "duplicate_of_active_note"
                        elif "retired" in same:
                            problem = "same_as_a_retired_note"  # it did not help before; another cause needs another note
                if problem is None and action not in ("add", "revise", "retire"):
                    problem = "unknown_action"
                if problem:
                    refused.append({**item, "refused": problem})
                    continue
                if action in ("revise", "retire"):
                    db.execute("UPDATE notes SET status=?,ended_at=?,ended_run=?,ended_batch=?,end_reason=? WHERE id=?",
                               ("revised" if action == "revise" else "retired", now, run, batch, reason, target))
                ident = None
                if action in ("add", "revise"):
                    ident = "m-" + uuid.uuid4().hex[:12]
                    db.execute("INSERT INTO notes(id,kind,grp,text,reason,status,created_at,created_run,created_batch,replaces) "
                               "VALUES(?,?,?,?,?,'active',?,?,?,?)",
                               (ident, kind, group, text, reason, now, run, batch, target if action == "revise" else None))
                applied.append({**item, "new_entry_id": ident})
            stored = {**record, "memory": {"applied": applied, "refused": refused}}
            db.execute("INSERT INTO retrospectives VALUES(?,?,?,?,?)", (run, batch, kind, now, json.dumps(stored, ensure_ascii=False)))
            db.commit()
        return stored

    def guard(self, kind, run, batch, note_ids, counts, baselines, min_samples, alpha, margin, fallback_rate):
        """Count one batch's supervisor results for the guarded notes it carried, once per (run, batch), and turn off each
        note whose reject rate in this run rose significantly above its baseline.

        counts: {group: (approve, reject)} of this batch; baselines: {group: (samples, rejects)} of the run's recent results
        before this batch, kept as a note's baseline the first time this run counts it. The baseline rate is smoothed
        ((rejects + 1) / (samples + 2)), replaced by `fallback_rate` below `min_samples`, and raised by `margin`; the note is
        turned off when it has `min_samples` results and P(X >= its rejects | its results, baseline) < alpha."""
        run = str(run)
        with closing(self.connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT result FROM guarded_batches WHERE run=? AND batch=?", (run, batch)).fetchone()
            if row:
                db.rollback()
                return json.loads(row[0])
            now, counted, retired = time.time(), [], []
            for ident in note_ids:
                found = db.execute("SELECT grp FROM notes WHERE id=? AND kind=? AND status='active'", (ident, kind)).fetchone()
                if not found or found[0] not in GUARDED:
                    continue
                group = found[0]
                approve, reject = counts.get(group, (0, 0))
                base_n, base_r = baselines.get(group, (0, 0))
                db.execute("INSERT OR IGNORE INTO note_runs(note,run,baseline_samples,baseline_rejects) VALUES(?,?,?,?)",
                           (ident, run, base_n, base_r))
                db.execute("UPDATE note_runs SET approve=approve+?,reject=reject+? WHERE note=? AND run=?", (approve, reject, ident, run))
                base_n, base_r, seen_a, seen_r = db.execute("SELECT baseline_samples,baseline_rejects,approve,reject FROM note_runs "
                                                            "WHERE note=? AND run=?", (ident, run)).fetchone()
                counted.append(ident)
                baseline = (base_r + 1) / (base_n + 2) if base_n >= min_samples else fallback_rate
                level = min(1.0, baseline + margin)
                n = seen_a + seen_r
                p_value = binomial_tail(seen_r, n, level) if n else 1.0
                if n >= min_samples and p_value < alpha:
                    reason = ("guard: %d of %d supervisor results rejected since the note took effect in this run; baseline %.3f "
                              "(+%.3f), one-sided binomial p=%.4f < %.2f" % (seen_r, n, baseline, margin, p_value, alpha))
                    db.execute("UPDATE notes SET status='guard_retired',ended_at=?,ended_run=?,ended_batch=?,end_reason=? WHERE id=?",
                               (now, run, batch, reason, ident))
                    retired.append({"id": ident, "group": group, "rejected": seen_r, "results": n, "baseline": round(baseline, 4),
                                    "p_value": round(p_value, 6)})
            result = {"counted": counted, "retired": retired, "counts": {g: list(c) for g, c in counts.items()}}
            db.execute("INSERT INTO guarded_batches VALUES(?,?,?,?)", (run, batch, now, json.dumps(result, ensure_ascii=False)))
            db.commit()
        return result


def binomial_tail(k, n, p):
    """P(X >= k) for X ~ Binomial(n, p), summed in log space (n may run into the thousands)."""
    if k <= 0:
        return 1.0
    if p <= 0:
        return 0.0
    if p >= 1:
        return 1.0
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p) + (n - i) * math.log1p(-p)
            for i in range(k, n + 1)]
    top = max(logs)
    return min(1.0, math.exp(top) * sum(math.exp(v - top) for v in logs))
