"""Shared record of whole-corpus audit runs: no two active audit runs share a training manifest.

A run made by `migrate` inherits every committed judgment of its source, so the active run holds the whole audit
history of its rows. A second line beside it (a fresh run, a migration from an older run, an older run resumed after
the hand-over, or a run over a changed corpus that still contains those manifests) would judge committed rows again;
this record refuses each of those. It lives next to the shared approval registry, like the synthesis claim ledger.
Synthesis-only runs read a copy and are not recorded.
"""
import json
from pathlib import Path
import sqlite3
import time

from .data import object_hash
from .journal import Paused


def scope(values):
    """Corpus identity from config values (a Config dump or a run's bound config)."""
    manifests = sorted([str(m["path"]), m.get("stage"), m.get("split")] for m in values.get("manifests") or [])
    return object_hash({"manifests": manifests, "data_root": str(values.get("data_root")),
                        "image_families": values.get("image_families") or {}})[:24]


def training(values):
    """Training manifests (resolved paths): two runs that share one would judge the same rows."""
    paths = [m["path"] for m in values.get("manifests") or [] if m.get("split", "train") == "train"]
    if any(not Path(p).is_absolute() for p in paths):
        raise ValueError("audit_lineage_requires_absolute_manifest_paths")
    return sorted({str(Path(p).resolve()) for p in paths})


def ledger_path(registry_path):
    return Path(registry_path).parent / "audit-runs.sqlite"


def connect(registry_path):
    ledger_path(registry_path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(ledger_path(registry_path), timeout=60, isolation_level=None)
    db.execute("""CREATE TABLE IF NOT EXISTS audit_runs(work TEXT PRIMARY KEY, scope TEXT NOT NULL, state TEXT NOT NULL,
        source TEXT, successor TEXT, updated REAL NOT NULL, note TEXT, manifests TEXT NOT NULL)""")
    return db


def active_other(db, values, work):
    """Another active run that shares a training manifest with these config values."""
    mine = set(training(values))
    for other, manifests in db.execute("SELECT work,manifests FROM audit_runs WHERE state='active' AND work!=?", (work,)):
        if mine & set(json.loads(manifests)):
            return other
    return None


def claim(registry_path, values, work):
    """Before an audit run touches its queue: it must be the scope's active run (a fresh run becomes it)."""
    work, key = str(Path(work).resolve()), scope(values)
    db = connect(registry_path)
    try:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT state,successor,scope FROM audit_runs WHERE work=?", (work,)).fetchone()
        if row and row[2] != key:
            raise Paused("runtime_error", "audit_run_scope_changed")
        if row and row[0] != "active":
            raise Paused("runtime_error", "audit_run_%s:%s" % (row[0], row[1] or ""))
        if not row and (Path(work) / "migration.json").exists():
            # Made by migrate before this record existed (migrate records its runs): a person decides with
            # register-audit-run whether it is the line to continue.
            raise Paused("runtime_error", "audit_run_unrecorded_requires_register")
        if not row:
            other = active_other(db, values, work)
            if other:
                # Its committed judgments would be judged again here; continue from it with migrate instead.
                raise Paused("runtime_error", "audit_scope_has_active_run:" + other)
            db.execute("INSERT INTO audit_runs VALUES(?,?,'active',NULL,NULL,?,'fresh',?)",
                       (work, key, time.time(), json.dumps(training(values))))
        db.execute("COMMIT")
    except BaseException:
        if db.in_transaction:
            db.execute("ROLLBACK")
        raise
    finally:
        db.close()


def check_source(registry_path, values, source):
    """A migration source must be the scope's active run, or no run of the scope may be active."""
    source, key = str(Path(source).resolve()), scope(values)
    if not ledger_path(registry_path).exists():
        return  # nothing recorded yet (the hand-over creates the record)
    db = connect(registry_path)
    try:
        row = db.execute("SELECT state,scope FROM audit_runs WHERE work=?", (source,)).fetchone()
        if row and row[1] != key:
            raise ValueError("migration_source_scope_differs")
        other = active_other(db, values, source)
        if other:
            raise ValueError("migration_source_is_not_the_active_audit_run:" + other)
    finally:
        db.close()


def hand_over(registry_path, values, source, work):
    """After a successful migration: the source stops for good and the new run becomes the active one."""
    source, work, key = str(Path(source).resolve()), str(Path(work).resolve()), scope(values)
    db = connect(registry_path)
    try:
        db.execute("BEGIN IMMEDIATE")
        other = active_other(db, values, source)
        if other:
            raise ValueError("migration_source_is_not_the_active_audit_run:" + other)
        now, manifests = time.time(), json.dumps(training(values))
        db.execute("""INSERT INTO audit_runs VALUES(?,?,'superseded',NULL,?,?,'migrated',?)
            ON CONFLICT(work) DO UPDATE SET state='superseded',successor=excluded.successor,updated=excluded.updated""",
                   (source, key, work, now, manifests))
        db.execute("INSERT INTO audit_runs VALUES(?,?,'active',?,NULL,?,'migrated',?)", (work, key, source, now, manifests))
        db.execute("COMMIT")
    except BaseException:
        if db.in_transaction:
            db.execute("ROLLBACK")
        raise
    finally:
        db.close()


def register(registry_path, values, work, note):
    """Record an existing audit run made before this ledger (e.g. a legacy run) as the scope's active run."""
    work, key = str(Path(work).resolve()), scope(values)
    db = connect(registry_path)
    try:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT state FROM audit_runs WHERE work=?", (work,)).fetchone()
        if row:
            raise ValueError("audit_run_already_recorded:" + row[0])
        other = active_other(db, values, work)
        if other:
            raise ValueError("audit_scope_has_active_run:" + other)
        db.execute("INSERT INTO audit_runs VALUES(?,?,'active',NULL,NULL,?,?,?)",
                   (work, key, time.time(), note, json.dumps(training(values))))
        db.execute("COMMIT")
    except BaseException:
        if db.in_transaction:
            db.execute("ROLLBACK")
        raise
    finally:
        db.close()


def retire(registry_path, work, reason):
    """User decision: this active run will not continue; a new line may start (its rows can be judged again)."""
    work = str(Path(work).resolve())
    db = connect(registry_path)
    try:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT state FROM audit_runs WHERE work=?", (work,)).fetchone()
        if not row or row[0] != "active":
            raise ValueError("only_an_active_audit_run_can_be_retired:" + (row[0] if row else "unrecorded"))
        db.execute("UPDATE audit_runs SET state='retired',updated=?,note=? WHERE work=?",
                   (time.time(), json.dumps({"reason": reason}, ensure_ascii=False), work))
        db.execute("COMMIT")
    except BaseException:
        if db.in_transaction:
            db.execute("ROLLBACK")
        raise
    finally:
        db.close()


def runs(registry_path):
    if not ledger_path(registry_path).exists():
        return []
    db = sqlite3.connect("file:" + str(ledger_path(registry_path)) + "?mode=ro", uri=True, timeout=30)
    try:
        return [dict(zip(("work", "scope", "state", "source", "successor", "updated", "note", "manifests"), r))
                for r in db.execute("SELECT work,scope,state,source,successor,updated,note,manifests FROM audit_runs ORDER BY updated")]
    finally:
        db.close()
