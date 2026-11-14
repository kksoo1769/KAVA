"""Durable effect intents. Graph checkpoints alone cannot make calls exactly once."""
from __future__ import annotations

import fcntl
import json
from pathlib import Path
import sqlite3
import threading
import time
from collections import Counter
from contextlib import closing
from pydantic import ValidationError

from . import model_registry
from .contracts import CRITERIA_VERSION

# A failed call of these roles holds one row (or skips one advisory step) instead of stopping the run.
ITEM_ROLES = ("audit", "draft", "review", "supervise", "retrospect")
from .data import encode, object_hash
from .efficiency import request_model
from .failures import ItemCallFailure, ModelTurnFailure, NotDispatched, model_schema


class Paused(RuntimeError):
    def __init__(self, status, reason):
        super().__init__(reason)
        self.status = status


class Journal:
    def __init__(self, work, binding, config):
        self.work = Path(work)
        self.work.mkdir(parents=True, exist_ok=True)
        self.file_lock = (self.work / "run.lock").open("a")
        try:
            fcntl.flock(self.file_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.file_lock.close()
            raise Paused("runtime_error", "run_already_active")
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.work / "journal.sqlite", check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS calls(id TEXT PRIMARY KEY, node TEXT NOT NULL, request TEXT NOT NULL,
                status TEXT NOT NULL, started REAL NOT NULL, elapsed REAL, response TEXT, error TEXT);
            CREATE INDEX IF NOT EXISTS calls_started ON calls(started);
            CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, node TEXT, kind TEXT, payload TEXT);
            CREATE TABLE IF NOT EXISTS artifacts(id TEXT PRIMARY KEY, kind TEXT, payload TEXT);
            CREATE TABLE IF NOT EXISTS prior_calls(origin TEXT,id TEXT,node TEXT,request TEXT,status TEXT,started REAL,
                elapsed REAL,response TEXT,error TEXT,PRIMARY KEY(origin,id));
            CREATE TABLE IF NOT EXISTS migrated_effects(key TEXT PRIMARY KEY, id TEXT NOT NULL,
                request TEXT NOT NULL, status TEXT NOT NULL, response TEXT, receipt_work TEXT NOT NULL);
        """)
        saved = self.db.execute("SELECT value FROM meta WHERE key='binding'").fetchone()
        if saved and saved[0] != encode(binding):
            self.close()
            raise Paused("runtime_error", "config_or_implementation_changed_new_run_required")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO meta VALUES('binding',?)", (encode(binding),))
            # After the binding check, so a refused open leaves another run's journal untouched. They keep the
            # lookups that run under the lock on every call (pending intents, historical effects by id) off full scans.
            self.db.execute("CREATE INDEX IF NOT EXISTS calls_status ON calls(status)")
            self.db.execute("CREATE INDEX IF NOT EXISTS prior_calls_id ON prior_calls(id)")
        self.config = config

    def event(self, node, kind, value):
        with self.lock, self.db:
            self.db.execute("INSERT INTO events(node,kind,payload) VALUES(?,?,?)", (node, kind, encode(value)))

    def artifact(self, identity, kind, value):
        with self.lock, self.db:
            existing = self.db.execute("SELECT payload FROM artifacts WHERE id=?", (identity,)).fetchone()
            if existing and existing[0] != encode(value):
                raise Paused("runtime_error", "immutable_artifact_changed:" + identity)
            self.db.execute("INSERT OR IGNORE INTO artifacts VALUES(?,?,?)", (identity, kind, encode(value)))

    def local_route(self, request):
        """A request answered by a local model server (registry kind openai_compatible): it bills nothing and nothing is
        committed without its completed receipt, so an intent or uncertain record of it is sent again, not reconciled."""
        model = (json.loads(request) if isinstance(request, str) else request).get("model") or [None]
        entry = model_registry.of(self.config).models.get(model[0])
        return entry is not None and entry.kind == "openai_compatible"

    def pending(self):
        """Calls whose outcome is unknown: intents and uncertain records, except local calls (sent again on resume)."""
        with self.lock:
            rows = self.db.execute("SELECT id,request FROM calls WHERE status IN ('intent','uncertain')").fetchall()
        return [(ident,) for ident, request in rows if not self.local_route(request)]

    def get_artifact(self, identity, kind):
        with self.lock:
            row = self.db.execute("SELECT payload FROM artifacts WHERE id=? AND kind=?", (identity, kind)).fetchone()
        return json.loads(row[0]) if row else None

    def read_rows(self, query, parameters=()):
        # Keep streaming report cursors off the connection used by concurrent
        # effect writers. The cursor and its read transaction belong to this caller.
        with closing(sqlite3.connect((self.work / "journal.sqlite").as_uri() + "?mode=ro", uri=True)) as reader:
            yield from reader.execute(query, parameters)

    def invoke(self, backend, config, role, key, payload, schema, korean_style=False, effort_policy=None, migration_key=None):
        # LangGraph runtime metadata is required even for retries.
        node = config.get("metadata", {}).get("langgraph_node")
        task_id = config.get("configurable", {}).get("__pregel_task_id")
        if not node or not task_id:
            raise Paused("runtime_error", "model_call_outside_graph")
        spec = request_model(role, self.config, (effort_policy or {}).get("effort"))
        request = {"role": role, "model": spec, "payload": payload,
                   "schema": model_schema(schema), "korean_style": korean_style,
                   "criteria": CRITERIA_VERSION}
        if effort_policy:
            request["effort_policy"] = effort_policy
        ident = object_hash([role, key])[:32]
        admit = getattr(backend, "before_intent", None)
        if admit is not None:
            with self.lock:
                final = self.retry_chain(ident)
                done = self.db.execute("SELECT status FROM calls WHERE id=?", (final,)).fetchone()
                migrated = migration_key is not None and self.db.execute(
                    "SELECT 1 FROM migrated_effects WHERE key=? AND status='completed'", (object_hash([role, migration_key]),)).fetchone()
            if not (done and done[0] == "completed") and not migrated:
                # Waiting for a model slot, or pausing, must happen before an intent exists, so stopping the process
                # during a wait never leaves an ambiguous effect behind.
                try:
                    admit(role)
                except NotDispatched as exc:
                    raise Paused(*exc.pause()) from exc
                release = getattr(backend, "release_admission", None)
                if release is not None:
                    try:
                        return self.dispatch(backend, config, role, payload, schema, korean_style, migration_key, node,
                                             task_id, spec, request, ident)
                    finally:
                        release(role)
        return self.dispatch(backend, config, role, payload, schema, korean_style, migration_key, node, task_id, spec,
                             request, ident)

    def dispatch(self, backend, config, role, payload, schema, korean_style, migration_key, node, task_id, spec,
                 request, ident):
        with self.lock, self.db:
            ident = self.retry_chain(ident)
            prior = self.db.execute("SELECT request,status,response,error FROM calls WHERE id=?", (ident,)).fetchone()
            if prior:
                if prior[0] != encode(request):
                    raise Paused("runtime_error", "stable_call_request_changed")
                if prior[1] == "completed":
                    response = json.loads(prior[2])
                    return self.parse_output(schema, response, role, ident), response
                if prior[1] in ("intent", "uncertain") and self.local_route(request):
                    # A local call cut off (process stopped, interrupted) before its receipt: sent again.
                    self.db.execute("INSERT INTO events(node,kind,payload) VALUES(?,?,?)", (node,
                        "local_effect_resent", encode({"call_id": ident, "previous_status": prior[1]})))
                elif prior[1] != "not_dispatched":
                    if role in ITEM_ROLES and self.config.failure_policy == "continue":
                        # The stored receipt keeps the failure code (requeue-failed --local-failure selects by it), and
                        # previous_error what the recorded call failed with, for callers that classify it.
                        failure = ItemCallFailure(ident, role, prior[1], "previous_effect_requires_reconciliation",
                                                  json.loads(prior[2]) if prior[2] else None)
                        failure.previous_error = prior[3]
                        raise failure
                    raise Paused("runtime_error", "ambiguous_external_call_requires_reconciliation:" + ident)
            if migration_key is not None:
                logical = object_hash([role, migration_key])
                migrated = self.db.execute("SELECT id,request,status,response,receipt_work FROM migrated_effects WHERE key=?", (logical,)).fetchone()
                if (migrated and migrated[2] != 'not_dispatched'
                        and not (migrated[2] in ('intent', 'uncertain') and self.local_route(migrated[1]))):
                    old_id, old_request, status, old_response, receipt_work = migrated
                    if status != 'completed':
                        if self.config.failure_policy == 'continue':
                            raise ItemCallFailure(old_id, role, status, 'migrated_effect_quarantined_no_automatic_retry',
                                                  json.loads(old_response) if old_response else None)
                        raise Paused('runtime_error', 'migrated_effect_requires_reconciliation:' + old_id)
                    if old_request != encode(request):
                        raise Paused('runtime_error', 'migrated_completed_request_changed:' + old_id)
                    response = json.loads(old_response)
                    self.event(node, 'migration_effect_reused', {'call_id': old_id, 'key': logical, 'receipt_work': receipt_work})
                    return self.parse_output(schema, response, role, old_id), response
            historical = next((h[:2] for h in self.db.execute(
                "SELECT status,response,request FROM prior_calls WHERE id=? AND status IN ('intent','uncertain','failed')", (ident,))
                if not (h[0] in ('intent', 'uncertain') and self.local_route(h[2]))), None)
            if historical:
                if role in ITEM_ROLES and self.config.failure_policy == "continue":
                    raise ItemCallFailure(ident, role, historical[0], "historical_effect_quarantined_no_automatic_retry",
                                          json.loads(historical[1]) if historical[1] else None)
                raise Paused("runtime_error", "historical_effect_requires_reconciliation:" + ident)
            # Everything below runs under the journal lock for every call, so it stays index lookups.
            if self.config.failure_policy == "stop":
                # Concurrent active calls are tracked in memory. Any other intent
                # came from an interrupted process and must never be replayed.
                unknown = {r[0] for r in self.pending()} - getattr(self, "active", set())
                if unknown:
                    raise Paused("runtime_error", "ambiguous_external_call_requires_reconciliation")
            count = used = 0
            if self.config.max_calls is not None or self.config.model_seconds is not None:
                # Only a configured total cap needs the totals (two full-table scans).
                count, used = self.db.execute("SELECT COUNT(*),COALESCE(SUM(elapsed),0) FROM calls WHERE status!='not_dispatched'").fetchone()
                prior_count, prior_used = self.db.execute("SELECT COUNT(*),COALESCE(SUM(elapsed),0) FROM prior_calls WHERE status!='not_dispatched'").fetchone()
                count, used = count + prior_count, used + prior_used
            reserved = len(getattr(self, "active", set()))
            if self.config.max_calls is not None and count >= self.config.max_calls:
                raise Paused("usage_limit", "model_call_budget_exhausted")
            # The registry sets each model's time limit: run-level judgment at maximum effort can take many minutes.
            role_timeout = model_registry.of(self.config).timeout(role)
            if role == "audit":
                # An audit call judges up to image_audit_batch_size rows of one image: at least 1800 s whatever the model.
                role_timeout = max(role_timeout, 1800.0)
            timeout = role_timeout
            if self.config.model_seconds is not None:
                # Reserve actor time only for an explicitly configured total cap.
                remaining = self.config.model_seconds - used - sum(getattr(self, "reservations", {}).values())
                if remaining < 1:
                    raise Paused("usage_limit", "model_time_budget_exhausted")
                timeout = min(role_timeout, remaining / max(1, self.config.concurrency - reserved))
            self.active = getattr(self, "active", set())
            self.reservations = getattr(self, "reservations", {})
            self.active.add(ident)
            self.reservations[ident] = timeout
            self.db.execute("INSERT OR REPLACE INTO calls VALUES(?,?,?,'intent',?,NULL,NULL,NULL)",
                            (ident, node, encode(request), time.time()))
            self.db.execute("INSERT INTO events(node,kind,payload) VALUES(?, 'call_intent',?)",
                            (node, encode({"id": ident, "graph_task_id": task_id, "checkpoint_ns": config.get("configurable", {}).get("checkpoint_ns")})))
        start = time.monotonic()
        try:
            response = backend.call(role, payload, request["schema"], ident, timeout, korean_style, effort=spec[1],
                                    progress=lambda kind, value: self.event(node, kind, {"call_id": ident, **value}))
        except BaseException as exc:
            status = "not_dispatched" if isinstance(exc, NotDispatched) else "failed" if isinstance(exc, ModelTurnFailure) else "uncertain"
            receipt = exc.receipt if isinstance(exc, ModelTurnFailure) else None
            if receipt is not None and "failure" not in receipt:
                receipt = {**receipt, "failure": exc.terminal}  # the failure code stays with the held item
            if isinstance(exc, NotDispatched):
                paused_status, paused_reason = exc.pause()
                receipt = {'call_id': ident, 'role': role, 'status': 'not_dispatched',
                    'admission': exc.evidence, 'pause_status': paused_status, 'pause_reason': paused_reason,
                    'model_turn_dispatched': False, 'token_usage': None}
            with self.lock, self.db:
                self.db.execute("UPDATE calls SET status=?,elapsed=?,error=?,response=? WHERE id=?",
                    (status, time.monotonic() - start, paused_reason if isinstance(exc, NotDispatched) else str(exc), encode(receipt) if receipt else None, ident))
            if isinstance(exc, NotDispatched):
                # The pause leaves the call not_dispatched: resume sends it again, because nothing reached a model.
                self.event(node, 'admission_denied', receipt)
                # Immutable artifacts: a resumed call may be denied again later.
                self.artifact('admission:' + ident + ':' + str(time.time_ns()), 'admission', receipt)
                raise Paused(paused_status, paused_reason) from exc
            row_local = isinstance(exc, (ModelTurnFailure, TimeoutError, ConnectionError))
            if row_local and role in ITEM_ROLES and self.config.failure_policy == "continue":
                raise ItemCallFailure(ident, role, status, str(exc), receipt) from exc
            raise
        else:
            with self.lock, self.db:
                self.db.execute("UPDATE calls SET status='completed',elapsed=?,response=? WHERE id=?",
                                (time.monotonic() - start, encode(response), ident))
            # Invalid JSON is a completed effect, never an implicit retry.
            return self.parse_output(schema, response, role, ident), response
        finally:
            with self.lock:
                self.active.discard(ident)
                self.reservations.pop(ident, None)

    def retry_chain(self, ident):
        """Follow user-authorized retries: each abandoned call with an authorization continues under a new id."""
        while True:
            base = self.db.execute("SELECT status FROM calls WHERE id=?", (ident,)).fetchone()
            if not (base and base[0] == "abandoned_unknown"):
                return ident
            authorization = self.db.execute("SELECT payload FROM artifacts WHERE id=? AND kind='explicit_retry_authorization'",
                                            ("retry:" + ident,)).fetchone()
            if not authorization:
                raise Paused("runtime_error", "retry_authorization_missing")
            ident = object_hash([ident, "one_explicit_retry"])[:32]

    def parse_output(self, schema, response, role, ident):
        """The validated output of a completed receipt."""
        try:
            return schema.model_validate_json(response["output"]).model_dump()
        except ValidationError as exc:
            if role == "audit" and self.config.failure_policy == "continue":
                raise ItemCallFailure(ident, role, "completed", "invalid_audit_output", response) from exc
            raise

    def receipt_work(self, ident):
        with self.lock:
            # A previously undispatched effect can complete locally under the
            # same ID. Its archive must never shadow the authoritative row.
            if self.db.execute('SELECT 1 FROM calls WHERE id=?', (ident,)).fetchone():
                return str(self.work)
            rows = self.db.execute("SELECT receipt_work FROM migrated_effects WHERE id=? AND status='completed' AND response IS NOT NULL", (ident,)).fetchall()
        paths = {row[0] for row in rows}
        if len(paths) > 1:
            raise Paused('runtime_error', 'migrated_completed_receipt_origin_ambiguous:' + str(ident))
        return next(iter(paths), None)

    def usage(self, include_calls=True):
        calls = []
        models = {}
        total_calls = 0
        seconds = 0.0
        unknown = 0
        rows = self.read_rows("""SELECT id,node,request,status,elapsed,response,error FROM (
            SELECT id,node,request,status,elapsed,response,error,started FROM calls UNION ALL
            SELECT id,node,request,status,elapsed,response,error,started FROM prior_calls) ORDER BY started""")
        for ident, node, req, status, elapsed, resp, error in rows:
            req = json.loads(req)
            response = json.loads(resp) if resp else {}
            call = {"id": ident, "node": node, "role": req["role"],
                    "model": req["model"][0], "effort": req["model"][1], "status": status, "elapsed_seconds": elapsed,
                    "token_usage": response.get("token_usage"), "error": error,
                    "thread_id": response.get("thread_id")}
            call["effort_policy"] = req.get("effort_policy")
            if include_calls:
                calls.append(call)
            total_calls += 1
            seconds += elapsed or 0
            unknown += status in ("uncertain", "abandoned_unknown", "intent")
            model = models.setdefault(call["model"], {"calls": 0, "elapsed_seconds": 0.0, "known_tokens": {}, "missing_usage_calls": 0})
            model["calls"] += 1
            model["elapsed_seconds"] += elapsed or 0
            usage = call["token_usage"]
            if not usage:
                model["missing_usage_calls"] += 1
            else:
                for k, v in usage.items():
                    if isinstance(v, (int, float)):
                        model["known_tokens"][k] = model["known_tokens"].get(k, 0) + v
        return {"calls": calls if include_calls else None, "models": models, "total_calls": total_calls,
                "model_seconds": seconds,
                "remote_duration_unknown_calls": unknown,
                "external_exactly_once": "not claimed; ambiguous effects are quarantined, never automatically replayed",
                "historical_calls": next(self.read_rows("SELECT COUNT(*) FROM prior_calls"))[0]}

    def failure_summary(self):
        path = self.work / "failed-items.jsonl"
        temporary = path.with_suffix(".jsonl.tmp")
        roles, statuses, count = Counter(), Counter(), 0
        with temporary.open("w") as stream:
            for identity, payload in self.read_rows("SELECT id,payload FROM artifacts WHERE kind='item_failure' ORDER BY id"):
                value = json.loads(payload)
                failure = value.get("failure", value)
                roles[failure.get("role", "unknown")] += 1
                statuses[failure.get("status", "unknown")] += 1
                stream.write(encode({"artifact_id": identity, **value}) + "\n")
                count += 1
        temporary.replace(path)
        return {"records": count, "roles": dict(roles), "statuses": dict(statuses),
                "items": str(path), "automatic_retry_of_unresolved_effects": False}

    def close(self):
        with self.lock:
            self.db.close()
            self.file_lock.close()
