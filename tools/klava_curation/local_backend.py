"""Open-weight models on the user's own GPUs through an OpenAI-compatible chat-completions server (vLLM).

The registry entry (model_registry.py, kind openai_compatible) names the endpoint, the served model and checkpoint, its
request limits and the extra request fields of each effort. Before the first call of a process, and again after a
connection failure, the server must list the served name with the entry's checkpoint as its root, and the endpoint file
serve_local.py wrote (when the entry names one) must show the entry's checkpoint and revision; vLLM itself cannot report
the revision, so that guarantee rests on serve_local.py.

A call takes its model's slot before the journal records its intent (before_intent), so an intent means "about to send".
Nothing is billed and every answer is independent, so a request that ended without an answer may be sent again: refused
or reset connections, connect timeouts and HTTP 408/429/502/503/504 are retried with backoff, and once the retry budget
is spent the call is recorded as not dispatched (`local_model_server_unavailable`), so the run pauses and resume sends it
again; an intent or uncertain record of a local call is resent on resume too (journal.py). A request whose answer did not
arrive in time after it was sent (read timeout, `model_timeout`), a request the server rejects (400/422 and other 4xx)
or fails on (500), an answer that cannot be read (`invalid_response`), cut off at max_tokens or without content fail
only their item; five of one kind in a row from one model pause the run (five timeouts: `local_model_server_overloaded`).
A request with more images than the entry allows fails its item without being sent. 3xx and 401/403/404/405 mean a wrong
endpoint or served name and pause at once. Reasoning text (`reasoning_content`) never becomes output.
"""
from __future__ import annotations

import json
from pathlib import Path
import random
import re
import threading
import time
import uuid

import httpx

from . import model_registry
from .efficiency import model_spec
from .failures import ModelTurnFailure, NotDispatched, RuntimeBlocked, public_error
from .instructions import image_block, system_prompt

RETRY_DELAYS = (10, 30, 60, 120, 240)
RETRY_STATUS = {408, 429, 502, 503, 504}
REFUSED_STATUS = {401, 403, 404, 405}
# Consecutive item failures of one kind from one model that pause the run instead of holding more items.
BREAKER = 5
CONNECT_SECONDS = 10.0
# The pause reason of a breaker kind, when it is not local_model_repeated_<kind>.
BREAKER_REASONS = {"model_timeout": "local_model_server_overloaded"}
# Item failure codes of local calls (requeue-failed --local-failure).
FAILURE_CODES = ("model_timeout", "server_error", "invalid_request", "invalid_response", "max_tokens_truncated",
                 "structured_output_missing", "too_many_images", "local_input_error")
# Output schemas each role sends (graph/full nodes); the schema canary sends each of them once.
ROLE_SCHEMAS = {"audit": ("Audit",), "draft": ("Draft", "NextTurn"), "review": ("Review",), "supervise": ("Supervision",),
                "retrospect": ("Retrospective",), "diagnose": ("Diagnosis",), "prepare": ("Readiness",),
                "quantity": ("Quantity", "FullQuantity"), "interpret": ("Interpretation",)}
SCHEMA_CANARY_TOKENS = 16
CANARY_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["ok", "word"],
                 "properties": {"ok": {"type": "boolean"}, "word": {"type": "string"}}}


class LocalNotDispatched(NotDispatched):
    """No usable answer and nothing billed: the call stays not dispatched, the run pauses and resume sends it again."""

    def __init__(self, reason, evidence):
        super().__init__(reason, evidence)
        self.reason = reason

    def pause(self):
        return "runtime_error", self.reason


def response_format(schema, name):
    return {"type": "json_schema", "json_schema": {"name": re.sub(r"[^A-Za-z0-9_-]", "_", name)[:64] or "output",
                                                   "schema": schema, "strict": True}}


def item_failure(base, code, started=None, receipt=None, **error):
    """An item failure whose receipt keeps the failure (journal, failures.ItemCallFailure.record, requeue-failed)."""
    terminal = {"status": "failed", "error": {"code": code, **error}}
    receipt = {**(receipt or {**base, "token_usage": None, "output": None}), "status": "failed", "failure": terminal}
    if started is not None:
        receipt.setdefault("elapsed_seconds", time.monotonic() - started)
    return ModelTurnFailure(terminal, receipt)


def reasoning_seen(body):
    """Whether an answer carried reasoning: reasoning text, or reasoning tokens in its usage."""
    try:
        message = body["choices"][0]["message"]
        tokens = ((body.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        return bool(message.get("reasoning_content") or message.get("reasoning") or tokens > 0)
    except (KeyError, IndexError, TypeError, AttributeError):
        return False


class LocalBackend:
    live = True

    def __init__(self, config, work, client=None, sleep=time.sleep):
        self.config, self.work = config, Path(work)
        self.registry = model_registry.of(config)
        # Direct connections only: an environment proxy must not carry requests meant for the user's own servers.
        self.http = client or httpx.Client(trust_env=False, limits=httpx.Limits(max_connections=None, max_keepalive_connections=256))
        self.sleep = sleep
        self.lock = threading.Lock()
        self.slots = {}
        self.held = threading.local()  # per thread: the (model, slot) pairs admitted by before_intent
        self.verified = {}  # model -> its /v1/models entry, checked once per process
        self.verifying = {}
        self.failures = {}  # (model, kind) -> consecutive item failures
        self.down = {}  # model -> evidence once its server stayed unavailable through the whole retry budget
        self.evidence = None

    def models(self):
        """Registry models that serve a role here, with the efforts their roles use (and the guarded draft's "medium")."""
        used = {}
        for role, model, effort in self.role_pairs():
            used.setdefault(model, set()).add(effort)
        return {model: sorted(efforts) for model, efforts in sorted(used.items())}

    def role_pairs(self):
        """(role, model, effort) of every role served here (the guarded draft also with "medium")."""
        pairs = []
        for role in self.registry.roles_of("openai_compatible"):
            model, effort = self.registry.pair(role)
            pairs.append((role, model, effort))
            if role == "draft" and self.config.writer_effort_policy == "guarded" and effort != "medium":
                pairs.append((role, model, "medium"))
        return pairs

    def slot(self, model):
        with self.lock:
            if model not in self.slots:
                self.slots[model] = threading.BoundedSemaphore(self.registry.entry(model).concurrency or self.config.concurrency)
            return self.slots[model]

    def check(self, model):
        with self.lock:
            down = self.down.get(model)
            tripped = next((kind for (name, kind), count in self.failures.items() if name == model and count >= BREAKER), None)
        if down:
            raise LocalNotDispatched("local_model_server_unavailable", down)
        if tripped:
            raise LocalNotDispatched(BREAKER_REASONS.get(tripped, "local_model_repeated_" + tripped),
                                     {"model": model, "kind": tripped, "consecutive": BREAKER})

    def listed(self, model):
        """The server's /v1/models entry of the served name; ("unreachable"|"not_served"|"identity_mismatch", detail) else."""
        entry = self.registry.entry(model)
        try:
            reply = self.http.get(entry.base_url.rstrip("/") + "/models", timeout=httpx.Timeout(60, connect=CONNECT_SECONDS))
            if reply.status_code != 200:
                # Busy answers are tried again like a send; any other answer means a wrong endpoint.
                return None, ("unreachable" if reply.status_code in RETRY_STATUS else "not_served", "http_" + str(reply.status_code))
            data = reply.json().get("data", [])
        except (httpx.HTTPError, ValueError, AttributeError) as exc:
            return None, ("unreachable", type(exc).__name__)
        served = next((m for m in data if isinstance(m, dict) and m.get("id") == entry.served_name), None)
        if served is None:
            return None, ("not_served", entry.served_name)
        if served.get("root") != entry.checkpoint:
            return None, ("identity_mismatch", {"expected_checkpoint": entry.checkpoint, "served_root": served.get("root")})
        if entry.endpoint_file:
            try:
                record = json.loads(Path(entry.endpoint_file).read_text())
            except (OSError, ValueError):
                record = {}
            seen = {k: record.get(k) for k in ("status", "served_name", "checkpoint", "revision")}
            if seen != {"status": "ready", "served_name": entry.served_name, "checkpoint": entry.checkpoint, "revision": entry.revision}:
                return None, ("identity_mismatch", {"endpoint_file": entry.endpoint_file, "endpoint": seen, "expected_revision": entry.revision})
        return served, None

    def verify(self, model):
        """Once per process, before a model's first call: the server lists the served name with the entry's checkpoint.
        An unreachable server is tried like a send; a wrong name or checkpoint pauses at once."""
        with self.lock:
            if model in self.verified:
                return
            gate = self.verifying.setdefault(model, threading.Lock())
        with gate:
            # A model marked down (or failing) while this caller waited pauses at once instead of a retry budget of its own.
            self.check(model)
            if model in self.verified:
                return
            attempts = []
            while True:
                served, problem = self.listed(model)
                if served is not None:
                    with self.lock:
                        self.verified[model] = served
                    return
                if problem[0] != "unreachable":
                    raise LocalNotDispatched("local_model_" + problem[0], {"model": model, "detail": problem[1]})
                attempts.append(problem[1])
                if len(attempts) > len(RETRY_DELAYS):
                    evidence = {"model": model, "endpoint": self.registry.entry(model).base_url, "attempts": attempts}
                    with self.lock:
                        self.down.setdefault(model, evidence)
                    raise LocalNotDispatched("local_model_server_unavailable", evidence)
                self.sleep(round(RETRY_DELAYS[len(attempts) - 1] * (1 + random.random() * 0.25), 1))

    def before_intent(self, role):
        """Admission before the journal records an intent: a model found unavailable or failing pauses, its identity is
        checked, and the call takes its model's slot now (released by release_admission), so an intent means the request
        is about to be sent rather than waiting for room."""
        model = self.registry.pair(role)[0]
        self.check(model)
        self.verify(model)
        slot = self.slot(model)
        slot.acquire()
        stack = getattr(self.held, "slots", None)
        if stack is None:
            stack = self.held.slots = []
        stack.append((model, slot))

    def release_admission(self, role):
        stack = getattr(self.held, "slots", None)
        if stack:
            stack.pop()[1].release()

    def failed(self, model, kind, failure):
        """Count an item failure; the BREAKER-th in a row from this model pauses the run (its call is resent on resume)."""
        with self.lock:
            count = self.failures[(model, kind)] = self.failures.get((model, kind), 0) + 1
        if count >= BREAKER:
            raise LocalNotDispatched(BREAKER_REASONS.get(kind, "local_model_repeated_" + kind),
                                     {"model": model, "kind": kind, "consecutive": count, "last": failure.terminal.get("error")}) from failure
        raise failure

    def request(self, role, model, effort, payload, schema, korean_style):
        entry = self.registry.entry(model)
        content = [{"type": "image_url", "image_url": {"url": "data:%s;base64,%s" % image_block(path)}}
                   for path in payload.get("images", [])]
        content.append({"type": "text", "text": payload["text"]})
        return {**self.registry.request_fields(model, effort), "model": entry.served_name, "max_tokens": entry.max_tokens,
                "messages": [{"role": "system", "content": system_prompt(role, korean_style)},
                             {"role": "user", "content": content}],
                "response_format": response_format(schema, str(schema.get("title") or role))}

    def call(self, role, payload, schema, call_id, timeout, korean_style, progress=None, effort=None):
        model, effort = model_spec(role, self.config, effort)
        entry = self.registry.entry(model)
        if entry.kind != "openai_compatible":
            raise ValueError("role_not_routed_to_local_model:" + role)
        stack = getattr(self.held, "slots", None)
        admitted = bool(stack) and stack[-1][0] == model
        if not admitted:  # a direct caller (compare_judges): the same checks, and the slot for this call only
            self.check(model)
            self.verify(model)
            with self.slot(model):
                return self.send(role, model, effort, entry, payload, schema, call_id, timeout, korean_style, progress)
        return self.send(role, model, effort, entry, payload, schema, call_id, timeout, korean_style, progress)

    def send(self, role, model, effort, entry, payload, schema, call_id, timeout, korean_style, progress):
        base = {"call_id": call_id, "role": role, "model": model, "effort": effort, "model_provider": model_registry.LOCAL_PROVIDER,
                "auth_type": model_registry.LOCAL_AUTH, "endpoint": entry.base_url, "checkpoint": entry.checkpoint,
                "precision": entry.precision, "cost_usd": 0.0}
        images = payload.get("images", [])
        if len(images) > self.registry.max_images(model):
            # The server would refuse it; nothing is sent and the breaker does not count it.
            raise item_failure(base, "too_many_images", images=len(images), limit=self.registry.max_images(model))
        try:
            request = self.request(role, model, effort, payload, schema, korean_style)
        except Exception as exc:  # unreadable input image: nothing was sent, only this item fails
            raise item_failure(base, "local_input_error", type=type(exc).__name__) from exc
        attempts = []
        while True:
            self.check(model)
            started, retry = time.monotonic(), None
            if model not in self.verified:
                # The connection failed earlier: the server may have been replaced, so its identity is checked again first.
                served, problem = self.listed(model)
                if served is None and problem[0] != "unreachable":
                    raise LocalNotDispatched("local_model_" + problem[0], {"model": model, "detail": problem[1]})
                if served is None:
                    retry = {"identity_check": problem[1]}
                else:
                    with self.lock:
                        self.verified[model] = served
            if retry is None:
                if progress:
                    progress("local_request_started", {"model": model, "effort": effort, "attempt": len(attempts) + 1})
                try:
                    response = self.http.post(entry.base_url.rstrip("/") + "/chat/completions", json=request,
                                              timeout=httpx.Timeout(timeout, connect=min(CONNECT_SECONDS, timeout)))
                    retry = {"status": response.status_code} if response.status_code in RETRY_STATUS else None
                except httpx.ReadTimeout:
                    # Sent, and the answer took longer than the limit: this item fails; a run of them means overload.
                    self.failed(model, "model_timeout", item_failure(base, "model_timeout", started))
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    response, retry = None, {"error": type(exc).__name__}
                    with self.lock:
                        self.verified.pop(model, None)  # whoever answers next is checked again
                except httpx.HTTPError as exc:  # an undecodable answer and the like: answered, but unusable
                    self.failed(model, "invalid_response", item_failure(base, "invalid_response", started, type=type(exc).__name__))
                if retry is None:
                    return self.answered(model, entry, response, base, started)
            attempts.append(retry)
            with self.lock:
                down = self.down.get(model)
            if down or len(attempts) > len(RETRY_DELAYS):
                evidence = down or {"model": model, "endpoint": entry.base_url, "call_id": call_id, "attempts": attempts}
                with self.lock:
                    self.down.setdefault(model, evidence)
                raise LocalNotDispatched("local_model_server_unavailable", evidence)
            delay = round(RETRY_DELAYS[len(attempts) - 1] * (1 + random.random() * 0.25), 1)
            if progress:
                progress("local_model_retry", {"model": model, "attempt": len(attempts), "delay_seconds": delay, **retry})
            self.sleep(delay)

    def answered(self, model, entry, response, base, started):
        status = response.status_code
        if status != 200:
            message = public_error({"message": response.text[:500]})
            if 300 <= status < 400 or status in REFUSED_STATUS:
                # The endpoint or the served name is wrong, so no item can succeed.
                raise LocalNotDispatched("local_model_server_refused", {"model": model, "endpoint": entry.base_url,
                                                                        "status": status, **message})
            kind = "server_error" if status >= 500 else "invalid_request"
            self.failed(model, kind, item_failure(base, kind, started, status=status, **message))
        try:
            body = response.json()
            choice = body["choices"][0]
            message = choice["message"]
            usage = body.get("usage") or {}
            content = message.get("content")
            identifier = body.get("id") or "local-" + uuid.uuid4().hex
            served = body.get("model")
            receipt = {**base, "thread_id": identifier, "turn_id": identifier, "served_model": served,
                       "fallback_used": bool(served) and served != entry.served_name, "status": "completed",
                       "finish_reason": choice.get("finish_reason"),
                       # Reasoning text stays out of the output; only its presence and token count are kept.
                       "output": content if isinstance(content, str) else None,
                       "reasoning_returned": bool(message.get("reasoning_content") or message.get("reasoning")),
                       "token_usage": {"input": usage.get("prompt_tokens"), "output": usage.get("completion_tokens"),
                                       "reasoning": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                                       "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                                       "total": usage.get("total_tokens")} if usage else None,
                       "elapsed_seconds": time.monotonic() - started}
        except Exception as exc:  # whatever the answer looks like, reading it never leaves an unknown outcome
            self.failed(model, "invalid_response", item_failure(base, "invalid_response", started, type=type(exc).__name__))
        if receipt["finish_reason"] == "length" or not (receipt["output"] or "").strip():
            kind = "max_tokens_truncated" if receipt["finish_reason"] == "length" else "structured_output_missing"
            self.failed(model, kind, item_failure(base, kind, receipt=receipt))
        with self.lock:
            for key in [k for k in self.failures if k[0] == model]:
                del self.failures[key]
        return receipt

    def preflight(self, canary=False):
        """No original data: every local model's server lists its served name with the entry's checkpoint as root.
        With `canary`, one tiny text-only structured answer per model and effort its roles use must parse (and show
        reasoning where the effort expects it), and every role's real output schema, sent once per role, model and
        effort with a few output tokens, must be accepted (HTTP 200, any finish reason)."""
        models = {}
        for model, efforts in self.models().items():
            entry = self.registry.entry(model)
            served, problem = self.listed(model)
            if served is None:
                raise RuntimeBlocked("local_model_%s:%s:%s" % ("server_unreachable" if problem[0] == "unreachable" else problem[0],
                                                              model, json.dumps(problem[1], ensure_ascii=False)))
            with self.lock:
                self.verified[model] = served
            models[model] = {"endpoint": entry.base_url, "served_name": entry.served_name, "checkpoint": entry.checkpoint,
                             "precision": entry.precision, "max_model_len": served.get("max_model_len"), "efforts": efforts}
            if canary:
                models[model]["canary"] = {effort: self.canary(model, effort) for effort in efforts}
        if canary:
            for role, model, effort in self.role_pairs():
                models[model].setdefault("schema_canary", {})[role + "/" + effort] = {
                    name: self.schema_canary(role, model, effort, name) for name in ROLE_SCHEMAS.get(role, ())}
        self.evidence = {"status": "passed", "kind": "openai_compatible", "models": models}
        return self.evidence

    def schema_canary(self, role, model, effort, name):
        """The role's real request shape and output schema with a placeholder text and a few output tokens."""
        from . import contracts
        from .failures import model_schema
        entry = self.registry.entry(model)
        request = {**self.request(role, model, effort, {"text": "{}"}, model_schema(getattr(contracts, name)), False),
                   "max_tokens": SCHEMA_CANARY_TOKENS}
        started = time.monotonic()
        try:
            reply = self.http.post(entry.base_url.rstrip("/") + "/chat/completions", json=request,
                                   timeout=httpx.Timeout(entry.timeout_seconds or model_registry.DEFAULT_TIMEOUT_SECONDS,
                                                         connect=CONNECT_SECONDS))
        except httpx.HTTPError as exc:
            raise RuntimeBlocked("local_model_schema_canary_failed:%s/%s:%s:%s:%s" % (model, effort, role, name, type(exc).__name__)) from exc
        if reply.status_code != 200:
            raise RuntimeBlocked("local_model_schema_rejected:%s/%s:%s:%s:http_%d:%s" % (
                model, effort, role, name, reply.status_code, (public_error({"message": reply.text[:300]}).get("message") or "")))
        try:
            finish = reply.json()["choices"][0].get("finish_reason")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            finish = None
        return {"passed": True, "finish_reason": finish, "elapsed_seconds": round(time.monotonic() - started, 2)}

    def canary(self, model, effort):
        entry = self.registry.entry(model)
        request = {**self.registry.request_fields(model, effort), "model": entry.served_name, "max_tokens": entry.max_tokens,
                   "messages": [{"role": "user", "content": 'Return a JSON object with "ok" set to true and "word" set to "canary".'}],
                   "response_format": response_format(CANARY_SCHEMA, "canary")}
        started = time.monotonic()
        try:
            reply = self.http.post(entry.base_url.rstrip("/") + "/chat/completions", json=request,
                                   timeout=httpx.Timeout(entry.timeout_seconds or model_registry.DEFAULT_TIMEOUT_SECONDS,
                                                         connect=CONNECT_SECONDS))
            body = reply.json()
            choice = body["choices"][0]
            value = json.loads(choice["message"].get("content") or "")
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise RuntimeBlocked("local_model_structured_output_failed:" + model + "/" + effort + ":" + type(exc).__name__) from exc
        if not (isinstance(value, dict) and isinstance(value.get("ok"), bool) and isinstance(value.get("word"), str)):
            raise RuntimeBlocked("local_model_structured_output_failed:" + model + "/" + effort + ":schema")
        if self.registry.expects_reasoning(model, effort) and not reasoning_seen(body):
            # Thinking turned on without a reasoning parser decodes JSON from the first token: no reasoning happens.
            raise RuntimeBlocked("local_model_reasoning_missing:" + model + "/" + effort)
        return {"passed": True, "served_model": body.get("model"), "finish_reason": choice.get("finish_reason"),
                "reasoning": reasoning_seen(body), "usage": body.get("usage"),
                "elapsed_seconds": round(time.monotonic() - started, 2)}

    def close(self):
        self.http.close()
