"""Model registry: which model serves each role, read from a JSON file outside the repository (config `model_registry`).

The code dispatches on an entry's `kind`, never on a model's name, so shared code and documents name no model:
- `openai_compatible`: an OpenAI-compatible chat-completions server (vLLM) on the user's own GPUs (local_backend.py).
  `served_name` is the name the server lists and `checkpoint` the model it must report (/v1/models `root`); `efforts`
  maps each effort label to extra request fields (`expects_reasoning: true` is not sent: it makes verify-models require
  reasoning output); `reasoning_parser`, `max_images` and `trust_remote_code` are passed to the server by serve_local.py.
  A hub checkpoint names its `revision` (a full commit hash), which serve_local.py downloads and serves; vLLM cannot report
  the revision, so when `endpoint_file` names the endpoint JSON serve_local.py wrote, the identity check compares it too.
- `historical`: never dispatched. It names a model that answered an earlier run, with the provider and account kinds its
  receipts carry, so that migration and final approval can still check those receipts.
What a run binds (graph.Engine, Registry.binding) is the role -> model mapping and, for every referenced model, its
identity (kind, served name, checkpoint, revision, precision, effort fields, output and image limits, reasoning parser,
remote code). Endpoints, endpoint files, time limits, concurrency and unreferenced entries are runtime settings: a server
relaunched on another host keeps the run resumable, and the local backend checks the served checkpoint at every start and
resume.

    {"roles": {"draft": ["writer-a", "high"], "review": ["judge-b", "high"], ..., "interpret": ["planner-x", "high"]},
     "models": {"writer-a": {"kind": "openai_compatible", "base_url": "http://host:8000/v1", "served_name": "...",
                             "checkpoint": "org/repo", "revision": "<40-hex commit>", "precision": "int4",
                             "endpoint_file": "/nfs/endpoints/writer-a.json", "timeout_seconds": 900, "concurrency": 64,
                             "max_tokens": 8192, "max_images": 8, "reasoning_parser": "...",
                             "efforts": {"high": {"chat_template_kwargs": {"enable_thinking": true}, "expects_reasoning": true}}},
                "planner-x": {"kind": "openai_compatible", ...},
                "old-judge": {"kind": "historical", "model_provider": "...", "auth_types": ["..."]}}}
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, model_validator

ROLES = ("draft", "audit", "review", "supervise", "retrospect", "diagnose", "prepare", "quantity", "interpret")
# What the receipts of a dispatched model carry (local_backend.LocalBackend).
LOCAL_PROVIDER, LOCAL_AUTH = "openai_compatible", "local_endpoint"
DEFAULT_TIMEOUT_SECONDS = 900.0
DEFAULT_MAX_IMAGES = 8
# Request fields the local backend owns; an effort's extra fields may not replace them.
RESERVED_FIELDS = {"model", "messages", "response_format", "stream", "n", "max_tokens", "max_completion_tokens"}
# Effort keys that describe the effort instead of being sent with it.
EFFORT_META = {"expects_reasoning"}
LOCAL_FIELDS = ("base_url", "served_name", "max_tokens", "efforts", "concurrency", "reasoning_parser", "max_images",
                "revision", "endpoint_file", "trust_remote_code")
HISTORY_FIELDS = ("model_provider", "auth_types")


class Entry(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    kind: Literal["openai_compatible", "historical"]
    base_url: str | None = None
    served_name: str | None = Field(default=None, min_length=1)
    checkpoint: str | None = None
    precision: str | None = None
    timeout_seconds: float | None = Field(default=None, gt=0)
    concurrency: int | None = Field(default=None, ge=1)
    max_tokens: int | None = Field(default=None, ge=1)
    efforts: dict[str, dict] = Field(default_factory=dict)
    reasoning_parser: str | None = Field(default=None, min_length=1)
    max_images: int | None = Field(default=None, ge=1)
    revision: str | None = Field(default=None, pattern=r"^[0-9a-f]{40}$")
    endpoint_file: str | None = None
    trust_remote_code: bool | None = None
    model_provider: str | None = Field(default=None, min_length=1)
    auth_types: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def fields_of_kind(self):
        given = {name for name in (*LOCAL_FIELDS, *HISTORY_FIELDS, "checkpoint", "precision", "timeout_seconds")
                 if getattr(self, name) not in (None, {}, [])}
        if self.kind == "openai_compatible":
            if {"base_url", "served_name", "checkpoint", "precision", "max_tokens", "efforts"} - given or given & set(HISTORY_FIELDS):
                raise ValueError("openai_compatible entries take base_url, served_name, checkpoint, precision, max_tokens and efforts")
            url = urlparse(self.base_url)
            if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query or url.fragment:
                raise ValueError("base_url must be an HTTP(S) URL without credentials, query or fragment")
            if any(set(fields) & RESERVED_FIELDS for fields in self.efforts.values()):
                raise ValueError("effort fields may not replace " + ", ".join(sorted(RESERVED_FIELDS)))
            if any(not isinstance(fields.get("expects_reasoning", False), bool) for fields in self.efforts.values()):
                raise ValueError("expects_reasoning is true or false")
            if Path(self.checkpoint).is_absolute() == bool(self.revision):
                raise ValueError("a hub checkpoint takes its revision (a full commit hash); a local checkpoint path takes none")
            if self.endpoint_file and not Path(self.endpoint_file).is_absolute():
                raise ValueError("endpoint_file must be an absolute path")
        elif set(HISTORY_FIELDS) - given or given & {*LOCAL_FIELDS, "timeout_seconds"}:
            raise ValueError("historical entries take model_provider and auth_types (and optionally checkpoint, precision)")
        return self


class Registry(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    roles: dict[Literal[ROLES], tuple[str, str]]
    models: dict[str, Entry]

    @model_validator(mode="after")
    def consistent(self):
        missing = [role for role in ROLES if role not in self.roles]
        if missing:
            raise ValueError("model registry lacks roles: " + ", ".join(missing))
        for role, (name, effort) in self.roles.items():
            entry = self.models.get(name)
            if entry is None or entry.kind == "historical":
                raise ValueError(f"role {role} needs a dispatchable model entry, not {name!r}")
            if not effort or effort not in entry.efforts:
                raise ValueError(f"role {role}: effort {effort!r} is not listed for {name!r}")
        writer = self.models[self.roles["draft"][0]]
        for role in ("review", "audit"):
            judge = self.models[self.roles[role][0]]
            if self.roles["draft"][0] == self.roles[role][0] or (writer.checkpoint and writer.checkpoint == judge.checkpoint):
                raise ValueError("the draft model must differ from the audit and review models (name and checkpoint)")
        return self

    def pair(self, role):
        try:
            return tuple(self.roles[role])
        except KeyError:
            raise ValueError("model_registry_role_missing:" + role) from None

    def entry(self, model):
        return self.models[model]

    def kind(self, role):
        return self.models[self.pair(role)[0]].kind

    def roles_of(self, kind):
        return sorted(role for role in self.roles if self.kind(role) == kind)

    def timeout(self, role):
        return self.models[self.pair(role)[0]].timeout_seconds or DEFAULT_TIMEOUT_SECONDS

    def max_images(self, model):
        return self.models[model].max_images or DEFAULT_MAX_IMAGES

    def request_fields(self, model, effort):
        return {k: v for k, v in self.models[model].efforts[effort].items() if k not in EFFORT_META}

    def expects_reasoning(self, model, effort):
        return bool(self.models[model].efforts[effort].get("expects_reasoning"))

    def identity_of(self, model, efforts):
        """What makes a model's answers comparable: its kind, served name, checkpoint, precision, the listed efforts'
        fields, its output and image limits and its reasoning parser. Endpoints, time limits and concurrency are left out."""
        entry = self.models.get(model)
        if entry is None:
            return None
        if entry.kind != "openai_compatible":
            return entry.model_dump(include={"kind", "model_provider", "auth_types"}, exclude_none=True)
        return {"kind": entry.kind, "served_name": entry.served_name, "checkpoint": entry.checkpoint, "revision": entry.revision,
                "precision": entry.precision, "max_tokens": entry.max_tokens, "max_images": self.max_images(model),
                "reasoning_parser": entry.reasoning_parser, "trust_remote_code": bool(entry.trust_remote_code),
                "efforts": {effort: entry.efforts.get(effort) for effort in sorted(efforts)}}

    def identity(self, spec):
        """The identity of a request model (a [model, effort] pair), as a one-item list."""
        model, effort = spec
        return [{"model": model, "effort": effort, **(self.identity_of(model, [effort]) or {})}]

    def accepts(self, model, response):
        """A completed live receipt came from the provider and account kind of the entry that served it (no fallback)."""
        entry = self.models.get(model)
        if entry is None or response.get("fallback_used") is True:
            return False
        if entry.kind == "openai_compatible":
            provider, auth = LOCAL_PROVIDER, {LOCAL_AUTH}
        else:
            provider, auth = entry.model_provider, set(entry.auth_types)
        return response.get("model_provider") == provider and response.get("auth_type") in auth

    def binding(self, config):
        """What a run binds: the role pairs and the identity of each model they reference with the efforts the run uses
        (the guarded draft also "medium")."""
        used = {}
        for model, effort in self.roles.values():
            used.setdefault(model, set()).add(effort)
        if getattr(config, "writer_effort_policy", "high") == "guarded":
            used[self.pair("draft")[0]].add("medium")
        return {"roles": {role: list(pair) for role, pair in sorted(self.roles.items())},
                "models": {model: self.identity_of(model, efforts) for model, efforts in sorted(used.items())}}


def same_identity(bound, registry, model, effort):
    """A model identity bound by an earlier run (Registry.binding) matches the current entry for this effort."""
    current = registry.identity_of(model, [effort])
    if not bound or current is None:
        return False
    return ({k: v for k, v in bound.items() if k != "efforts"} == {k: v for k, v in current.items() if k != "efforts"}
            and (bound.get("efforts") or {}).get(effort) == (current.get("efforts") or {}).get(effort))


def load(path):
    path = Path(path)
    if not path.is_absolute():
        raise ValueError("model_registry must be an absolute path")
    try:
        text = path.read_text()
    except OSError as exc:
        raise ValueError("model registry unreadable: " + str(path)) from exc
    return Registry.model_validate_json(text)


def of(config):
    """The registry a config was validated with (contracts.Config keeps it), or the file it names."""
    registry = getattr(config, "_registry", None)
    return registry if registry is not None else load(config.model_registry)
