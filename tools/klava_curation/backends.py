"""The model backend of a live run: every role goes to the model server its registry entry names (model_registry.py,
local_backend.LocalBackend), and the preflight records which model serves each role."""
from __future__ import annotations

from pathlib import Path

from . import model_registry
from .local_backend import LocalBackend


class ModelBackend:
    live = True

    def __init__(self, config, work, local=None):
        self.config, self.work = config, Path(work)
        self.registry = model_registry.of(config)
        self.local = local if local is not None else LocalBackend(config, work)
        self.evidence = None

    def preflight(self, canary=False):
        """Routes and the model servers (with `canary`, one tiny structured answer each). No original data is sent."""
        evidence = {"status": "passed", "routes": {role: [*self.registry.pair(role), self.registry.kind(role)]
                                                   for role in sorted(self.registry.roles)}}
        evidence["local_models"] = self.local.preflight(canary=canary)
        self.evidence = evidence
        return evidence

    def before_intent(self, role):
        hook = getattr(self.local, "before_intent", None)
        if hook is not None:
            hook(role)

    def release_admission(self, role):
        hook = getattr(self.local, "release_admission", None)
        if hook is not None:
            hook(role)

    def call(self, role, payload, schema, call_id, timeout, korean_style, progress=None, effort=None):
        return self.local.call(role, payload, schema, call_id, timeout, korean_style, progress=progress, effort=effort)

    def close(self):
        self.local.close()


def verify_models(config, work):
    """Live check without original data: the routes and every model server (listed served name, one structured-output
    canary per model and effort its roles use, each role's output schema)."""
    import time
    from .data import save
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    backend = ModelBackend(config, work)
    try:
        proof = {**backend.preflight(canary=True), "evidence_kind": "live_service", "checked_at": time.time()}
    except Exception as exc:
        proof = {"status": "failed", "error": type(exc).__name__, "reason": str(exc)[:500], "checked_at": time.time()}
    finally:
        backend.close()
    save(work / "model-verification.json", proof)
    return proof
