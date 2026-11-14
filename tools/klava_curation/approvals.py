"""Content-bound final quality approvals, independent of run checkpoints.

Only host-finalized rows are indexed. A cache hit retains the original completed
model receipts, and never exempts current image/evaluation/loader/tool checks.
"""
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import threading

from . import model_registry
from .contracts import CRITERIA_VERSION, PROMPTS, Taxonomy, role_prompt, served_models
from .efficiency import request_model

APPROVAL_ROLES = ("audit", "draft", "review")
from .data import digest, encode, object_hash
from .instructions import KOREAN_STYLE


@lru_cache(maxsize=128)
def file_hash(path, size, mtime):
    return digest(path)


def fingerprint(path):
    p = Path(path)
    stat = p.stat()
    return file_hash(str(p), stat.st_size, stat.st_mtime_ns)


def tokenizer_fingerprint(name):
    from huggingface_hub import try_to_load_from_cache
    result = {}
    for filename in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "config.json"):
        path = Path(name) / filename if Path(name).is_dir() else try_to_load_from_cache(name, filename)
        result[filename] = fingerprint(path) if isinstance(path, (str, Path)) and Path(path).is_file() else None
    return result


def registry_path(config, work, live):
    root = Path(config.repo_root).resolve()
    default = Path.home() / ".local/state/klava-curation" / object_hash(str(root))[:16] / "approvals.sqlite"
    # Offline fixtures cannot populate the default production registry.
    return Path(config.approval_registry or (default if live else Path(work) / "test-approvals.sqlite")).resolve()


class ApprovalRegistry:
    def __init__(self, config, work, live):
        root = Path(config.repo_root).resolve()
        self.models = model_registry.of(config)
        self.path = registry_path(config, work, live)
        if self.path.is_relative_to(root) or self.path.is_relative_to(Path(config.data_root).resolve()):
            raise ValueError("approval_registry_must_be_outside_repository_and_originals")
        contract = {"version": "final-approvals-v1", "live_model_run": live,
            # Only the roles whose outputs become approvals; supervisor/retrospective/judgment prompts do not.
            # request_model: the registry pair. The model identity (checkpoint, precision, effort request fields) keeps
            # approvals of a swapped model apart.
            "criteria": CRITERIA_VERSION, "models": {r: request_model(r, config) for r in APPROVAL_ROLES},
            "model_identity": {r: self.models.identity(request_model(r, config)) for r in APPROVAL_ROLES},
            "prompts": {r: PROMPTS[r] for r in APPROVAL_ROLES}, "style": KOREAN_STYLE,
            "audit_role": role_prompt("audit"), "review_role": role_prompt("review"),
            "max_len": config.max_len, "vision_tokens": config.vision_tokens,
            "tokenizer": config.tokenizer, "tokenizer_files": tokenizer_fingerprint(config.tokenizer),
            "implementation": {p: fingerprint(root / p) for p in (
                "src/kava/data/vlm.py", "src/kava/data/klava_chat_template.jinja", "src/kava/data/tokenizer.py",
                "src/kava/tooling.py", "tools/klava_curation/labels.py",
                "tools/klava_curation/tool_support.py", "tools/klava_curation/approvals.py")}}
        self.contract = object_hash(contract)
        self.live = live
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("CREATE TABLE IF NOT EXISTS approvals(key TEXT PRIMARY KEY, payload TEXT NOT NULL, sha TEXT NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS model_receipts(key TEXT PRIMARY KEY, response TEXT NOT NULL, sha TEXT NOT NULL)")
        self.db.commit()
        self.lock = threading.RLock()

    def row_key(self, row, stage, image_sha):
        content = {k: v for k, v in row.items() if k != "image"}
        return object_hash(["row", self.contract, stage, content, image_sha])

    def source_key(self, source):
        if "row" in source:
            return self.row_key(source["row"], source["stage"], source.get("image_sha256"))
        return object_hash(["text", source.get("text"), source.get("sha256")])

    def job_key(self, job, selection):
        parts = ["job", self.contract, job["operation"], job["stage"],
            job.get("image_sha256"), sorted(self.source_key(s) for s in job["sources"]),
            job["require_think"], selection["objective"] if job["new"] else None]
        if job["new"] and (job.get("task_recipe") or job.get("ground_truth") or job.get("offered_tools") or job.get("extra_images")):
            # A different recipe, ground truth or offered tool set is a different synthesis task.
            parts.append([job.get("task_recipe"), job.get("ground_truth"), job.get("offered_tools"),
                          [e["image_sha256"] for e in job.get("extra_images", [])]])
        return object_hash(parts)

    def proof(self, work, receipt, *, persist=True):
        path = Path(receipt.get("receipt_work", work)) / "journal.sqlite"
        with sqlite3.connect("file:" + str(path) + "?mode=ro", uri=True) as db:
            row = db.execute("SELECT status,response,request FROM calls WHERE id=?", (receipt.get("call_id"),)).fetchone()
        if not row or row[0] != "completed" or not row[1]:
            raise ValueError("final_approval_requires_completed_model_receipt")
        response = json.loads(row[1])
        request = json.loads(row[2])
        if response.get("status") != "completed" or response.get("thread_id") != receipt.get("thread_id"):
            raise ValueError("final_approval_model_receipt_mismatch")
        # A request is answered by its own pair. The registry entry of the model that answered (active or historical)
        # names the provider and account kinds it may carry.
        served = (response.get("model"), response.get("effort"))
        if self.live and (served not in served_models(request["model"]) or not self.models.accepts(served[0], response)):
            raise ValueError("final_approval_requires_managed_specified_model")
        sha = object_hash(response)
        key = object_hash([str(path), receipt["call_id"], sha])
        if persist:
            with self.lock, self.db:
                self.db.execute("INSERT OR REPLACE INTO model_receipts VALUES(?,?,?)", (key, encode(response), sha))
        return {"journal": str(path), "call_id": receipt["call_id"], "thread_id": receipt["thread_id"],
                "response_sha256": sha, "receipt_key": key}

    def get(self, key):
        with self.lock:
            entry = self.db.execute("SELECT payload,sha FROM approvals WHERE key=?", (key,)).fetchone()
        if not entry:
            return None
        try:
            value = json.loads(entry[0])
            if object_hash(value) != entry[1] or value["contract"] != self.contract:
                return None
            for proof in value["proofs"]:
                with self.lock:
                    saved = self.db.execute("SELECT response,sha FROM model_receipts WHERE key=?", (proof["receipt_key"],)).fetchone()
                if not saved:
                    return None
                response = json.loads(saved[0])
                if (object_hash(response) != saved[1] or saved[1] != proof["response_sha256"]
                        or response.get("status") != "completed" or response.get("thread_id") != proof["thread_id"]
                        or response.get("call_id") != proof["call_id"]):
                    return None
            return value
        except (OSError, sqlite3.Error, ValueError, KeyError, TypeError):
            return None

    def put(self, key, value):
        if self.get(key):
            return
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO approvals VALUES(?,?,?)", (key, encode(value), object_hash(value)))

    def remember(self, result, audits, selection, journal_work, receipt_roots):
        if result.get("approval_reuse") or result["independent_review"].get("approval_reuse"):
            return
        review, job = result["independent_review"], result["job"]
        if result["status"] != "approved" or not result["label_check"].get("passed"):
            return
        if job["operation"] != "unchanged":
            if review.get("decision") != "approve" or not (review.get("grounded") and review.get("objective_met")):
                return
            if result["draft"]["thread_id"] == review["thread_id"]:
                return
        elif review.get("decision") != "pass":
            return
        elif review.get("partial_call"):
            # An unchanged row's review is its audit judgment, and its row_key is the source_key that
            # audit() reads: a judgment kept from a partial audit call (graph.py) must not be stored there.
            return
        proofs = [self.proof(journal_work, review)]
        if job["operation"] != "unchanged":
            proofs.append(self.proof(journal_work, result["draft"]))
        source_audits = []
        for source in job["sources"]:
            assessment = audits.get(source.get("row_id"))
            if assessment:
                reuse = assessment.get("approval_reuse")
                proofs.extend(reuse["proofs"] if reuse else [self.proof(journal_work, assessment)])
                source_audits.append((source, assessment))
        proofs = list({encode(p): p for p in proofs}.values())
        base = {"contract": self.contract, "proofs": proofs, "receipt_roots": receipt_roots,
                "origin_work": str(journal_work), "result": result}
        if job["operation"] != "unchanged":
            self.put(self.job_key(job, selection), base)
        # A corrected/synthesized/exported row may become an original later.
        assessment = {"decision": "pass", "reasons": [], "taxonomy": result["taxonomy"],
                      "call_id": review["call_id"], "thread_id": review["thread_id"]}
        self.put(self.row_key(result["row"], result["stage"], job.get("image_sha256")), {**base, "assessment": assessment})
        for source, assessment in source_audits:
            if assessment.get("historical_audit_model") or assessment.get("historical_import"):
                continue  # judged under an earlier run's models or prompts; never reused as a current-contract judgment
            if assessment.get("partial_call"):
                continue  # kept from a combined audit that left rows out (graph.py): never reused by another run
            self.put(self.source_key(source), {**base, "assessment": assessment})

    def revoke(self, result, selection):
        """Forget an approval that a later check (the supervisor sample) rejected, so no run reuses it."""
        job = result["job"]
        keys = [self.row_key(result["row"], result["stage"], job.get("image_sha256"))]
        if job["operation"] != "unchanged":
            keys.append(self.job_key(job, selection))
        else:
            keys += [self.source_key(source) for source in job["sources"]]
        with self.lock, self.db:
            self.db.executemany("DELETE FROM approvals WHERE key=?", [(k,) for k in keys])

    def reuse_info(self, key, value):
        return {"registry": str(self.path), "key": key, "origin_work": value["origin_work"],
                "proofs": value["proofs"], "receipt_roots": value["receipt_roots"]}

    def audit(self, source):
        key = self.source_key(source)
        value = self.get(key)
        if not value or "assessment" not in value:
            return None
        assessment = value["assessment"]
        Taxonomy.model_validate(assessment["taxonomy"])
        return {**assessment, "row_id": source["row_id"], "approval_reuse": self.reuse_info(key, value)}

    def close(self):
        self.db.close()
