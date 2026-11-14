"""Compare candidate judge models on one stratified sample of an audit run's committed original-row judgments.

$PY -m tools.klava_curation.compare_judges --source <BASE>/run --registry <abs registry> --models <name>[:<effort>],... \
    [--config <BASE>/config.json | --image-batch-size K] [--sample 400] [--seed klava-compare] --out <dir> [--retry-failures]

The source run is opened read-only (SQLite mode=ro) and never written. The sample (committed judgments with a completed
audit receipt, stratified by data source, image or text, and committed verdict, fixed seed) and its requests are saved
under --out, so every model sees the same requests and a rerun resumes. Requests are built with the production code:
each sampled row joins the committed rows of the same image content in queue order, grouped by full.audit_jobs with the
image batch size (image_audit_batch_size of --config, else 1), and graph.audit_data builds the request (rows as the judge
sees them, host evidence for another path of the same file) with the task context, operating memory notes (memory.py)
and Korean style of the sampled row's recorded audit call. Models are registry entries of kind openai_compatible, called through local_backend.LocalBackend.
Answers are cached by the model's identity (model_registry.identity_of) and the request, so an edited entry never
reuses another model's answers; item failures are cached apart and sent again only with --retry-failures.
The report (report.json, report.md) gives agreement with the committed verdict, confusion matrices, agreement per stratum
and per model that produced the committed verdict, schema failures, timeouts, latency and tokens. Candidate verdicts get
the production adjustments (a pass of a row with structural or label errors becomes repair; a committed exclusion for
unverified tool execution stays exclude). Groups ignore batch boundaries, so a group may differ from the one production
sent when a batch boundary split an image's rows.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import heapq
import json
from pathlib import Path
import sqlite3
import statistics
import threading
from types import SimpleNamespace

from pydantic import ValidationError

from . import model_registry
from .contracts import Audit
from .data import digest, encode, object_hash, save
from .failures import ModelTurnFailure, model_schema

VERDICTS = ("pass", "repair", "exclude")


def readonly(path):
    return closing(sqlite3.connect("file:" + str(path) + "?mode=ro", uri=True, timeout=60))


def stratum(manifest, has_image, verdict):
    """Data source (the manifest's folder and file name), image or text, committed verdict."""
    return "%s|%s|%s" % ("/".join(Path(manifest).parts[-2:]), "image" if has_image else "text", verdict)


def population(source):
    """(row_id, stratum) of every committed judgment that came from a completed audit call of this lineage."""
    with readonly(Path(source) / "inventory.sqlite") as db:
        for row_id, decision, call_id, completed, reused, manifest, has_image in db.execute(
                """SELECT j.id, json_extract(j.payload,'$.decision'), json_extract(j.payload,'$.call_id'),
                          json_extract(j.payload,'$.audit_completed'), json_extract(j.payload,'$.approval_reuse') IS NOT NULL,
                          r.manifest, r.image IS NOT NULL FROM judgments j JOIN corpus_rows r ON r.id=j.id"""):
            if decision in VERDICTS and call_id and completed != 0 and not reused:
                yield row_id, stratum(manifest, has_image, decision)


def allocate(sizes, n):
    """Per-stratum sample sizes: half of n spread equally (so rare verdicts appear), the rest by population share
    (largest remainder), each capped by the stratum's size; what a capped stratum cannot take goes to the others."""
    quota = {key: 0 for key in sizes}
    left = min(n, sum(sizes.values()))
    while left > 0:
        open_keys = sorted(k for k in sizes if quota[k] < sizes[k])
        equal = max(1, (left // 2) // max(1, len(open_keys))) if left > 1 else 1
        for key in open_keys:
            take = min(equal, sizes[key] - quota[key], left)
            quota[key] += take
            left -= take
        open_keys = [k for k in open_keys if quota[k] < sizes[k]]
        if left <= 0 or not open_keys:
            break
        total = sum(sizes[k] for k in open_keys)
        shares = {k: left * sizes[k] / total for k in open_keys}
        floors = {k: min(int(shares[k]), sizes[k] - quota[k]) for k in open_keys}
        for key in open_keys:
            quota[key] += floors[key]
            left -= floors[key]
        for key in sorted(open_keys, key=lambda k: (-(shares[k] - int(shares[k])), k)):
            if left > 0 and quota[key] < sizes[key]:
                quota[key] += 1
                left -= 1
    return quota


def ordered_candidates(source, n, seed):
    """Per stratum, its population and the n rows with the smallest seeded hash (in that order)."""
    sizes, heaps = {}, {}
    for row_id, key in population(source):
        sizes[key] = sizes.get(key, 0) + 1
        rank = int(hashlib.sha256(("%s:%s" % (seed, row_id)).encode()).hexdigest(), 16)
        heap = heaps.setdefault(key, [])  # the n smallest ranks, the largest kept one on top (negated in a min-heap)
        if len(heap) < n:
            heapq.heappush(heap, (-rank, row_id))
        elif rank < -heap[0][0]:
            heapq.heapreplace(heap, (-rank, row_id))
    return sizes, {key: [row_id for _, row_id in sorted(heap, reverse=True)] for key, heap in heaps.items()}


def recorded_call(source, judgment):
    """The completed audit call that produced a committed judgment: this run's calls, its inherited calls, or the
    receipt journal the judgment names. (request, response) or None."""
    journals = [Path(source) / "journal.sqlite"]
    if judgment.get("receipt_work"):
        journals.append(Path(judgment["receipt_work"]) / "journal.sqlite")
    for journal in journals:
        if not journal.is_file():
            continue
        with readonly(journal) as db:
            tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            for table in ("calls", "prior_calls"):
                if table not in tables:
                    continue
                for request, response in db.execute("SELECT request,response FROM %s WHERE id=? AND status='completed'" % table,
                                                    (judgment["call_id"],)):
                    request, response = json.loads(request), json.loads(response or "{}")
                    if request.get("role") == "audit" and (not judgment.get("thread_id") or response.get("thread_id") == judgment["thread_id"]):
                        return request, response
    return None


def production_row(found):
    """A corpus row as the audit node receives it (corpus.Corpus.rows plus the label check stored with its judgment)."""
    row_id, stage, payload, image, errors, sha, error, judgment, label_check = found
    errors = json.loads(errors) + ([error] if error else [])
    reasons = json.loads(judgment).get("reasons", [])
    if "structured_tools_unsupported" in errors and "unverified_tool_execution" not in reasons:
        errors.remove("structured_tools_unsupported")  # production found the row's tool receipts valid
    value = {"row_id": row_id, "stage": stage, "row": json.loads(payload), "image": image,
             "image_sha256": sha if not error else None, "structural_errors": errors}
    if label_check:
        value["label_check"] = json.loads(label_check)
    return value


ROW_QUERY = """SELECT r.id, r.stage, r.payload, r.image, r.errors, a.sha, a.error, j.payload, j.label_check
               FROM corpus_rows r JOIN judgments j ON j.id=r.id LEFT JOIN assets a ON a.path=r.image
               LEFT JOIN audit_queue q ON q.ordinal=r.ordinal"""


def audit_group(db, row_id, image_batch_size):
    """The production audit job holding this row: committed rows of its image content in queue order, grouped by
    full.audit_jobs with the image batch size."""
    from .full import audit_jobs
    found = db.execute(ROW_QUERY + " WHERE r.id=?", (row_id,)).fetchone()
    row = production_row(found)
    if image_batch_size > 1 and row["image_sha256"]:
        rows = [production_row(f) for f in db.execute(ROW_QUERY + " WHERE a.sha=? AND a.error IS NULL ORDER BY q.seq, r.ordinal",
                                                       (row["image_sha256"],))]
    else:
        rows = [row]
    return next(job for job in audit_jobs(rows, "all_rows_v1", image_batch_size, 1) if row_id in {r["row_id"] for r in job["rows"]})


def build_sample(source, n, seed, image_batch_size=1):
    from .graph import audit_data
    sizes, candidates = ordered_candidates(source, n, seed)
    quota = allocate(sizes, n)
    rows, requests, skipped = [], {}, {}
    with readonly(Path(source) / "inventory.sqlite") as db:
        for key in sorted(candidates):
            taken = 0
            for row_id in candidates[key]:
                if taken >= quota[key]:
                    break
                judgment = json.loads(db.execute("SELECT payload FROM judgments WHERE id=?", (row_id,)).fetchone()[0])
                call = recorded_call(source, judgment)
                if call is None:
                    skipped["recorded_call_missing"] = skipped.get("recorded_call_missing", 0) + 1
                    continue
                job = audit_group(db, row_id, image_batch_size)
                image = job.get("image") if job.get("image_sha256") else None
                own = next(r for r in job["rows"] if r["row_id"] == row_id)
                if own.get("image") and not image:
                    skipped["image_missing"] = skipped.get("image_missing", 0) + 1
                    continue
                if image and (not Path(image).is_file() or digest(image) != job["image_sha256"]):
                    skipped["image_changed"] = skipped.get("image_changed", 0) + 1
                    continue
                recorded = json.loads(call[0]["payload"]["text"])
                data = audit_data(job, job["rows"], recorded.get("task_context", {}))
                if "operating_memory" in recorded:  # the notes the production audit carried (graph.Engine.call)
                    data["operating_memory"] = recorded["operating_memory"]
                payload = {"text": encode(data), "images": [image] if image else []}
                request_key = object_hash([payload, bool(call[0].get("korean_style"))])[:32]
                request = requests.setdefault(request_key, {"payload": payload, "korean_style": bool(call[0].get("korean_style")),
                                                            "rows": [r["row_id"] for r in job["rows"]], "sampled": []})
                request["sampled"].append(row_id)
                model = call[0]["model"]
                rows.append({"row_id": row_id, "stratum": key, "request": request_key, "recorded_decision": judgment["decision"],
                             "recorded_reasons": judgment.get("reasons", []), "recorded_call_id": judgment["call_id"],
                             "recorded_model": call[1].get("model") or (model[0] if model else None),
                             "recorded_effort": call[1].get("effort") or (model[1] if model else None),
                             "structural_errors": own["structural_errors"],
                             "label_passed": (own.get("label_check") or {}).get("passed", True)})
                taken += 1
    strata = {key: {"population": sizes[key], "quota": quota[key], "sampled": sum(r["stratum"] == key for r in rows)} for key in sizes}
    return {"rows": rows, "requests": requests, "strata": strata, "skipped": skipped}


def candidates(registry, spec):
    """[(model, effort)] from "name[:effort],..."; the default effort is the audit role's when the entry lists it."""
    pairs = []
    for item in [s.strip() for s in spec.split(",") if s.strip()]:
        name, _, effort = item.partition(":")
        entry = registry.models.get(name)
        if entry is None or entry.kind != "openai_compatible":
            raise SystemExit("compare_model_not_openai_compatible:" + name)
        if not effort:
            audit = registry.roles["audit"][1]
            effort = audit if audit in entry.efforts else (next(iter(entry.efforts)) if len(entry.efforts) == 1 else "")
        if effort not in entry.efforts:
            raise SystemExit("compare_effort_not_listed:%s:%s" % (name, effort or "(give name:effort)"))
        pairs.append((name, effort))
    return pairs


def identity_key(registry, model, effort):
    """What answers are cached under: the model's identity for this effort, not its registry name."""
    identity = {"model": model, "effort": effort, **registry.identity_of(model, [effort])}
    return object_hash(identity)[:16], identity


def run_model(registry, model, effort, requests, out, workers=None, sleep=None, retry_failures=False):
    """Send each request without a cached answer (and, with retry_failures, each one that failed); returns
    (sent, interruption or None)."""
    from .local_backend import LocalBackend, LocalNotDispatched
    view = registry.model_copy(update={"roles": {**registry.roles, "audit": (model, effort)}})
    entry = registry.entry(model)
    key, _ = identity_key(registry, model, effort)
    config = SimpleNamespace(writer_effort_policy="high", concurrency=workers or entry.concurrency or 8, _registry=view)
    backend = LocalBackend(config, out, **({"sleep": sleep} if sleep else {}))
    schema = model_schema(Audit)
    stop, lock, sent = threading.Event(), threading.Lock(), [0]
    interruption = {}

    def one(item):
        request_key, request = item
        answer, failure = Path(out) / "responses" / key / (request_key + ".json"), Path(out) / "failures" / key / (request_key + ".json")
        if answer.exists() or (failure.exists() and not retry_failures) or stop.is_set():
            return
        call_id = "compare-" + object_hash([key, request_key])[:24]
        try:
            receipt = backend.call("audit", request["payload"], schema, call_id,
                                   entry.timeout_seconds or model_registry.DEFAULT_TIMEOUT_SECONDS, request["korean_style"], effort=effort)
            save(answer, {"request": request_key, "receipt": receipt})
            failure.unlink(missing_ok=True)
        except ModelTurnFailure as exc:
            save(failure, {"request": request_key, "code": (exc.terminal.get("error") or {}).get("code"), "receipt": exc.receipt})
        except LocalNotDispatched as exc:
            stop.set()
            interruption.setdefault("reason", exc.pause()[1])
            interruption.setdefault("evidence", exc.evidence)
            return
        with lock:
            sent[0] += 1

    try:
        with ThreadPoolExecutor(max_workers=config.concurrency) as pool:
            list(pool.map(one, sorted(requests.items())))
    finally:
        backend.close()
    return sent[0], interruption or None


def cached(out, key, request_key):
    for folder, status in (("responses", "completed"), ("failures", "failed")):
        path = Path(out) / folder / key / (request_key + ".json")
        if path.exists():
            return {"status": status, **json.loads(path.read_text())}
    return None


def verdict(row, request, answer):
    """('pass'|'repair'|'exclude', None) after the production adjustments, or (None, failure kind)."""
    if answer is None:
        return None, "not_run"
    if answer["status"] != "completed":
        return None, "timeout" if answer.get("code") == "model_timeout" else "failed:" + str(answer.get("code"))
    try:
        assessments = Audit.model_validate_json(answer["receipt"]["output"] or "").assessments
    except ValidationError:
        return None, "schema"
    judged = [a.row_id for a in assessments]
    if len(judged) != len(request["rows"]) or set(judged) != set(request["rows"]):
        return None, "schema"  # production holds every row of a call that did not judge each row once
    decision = next(a.decision for a in assessments if a.row_id == row["row_id"])
    if (row["structural_errors"] or not row["label_passed"]) and decision == "pass":
        decision = "repair"
    if "unverified_tool_execution" in row["recorded_reasons"]:
        decision = "exclude"
    return decision, None


def summarize(sample, registry, model, effort, out):
    key, identity = identity_key(registry, model, effort)
    rows, requests, strata = sample["rows"], sample["requests"], sample["strata"]
    answers = {request_key: cached(out, key, request_key) for request_key in requests}
    judged = agree = 0
    failures, confusion, by_stratum, by_recorded = {}, {}, {}, {}
    latency, tokens = [], {"input": 0, "output": 0, "reasoning": 0}
    for answer in answers.values():
        receipt = (answer or {}).get("receipt") or {}
        if isinstance(receipt.get("elapsed_seconds"), (int, float)):
            latency.append(receipt["elapsed_seconds"])
        for name in tokens:
            tokens[name] += ((receipt.get("token_usage") or {}).get(name) or 0)
    for row in rows:
        decision, failure = verdict(row, requests[row["request"]], answers[row["request"]])
        matched = decision == row["recorded_decision"]
        cells = confusion.setdefault(row["recorded_decision"], {})
        cells[decision or "failed"] = cells.get(decision or "failed", 0) + 1
        if failure:
            failures[failure] = failures.get(failure, 0) + 1
        for groups, group_key in ((by_stratum, row["stratum"]), (by_recorded, "%s/%s" % (row["recorded_model"], row["recorded_effort"]))):
            group = groups.setdefault(group_key, {"sampled": 0, "judged": 0, "agree": 0})
            group["sampled"] += 1
            group["judged"] += decision is not None
            group["agree"] += matched
        judged += decision is not None
        agree += matched
    for groups in (by_stratum, by_recorded):
        for group in groups.values():
            group["agreement"] = round(group["agree"] / group["judged"], 4) if group["judged"] else None
    weighted = [(strata[name]["population"], value["agreement"]) for name, value in by_stratum.items() if value["agreement"] is not None]
    total = sum(weight for weight, _ in weighted)
    return {"model": model, "effort": effort, "identity_key": key, "identity": identity, "sampled": len(rows),
            "requests": len(requests), "judged": judged, "agree": agree,
            "agreement": round(agree / judged, 4) if judged else None,
            "agreement_counting_failures": round(agree / len(rows), 4) if rows else None,
            "population_weighted_agreement": round(sum(w * a for w, a in weighted) / total, 4) if total else None,
            "schema_failures": failures.get("schema", 0), "timeouts": failures.get("timeout", 0), "not_run": failures.get("not_run", 0),
            "other_failures": {k: v for k, v in failures.items() if k.startswith("failed:")},
            "confusion": confusion, "by_stratum": by_stratum, "by_recorded_model": by_recorded,
            "latency_seconds": {"calls": len(latency), "total": round(sum(latency), 1),
                                "mean": round(statistics.fmean(latency), 2) if latency else None,
                                "p50": round(statistics.median(latency), 2) if latency else None,
                                "p95": round(sorted(latency)[max(0, int(len(latency) * 0.95) - 1)], 2) if latency else None},
            "tokens": tokens}


def markdown(report):
    lines = ["# 검수 모델 비교", "", "원천: `%s`, 표본 %d행, 요청 %d개(시드 %s, 이미지 묶음 %d). 일치율은 판정을 얻은 행 기준이며, 가중 일치율은 층별 모집단 크기로 가중했다." % (
        report["source"], len(report["sample_ids"]), report["requests"], report["seed"], report["image_batch_size"]), "",
        "| 모델 | effort | 체크포인트(정밀도) | 판정/표본 | 일치율 | 가중 일치율 | 스키마 실패 | 시간 초과 | 기타 실패 | 미실행 | 평균 지연(초) | 입력/출력 토큰 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in report["models"]:
        lines.append("| %s | %s | %s(%s) | %d/%d | %s | %s | %d | %d | %d | %d | %s | %d/%d |" % (
            m["model"], m["effort"], m["identity"].get("checkpoint"), m["identity"].get("precision"), m["judged"], m["sampled"],
            m["agreement"], m["population_weighted_agreement"], m["schema_failures"], m["timeouts"], sum(m["other_failures"].values()),
            m["not_run"], m["latency_seconds"]["mean"], m["tokens"]["input"], m["tokens"]["output"]))
    for m in report["models"]:
        lines += ["", "## %s (%s)" % (m["model"], m["effort"]), "", "혼동 행렬(행: 기록된 판정, 열: 이 모델의 판정)", "",
                  "| 기록 \\ 모델 | pass | repair | exclude | failed |", "|---|---|---|---|---|"]
        for recorded in VERDICTS:
            cells = m["confusion"].get(recorded, {})
            lines.append("| %s | %s |" % (recorded, " | ".join(str(cells.get(k, 0)) for k in (*VERDICTS, "failed"))))
        for title, groups in (("층별 일치율", m["by_stratum"]), ("기록된 판정을 낸 모델별 일치율", m["by_recorded_model"])):
            lines += ["", title, "", "| 구분 | 표본 | 판정 | 일치율 |", "|---|---|---|---|"]
            lines += ["| %s | %d | %d | %s |" % (key, g["sampled"], g["judged"], g["agreement"]) for key, g in sorted(groups.items())]
    if report.get("interrupted"):
        lines += ["", "중단된 모델: " + ", ".join("%s(%s)" % (k, v["reason"]) for k, v in report["interrupted"].items())]
    return "\n".join(lines) + "\n"


def image_batch_size_of(config_path, given):
    if given is not None:
        return given
    if config_path:
        return int(json.loads(Path(config_path).read_text()).get("image_audit_batch_size") or 1)
    return 1


def compare(source, registry_path, models, n, seed, out, workers=None, sleep=None, image_batch_size=1, retry_failures=False):
    source, out = Path(source).resolve(), Path(out).resolve()
    if out.is_relative_to(source):
        raise SystemExit("compare_out_must_be_outside_the_source_run")
    if not (source / "inventory.sqlite").is_file() or not (source / "journal.sqlite").is_file():
        raise SystemExit("compare_source_is_not_a_run:" + str(source))
    registry = model_registry.load(registry_path)
    pairs = candidates(registry, models)
    out.mkdir(parents=True, exist_ok=True)
    sample_path = out / "sample.json"
    if sample_path.exists():
        sample = json.loads(sample_path.read_text())
        if (sample["source"], sample["seed"], sample["requested"], sample["image_batch_size"]) != (str(source), seed, n, image_batch_size):
            raise SystemExit("compare_out_holds_another_sample")
    else:
        sample = {"source": str(source), "seed": seed, "requested": n, "image_batch_size": image_batch_size,
                  **build_sample(source, n, seed, image_batch_size)}
        save(sample_path, sample)
    interrupted = {}
    for model, effort in pairs:
        _, stopped = run_model(registry, model, effort, sample["requests"], out, workers, sleep, retry_failures)
        if stopped:
            interrupted["%s/%s" % (model, effort)] = stopped
    report = {"source": str(source), "seed": seed, "image_batch_size": image_batch_size, "registry": str(registry_path),
              "sample_ids": [r["row_id"] for r in sample["rows"]], "requests": len(sample["requests"]),
              "strata": sample["strata"], "skipped": sample["skipped"], "interrupted": interrupted,
              "models": [summarize(sample, registry, model, effort, out) for model, effort in pairs]}
    save(out / "report.json", report)
    (out / "report.md").write_text(markdown(report))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="같은 층화 표본으로 검수 모델 후보를 비교한다(원천 실행은 읽기만 한다)")
    parser.add_argument("--source", required=True, help="검수 실행의 run 폴더(<BASE>/run)")
    parser.add_argument("--registry", required=True, help="모델 레지스트리 JSON의 절대 경로")
    parser.add_argument("--models", required=True, help="비교할 openai_compatible 모델 이름[:effort], 쉼표로 구분")
    parser.add_argument("--config", help="운영 config.json: image_audit_batch_size를 읽는다")
    parser.add_argument("--image-batch-size", type=int, help="같은 이미지의 행을 한 요청에 묶는 수(없으면 --config 값, 그것도 없으면 1)")
    parser.add_argument("--sample", type=int, default=400)
    parser.add_argument("--seed", default="klava-compare")
    parser.add_argument("--out", required=True, help="표본·응답 캐시·보고서를 둘 폴더(원천 실행 밖)")
    parser.add_argument("--workers", type=int, help="모델마다의 동시 호출 수(없으면 레지스트리 concurrency)")
    parser.add_argument("--retry-failures", action="store_true", help="실패로 캐시된 요청도 다시 보낸다")
    args = parser.parse_args(argv)
    report = compare(args.source, args.registry, args.models, args.sample, args.seed, args.out, args.workers,
                     image_batch_size=image_batch_size_of(args.config, args.image_batch_size), retry_failures=args.retry_failures)
    print(json.dumps({"report": str(Path(args.out) / "report.md"), "interrupted": report["interrupted"],
                      "agreement": {"%s/%s" % (m["model"], m["effort"]): m["agreement"] for m in report["models"]}},
                     ensure_ascii=False, indent=2))
    return 2 if report["interrupted"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
