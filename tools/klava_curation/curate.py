"""Training copies with the audit applied: held rows are left out, and the copies are rebuilt every cycle.

The original manifests stay as they are (a running audit accepts only appended lines). Each cycle builds a new version
of the training copies:
- an original row the audit approved is replaced by its final row, after the export's own checks (box frame, label,
  images, independent approval, review independence, tool receipts); a row failing one stops the build by default;
- an original row the audit held or excluded, or left out of the allocation (evaluation overlap, a duplicate row), and
  a row the queue set aside as evaluation overlap before any audit, is dropped;
- a row the audit has not reached, and a synthesized row already appended to a manifest, is kept byte for byte;
- the stage files of the synthesis exports are appended: the exports of the current version (unchanged since it was
  built) plus the new ones, less the ones the user removes; a row twice among the exports or already in a manifest stops
  the build.

The audit run is only read: its index is copied (SQLite backup) and the allocation is computed on the copy. No model
call. Usage (from a code copy, with the audit run's config):
  python -m tools.klava_curation.curate --config <audit>/config.json --work <audit>/run --output <folder> \
      [--synthesis-export <export folder>]... [--remove-export <export folder>]... [--on-check-failure stop|drop]
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import time

from .contracts import Config
from .corpus import Corpus
from .data import digest, encode, evaluation_path, mark_box_frame, save
from .full import REASON_CODE, relocate_observations
from .tool_support import validate_row_receipts

CHUNK = 2000
RESERVED = {"provenance.jsonl", "summary.json", "observations"}
BOUND_KEYS = ("manifests", "data_root", "repo_root", "representative_policy", "stage_priority", "image_families",
              "tokenizer", "max_len", "vision_tokens", "label_python", "tool_receipt_roots",
              "supervision_window", "supervision_min_samples", "supervision_max_reject_rate")


def row_key(raw):
    """A row's identity for duplicate checks: its JSON in one canonical form (key order and spacing do not matter)."""
    try:
        canonical = json.dumps(json.loads(raw), sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    except ValueError:
        canonical = raw.strip()
    return hashlib.sha256(canonical).hexdigest()


def check_manifests_against_exports(config, export_rows):
    """Before any heavy work: no export row may already be a line of a training manifest."""
    for manifest in config.manifests:
        if manifest.split != "train" or not export_rows:
            continue
        with open(manifest.path, "rb") as stream:
            for line_number, raw in enumerate(stream, 1):
                if raw.strip() and row_key(raw) in export_rows:
                    raise ValueError("curate_export_already_in_a_manifest:%s (%s:%d)" % (export_rows[row_key(raw)],
                                                                                          manifest.path, line_number))


def backup(source, destination):
    with sqlite3.connect("file:" + str(source) + "?mode=ro", uri=True) as src, sqlite3.connect(destination) as dst:
        src.backup(dst)


def readable(path):
    for root, folders, files in os.walk(path):
        os.chmod(root, 0o755)
        for name in files:
            os.chmod(os.path.join(root, name), 0o644)


def build(config, work, output, exports=(), label_checker=None, scratch=None, on_check_failure="stop", allow_test_runs=False,
          remove=()):
    """Write a new version folder of training copies under `output` and point `output/current` at it."""
    work, output = Path(work).resolve(), Path(output).resolve()
    if on_check_failure not in ("stop", "drop"):
        raise ValueError("curate_on_check_failure_is_stop_or_drop")
    if not (work / "inventory.sqlite").is_file() or not (work / "journal.sqlite").is_file():
        raise ValueError("curate_needs_an_audit_run_folder:" + str(work))
    with sqlite3.connect("file:" + str(work / "journal.sqlite") + "?mode=ro", uri=True) as journal:
        row = journal.execute("SELECT value FROM meta WHERE key='binding'").fetchone()
    if not row:
        raise ValueError("curate_needs_a_bound_audit_run")
    binding = json.loads(row[0])
    if not binding.get("live") and not allow_test_runs:
        raise ValueError("curate_refuses_test_double_runs")
    if binding["config"].get("synthesis_only") or config.synthesis_only:
        raise ValueError("curate_reads_an_audit_run")
    dumped = config.model_dump(mode="json")
    differs = [k for k in BOUND_KEYS if json.dumps(binding["config"].get(k), sort_keys=True) != json.dumps(dumped.get(k), sort_keys=True)]
    if differs:
        raise ValueError("curate_config_differs_from_the_run_binding:" + ",".join(differs))
    output.mkdir(parents=True, exist_ok=True)
    inherited = {}
    if (output / "current" / "summary.json").exists():
        for entry in json.loads((output / "current" / "summary.json").read_text()).get("synthesis_exports", []):
            if "folder" not in entry:
                raise ValueError("curate_current_summary_from_an_older_builder")
            inherited[entry["folder"]] = entry["files"]
    removed = {str(Path(e).resolve()) for e in remove}
    if removed - set(inherited):
        raise ValueError("curate_removed_export_not_in_the_current_version:" + ",".join(sorted(removed - set(inherited))))
    new = [str(Path(e).resolve()) for e in exports]
    exports = [(folder, inherited.get(folder)) for folder in dict.fromkeys([*inherited, *new]) if folder not in removed]
    loaded, export_rows = read_exports(exports)  # checked before the long part of the build
    for export in loaded:
        for entry in export["files"]:
            if not any(m.split == "train" and m.stage == entry["stage"] for m in config.manifests):
                raise ValueError("curate_stage_without_manifest:%s" % entry["stage"])
    check_manifests_against_exports(config, export_rows)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    while (output / stamp).exists():  # two builds within one second get distinct folders
        stamp = time.strftime("%Y%m%d-%H%M%S") + "-%06d" % (time.time_ns() // 1000 % 1000000)
    final = output / stamp
    staging = Path(tempfile.mkdtemp(prefix=".curate-" + stamp + "-", dir=output))
    copy = Path(tempfile.mkdtemp(prefix="klava-curate-", dir=scratch))
    if label_checker is None:
        from .workers import LabelWorker
        label_checker = LabelWorker(config)
    try:
        backup(work / "inventory.sqlite", copy / "inventory.sqlite")
        corpus = Corpus(config, copy)
        try:
            if corpus.unfinished_loops() is not None:  # its supervisor sample may still hold approved rows
                raise ValueError("curate_waits_for_the_supervisor_sample_of_a_committed_batch")
            # The stop rule recomputed from the snapshot (a status file can be stale): an unanswered supervisor pause
            # means approvals are in question.
            from .corpus import SUPERVISION_WINDOW
            after = corpus.meta("supervision_ack_rowid", 0)
            recent = [d for (d,) in corpus.db.execute(SUPERVISION_WINDOW, (after, config.supervision_window))]
            if len(recent) >= config.supervision_min_samples and \
                    recent.count("reject") / len(recent) > config.supervision_max_reject_rate:
                raise ValueError("curate_waits_for_the_supervisor_pause_to_be_answered")
            corpus.verify_manifests()  # an append-only change is accepted; the appended lines are kept as they are
            indexed = {m["path"]: m for m in corpus.meta("summary")["manifests"]}
            allocation = corpus.allocate()
            decisions, reasons = audit_decisions(config, work, corpus, staging, final, label_checker, on_check_failure)
        finally:
            corpus.close()
        summary = write_copies(config, decisions, reasons, loaded, staging, indexed)
        summary.update(audit_run=str(work), allocation=allocation, built_at=stamp, on_check_failure=on_check_failure,
                       removed_exports=sorted(removed),
                       scope="originals with the audit applied (approved rows replaced; held, excluded, evaluation-overlap "
                             "and duplicate rows dropped; unaudited and appended rows kept), then the synthesis exports")
        save(staging / "summary.json", summary)
        readable(staging)
        staging.rename(final)
        temporary = output / (".current-" + stamp)
        temporary.symlink_to(final.name)
        os.replace(temporary, output / "current")
        return {**summary, "folder": str(final)}
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(copy, ignore_errors=True)
        if hasattr(label_checker, "close"):
            label_checker.close()


# A hold that records no quality judgment: the audit call failed, or a combined audit response did not judge the row
# (such a row keeps its original until it is judged again). A row the audit did judge (a repair or think whose draft
# call failed afterwards) is dropped: the audit found its original wanting.
INFRA_HOLDS = {"audit_unavailable", "audit_did_not_judge_each_row_once", "model_call_failed", "model_turn_failed",
               "unverified_candidate_cannot_be_approved"}


def infrastructure_hold(record):
    """The infrastructure codes of a held result whose reasons are those codes only (a set-aside wrapper aside)."""
    texts = [str(r) for r in record.get("reasons") or []]
    if record.get("supervision") or not texts or not all(REASON_CODE.match(r) for r in texts):
        return None
    codes = [r.split(":", 1)[0] for r in texts]
    infra = sorted(set(codes) & INFRA_HOLDS)
    return infra if infra and set(codes) <= INFRA_HOLDS | {"excluded_or_evaluation_overlap"} else None


def held_reason(record):
    """The first reason code of a held result (a reviewer's sentence otherwise)."""
    texts = [str(r) for r in record.get("reasons") or []]
    return next((r for r in texts if REASON_CODE.match(r)), texts[0][:200] if texts else "quality_hold")


def audit_decisions(config, work, corpus, staging, final, label_checker, on_check_failure):
    """{(manifest, line): decision} for every original row the audit decided or set aside:
    ("replace", stage, row, original sha, result id) | ("keep", original sha, result id) | ("drop", reason, original sha, id)."""
    decisions, reasons = {}, Counter()
    for manifest, line, reason in corpus.db.execute(
            "SELECT r.manifest,r.line,d.reason FROM dispositions d JOIN corpus_rows r ON r.ordinal=d.ordinal"):
        if reason != "evaluation_overlap":
            raise ValueError("curate_disposition_without_a_rule:" + str(reason))
        decisions[(str(manifest), int(line))] = ("drop", "evaluation_overlap_before_audit", None, None)
    cursor = corpus.db.execute("SELECT r.id,r.payload,a.approved,a.reason FROM results r JOIN allocation a ON a.id=r.id "
                               "WHERE r.is_new=0 ORDER BY r.id")
    while True:
        block = cursor.fetchmany(CHUNK)
        if not block:
            break
        pending = []
        for identity, payload, approved, reason in block:
            record = json.loads(payload)
            sources = record["job"].get("sources") or []
            if len(sources) != 1:
                raise ValueError("curate_result_without_one_source:" + identity)
            source = sources[0]
            key = (str(source["manifest"]), int(source["line"]))
            if key in decisions:
                raise ValueError("curate_row_decided_twice:%s:%d" % key)
            if not approved:
                infra = infrastructure_hold(record) if reason not in ("evaluation_overlap", "global_duplicate_row") else None
                judgment = corpus.db.execute("SELECT payload FROM judgments WHERE id=?", (source.get("row_id"),)).fetchone()
                if infra and (judgment is None or json.loads(judgment[0]).get("audit_completed") is False) \
                        and not (source.get("evaluation_overlap") or evaluation_path(source.get("image"))
                                  or corpus.evaluation_overlap(source.get("image"), source.get("image_sha256"),
                                                               source.get("family"))):
                    decisions[key] = ("keep", source.get("row_sha256"), identity, "infra_held:" + infra[0])
                    continue
                detail = reason if reason in ("evaluation_overlap", "global_duplicate_row") else "held:" + held_reason(record)
                decisions[key] = ("drop", detail, source.get("row_sha256"), identity)
                continue
            row, excluded = mark_box_frame(record)
            original = (source.get("row") or {}).get("image")
            if isinstance(row.get("image"), str) and isinstance(original, str) and original != row["image"] \
                    and Path(original).is_absolute() and Path(original).is_file() \
                    and (Path(original).resolve() == Path(record["job"]["image"]).resolve()
                         or digest(original) == record["job"]["image_sha256"]):
                row = {**row, "image": original}  # 5(A): the copy names the original's own path of the same file
            if excluded:
                decisions[key] = ("drop", excluded, source.get("row_sha256"), identity)
                continue
            pending.append((identity, key, source, {**record, "row": row}))
        checks = label_checker([{"row": r["row"], "stage": r["stage"], "require_think": r["job"].get("require_think", False)}
                                for _, _, _, r in pending]) if pending else []
        for (identity, key, source, record), check in zip(pending, checks, strict=True):
            job = record["job"]
            problem = None
            if not check["passed"]:
                problem = "label_check_failed"
            elif job.get("image") and digest(job["image"]) != job["image_sha256"]:
                problem = "image_changed"
            elif any(digest(e["image"]) != e["image_sha256"] for e in job.get("extra_images", [])):
                problem = "image_changed"
            elif job["operation"] != "unchanged" and (record.get("independent_review") or {}).get("decision") != "approve":
                problem = "independent_approval_missing"
            elif (record.get("draft") or {}).get("thread_id") and \
                    record["draft"]["thread_id"] == (record.get("independent_review") or {}).get("thread_id"):
                problem = "review_is_not_independent"
            else:
                roots = [str(work / "batches"), str(work / "tool-executions"), *config.tool_receipt_roots,
                         *record.get("approval_reuse", {}).get("receipt_roots", []),
                         *(record.get("independent_review") or {}).get("approval_reuse", {}).get("receipt_roots", [])]
                try:
                    validate_row_receipts(config.repo_root, record["row"], roots, job.get("image_sha256"))
                except (ValueError, OSError, KeyError, TypeError):
                    problem = "unverified_tool_execution"
            if problem and on_check_failure == "stop":
                raise ValueError("curate_check_failed:%s:%s" % (problem, identity))
            if problem:
                decisions[key] = ("drop", "check:" + problem, source.get("row_sha256"), identity)
            elif job["operation"] == "unchanged":
                if record["row"] != source.get("row"):
                    raise ValueError("curate_unchanged_row_differs:" + identity)
                decisions[key] = ("keep", source.get("row_sha256"), identity)
            else:
                if record["stage"] != source.get("stage"):
                    raise ValueError("curate_stage_changed:" + identity)
                row = relocate_observations(record["row"], staging / "observations", final / "observations")
                decisions[key] = ("replace", record["stage"], row, source.get("row_sha256"), identity)
    for decision in decisions.values():
        if decision[0] == "keep" and len(decision) > 3:
            reasons["keep:" + decision[3]] += 1
            continue
        if decision[0] != "drop":
            reasons[decision[0]] += 1
            continue
        detail = str(decision[1])
        if detail.startswith("held:"):  # a reviewer's sentence is not a category
            detail = "held:" + (detail[5:] if REASON_CODE.match(detail[5:]) else "review")
        reasons["drop:" + detail] += 1
    return decisions, reasons


def read_exports(exports):
    """The stage rows of each export, checked: an inherited export must match what the current version recorded; a new
    one needs its provenance.json and a stage file, each matching the sha it records; no row may appear twice."""
    loaded, digests = [], {}
    for folder, previous in exports:
        folder = Path(folder)
        if previous is None and not (folder / "provenance.json").is_file():
            raise ValueError("curate_export_without_provenance:" + str(folder))
        recorded = json.loads((folder / "provenance.json").read_text()).get("sha256", {}) if (folder / "provenance.json").is_file() else {}
        files = []
        for stage in (1, 2):
            path = folder / f"stage{stage}.jsonl"
            if not path.is_file() or not path.stat().st_size:
                continue
            if previous is None and not recorded.get(path.name):
                raise ValueError("curate_export_file_without_recorded_sha:" + str(path))
            if recorded.get(path.name) and digest(path) != recorded[path.name]:
                raise ValueError("curate_export_changed:" + str(path))
            with path.open("rb") as stream:
                rows = [raw if raw.endswith(b"\n") else raw + b"\n" for raw in stream if raw.strip()]
            for raw in rows:
                key = row_key(raw)
                if key in digests:
                    raise ValueError("curate_row_twice_among_exports:%s:%s" % (digests[key], path))
                digests[key] = str(path)
                try:
                    value = json.loads(raw)
                except ValueError:
                    raise ValueError("curate_export_row_not_json:" + str(path)) from None
                if not isinstance(value, dict):
                    raise ValueError("curate_export_row_not_an_object:" + str(path))
                for turn in value.get("conversations") or []:
                    if isinstance(turn, dict) and turn.get("image") and not Path(turn["image"]).is_file():
                        raise ValueError("curate_export_observation_missing:%s:%s" % (path, turn["image"]))
            files.append({"path": str(path), "stage": stage, "rows": len(rows), "sha256": digest(path), "lines": rows})
        if not files:
            raise ValueError("curate_export_without_stage_rows:" + str(folder))
        if previous is not None and [(f["path"], f["rows"], f["sha256"]) for f in files] != \
                [(f["path"], f["rows"], f["sha256"]) for f in previous]:
            raise ValueError("curate_inherited_export_changed:" + str(folder))
        loaded.append({"folder": str(folder), "files": files})
    return loaded, digests


def write_copies(config, decisions, reasons, loaded, staging, indexed):
    """Stream every training manifest once (checking its indexed part against the index), write the stage files and a
    line-level provenance of what changed, then append the synthesis exports (checked by read_exports)."""
    names = {}
    for manifest in config.manifests:
        if manifest.split == "train":
            name = Path(manifest.path).name
            if name in RESERVED or (manifest.stage not in names and name in names.values()):
                raise ValueError("curate_output_name_collision:" + name)
            names.setdefault(manifest.stage, name)
    export_rows = {row_key(raw): entry["path"] for export in loaded for entry in export["files"] for raw in entry["lines"]}
    handles = {stage: (staging / name).open("wb") for stage, name in names.items()}
    counts, seen = Counter(), set()
    provenance = (staging / "provenance.jsonl").open("w", encoding="utf-8")
    inputs = {}
    try:
        for manifest in config.manifests:
            if manifest.split != "train":
                continue
            path = str(Path(manifest.path).resolve())
            recorded = indexed.get(path) or {}
            whole, prefix = hashlib.sha256(), hashlib.sha256()
            with open(path, "rb") as stream:
                for line_number, raw in enumerate(stream, 1):
                    whole.update(raw)
                    if line_number <= recorded.get("rows", 0):
                        prefix.update(raw)
                    if export_rows and raw.strip() and row_key(raw) in export_rows:  # the manifest changed after the early check
                        raise ValueError("curate_export_already_in_a_manifest:%s (%s:%d)" % (export_rows[row_key(raw)], path, line_number))
                    decision = decisions.get((path, line_number))
                    if decision is not None:
                        seen.add((path, line_number))
                        original = decision[{"replace": 3, "drop": 2, "keep": 1}[decision[0]]]
                        if original and hashlib.sha256(raw).hexdigest() != original:
                            raise ValueError("curate_original_row_changed:%s:%d" % (path, line_number))
                    if decision is None or decision[0] == "keep":
                        handles[manifest.stage].write(raw if raw.endswith(b"\n") else raw + b"\n")
                        if decision is not None and len(decision) > 3:  # held without a judgment: kept until judged
                            counts["kept_infrastructure_held"] += 1
                            provenance.write(encode({"manifest": path, "line": line_number, "action": "keep",
                                                     "reason": decision[3], "result_id": decision[2],
                                                     "original_row_sha256": decision[1]}) + "\n")
                            continue
                        counts["kept_unaudited" if decision is None else "kept_approved_unchanged"] += 1
                        continue
                    if decision[0] == "drop":
                        counts["dropped"] += 1
                        provenance.write(encode({"manifest": path, "line": line_number, "action": "drop", "reason": decision[1],
                                                 "result_id": decision[3], "original_row_sha256": decision[2]}) + "\n")
                        continue
                    _, stage, row, original_sha, identity = decision
                    if stage != manifest.stage:
                        raise ValueError("curate_stage_changed:%s:%d" % (path, line_number))
                    text = encode(row)
                    handles[stage].write(text.encode("utf-8") + b"\n")
                    counts["replaced"] += 1
                    provenance.write(encode({"manifest": path, "line": line_number, "action": "replace", "stage": stage,
                                             "result_id": identity, "original_row_sha256": original_sha,
                                             "row_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}) + "\n")
            if recorded and prefix.hexdigest() != recorded.get("sha256"):
                raise ValueError("curate_original_manifest_changed_during_build:" + path)
            inputs[path] = whole.hexdigest()
        missing = set(decisions) - seen
        if missing:
            raise ValueError("curate_decision_without_manifest_line:" + str(sorted(missing)[:3]))
        appended = []
        for export in loaded:
            for entry in export["files"]:
                handles[entry["stage"]].writelines(entry["lines"])
                counts["appended_synthesis"] += entry["rows"]
            appended.append({"folder": export["folder"], "files": [{k: v for k, v in f.items() if k != "lines"} for f in export["files"]]})
    finally:
        for handle in handles.values():
            handle.close()
        provenance.close()
    outputs = {}
    for name in names.values():
        with (staging / name).open("rb") as stream:
            outputs[name] = {"sha256": digest(staging / name), "rows": sum(1 for _ in stream)}
    return {"counts": dict(counts), "decisions": dict(reasons), "outputs": outputs, "inputs": inputs, "synthesis_exports": appended}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--synthesis-export", action="append", default=[])
    parser.add_argument("--remove-export", action="append", default=[], help="an export of the current version to leave out")
    parser.add_argument("--on-check-failure", choices=["stop", "drop"], default="stop")
    parser.add_argument("--scratch", default=None, help="local folder for the copied index (default: the system temp)")
    args = parser.parse_args(argv)
    config = Config.model_validate_json(Path(args.config).read_text())
    result = build(config, args.work, args.output, args.synthesis_export, scratch=args.scratch,
                   on_check_failure=args.on_check_failure, remove=args.remove_export)
    print(json.dumps({k: v for k, v in result.items() if k != "allocation"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
