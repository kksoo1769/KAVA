"""Start a synthesis-only run from an audit run's indexed corpus (no model calls).

The copy keeps the corpus index (manifests, image hashes, evaluation families) and the
partial audit judgments for diagnosis. Original results, allocation, requeue state and
candidates are cleared: the synthesis run exports only what it synthesizes, and the
audit run keeps ownership of every original row.
"""
from __future__ import annotations

import fcntl
from pathlib import Path

from .corpus import Corpus
from .data import save
from .migration import backup


def prepare_synthesis(config, work, source_work):
    if config.execution_mode != "full" or not config.synthesis_only:
        raise ValueError("prepare-synthesis requires execution_mode=full and synthesis_only=true")
    work, source_work = Path(work).resolve(), Path(source_work).resolve()
    if work == source_work or work.exists():
        raise ValueError("synthesis_requires_new_empty_work_path")
    if work.is_relative_to(Path(config.repo_root).resolve()) or work.is_relative_to(Path(config.data_root).resolve()):
        raise ValueError("synthesis_work_must_be_separate")
    source = source_work / "inventory.sqlite"
    if not source.is_file():
        raise ValueError("source_inventory_missing")
    # The copied index (evaluation families, duplicates) is only valid for the same corpus scope.
    import json
    import sqlite3
    with sqlite3.connect("file:" + str(source_work / "journal.sqlite") + "?mode=ro", uri=True) as db:
        bound = json.loads(db.execute("SELECT value FROM meta WHERE key='binding'").fetchone()[0])["config"]
    current = config.model_dump()
    if bound.get("synthesis_only") or bound.get("execution_mode") != "full":
        # The diagnosis reads the source's own audit judgments; a synthesis-only run only holds a copy.
        raise ValueError("synthesis_source_must_be_a_full_audit_run")
    # representative_policy must match too: the copied audit queue is checked against it when the run starts.
    for key in ("manifests", "data_root", "image_families", "representative_policy"):
        if bound.get(key) != current.get(key):
            raise ValueError("synthesis_scope_differs_from_source:" + key)
    # A running audit writer must not be snapshotted mid-batch.
    prepared, corpus = False, None
    try:
        with (source_work / "run.lock").open("r") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            work.mkdir(parents=True)
            # SQLite page-level backup straight onto the shared NFS volume fails with transient
            # "disk I/O error"; back up to local disk, then copy the finished file sequentially.
            import shutil
            import tempfile
            with tempfile.TemporaryDirectory(prefix="klava-synthesis-copy-") as local:
                backup(source, Path(local) / "inventory.sqlite")
                shutil.copyfile(Path(local) / "inventory.sqlite", work / "inventory.sqlite")
        corpus = Corpus(config, work)
        if not corpus.meta("index_complete", False):
            raise ValueError("source_index_incomplete")
        corpus.verify_manifests()
        originals = corpus.db.execute("SELECT COUNT(*) FROM results WHERE is_new=0").fetchone()[0]
        with corpus.db:
            corpus.db.execute("DELETE FROM results")  # originals stay with the audit run; earlier synthesis is not ours
            corpus.db.execute("DROP TABLE IF EXISTS synthesis_choices")
            corpus.db.execute("DROP TABLE IF EXISTS used_images")
            corpus.db.execute("DELETE FROM allocation")
            corpus.db.execute("DELETE FROM retry_queue")
            corpus.db.execute("DELETE FROM candidates")
            corpus.db.execute("DROP TABLE IF EXISTS candidate_families")
            corpus.db.execute("DROP TABLE IF EXISTS candidate_order")
            corpus.set_meta("candidate_order", False)
        corpus.reset_loops()  # supervisor/retrospective history belongs to the source run
        corpus.set_meta("candidates_complete", False)
        corpus.set_meta("candidate_roots", None)
        corpus.set_meta("synthesis_base", str(source_work))
        corpus.db.commit()
        judged = corpus.db.execute("SELECT COUNT(*) FROM judgments").fetchone()[0]
        prepared = True
    finally:
        if corpus is not None:
            corpus.close()
        if not prepared and work.exists():
            import shutil
            shutil.rmtree(work, ignore_errors=True)  # created above by this call; NFS may keep .nfs* briefly
    from .approvals import registry_path
    from .lineage import runs
    recorded = next((r for r in runs(registry_path(config, work, True)) if r["work"] == str(source_work)), None)
    result = {"status": "prepared", "work": str(work), "synthesis_base": str(source_work),
              "source_representative_policy": bound.get("representative_policy"),
              # active: the audit continues after this snapshot; superseded: a newer audit run holds later judgments.
              "source_audit_run_state": recorded["state"] if recorded else "unrecorded",
              "copied_judgments_for_diagnosis": judged, "original_results_left_with_audit_run": originals,
              "model_calls": 0}
    save(work / "synthesis-base.json", result)
    return result
