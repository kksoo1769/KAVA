"""Disk-backed full-corpus inputs, judgments and global export allocation."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import re
from pathlib import Path
import sqlite3

from .data import digest, encode, evaluation_path, family, image_path, object_hash, save, structural
from .eval_index import FROM_FILE
from .journal import Paused


def appended_only(manifest):
    """A training manifest that only grew after indexing: its first `rows` lines still hash to the indexed sha256. The
    appended lines were never indexed, so this run neither audits nor exports them. An evaluation manifest must stay
    byte-identical: rows added there would escape the evaluation-overlap checks."""
    if manifest.get("split", "train") != "train" or not isinstance(manifest.get("rows"), int):
        return False
    sha, lines = hashlib.sha256(), 0
    with open(manifest["path"], "rb") as stream:
        for raw in stream:
            if lines == manifest["rows"]:
                break
            sha.update(raw)
            lines += 1
    return lines == manifest["rows"] and sha.hexdigest() == manifest["sha256"]


def approved_images(db):
    """Image hashes (primaries and companions) of approved synthesis results; their claims are kept."""
    kept = set()
    for sha, payload in db.execute("SELECT sha,payload FROM results WHERE is_new=1 AND status='approved'"):
        kept.add(sha)
        kept.update(e["image_sha256"] for e in json.loads(payload)["job"].get("extra_images", []))
    return kept


# Recent supervisor decisions for the stop rule. Records copied from earlier runs may hold a screening rejection that a
# confirming model could not check (`unconfirmed_rejection`); it held its row and still counts as a rejection here.
SUPERVISION_WINDOW = """SELECT CASE WHEN json_extract(payload,'$.unconfirmed_rejection') THEN 'reject' ELSE decision END
    FROM supervision WHERE rowid>? AND (decision!='unavailable' OR json_extract(payload,'$.unconfirmed_rejection'))
    ORDER BY rowid DESC LIMIT ?"""

# Row fields that name a row or its image rather than what is trained; the duplicate-row key leaves them out (the images
# enter the key by their bytes). Every repaired row gets its own "curated_<job id>" id, so with "id" in the key rows the
# audit rewrote to the same caption or turns were never caught. The stage-1 (caption) loader does not read "source"
# either, while repaired rows carry their own source; the stage-2 loader reads it to choose the box frame, so it stays
# in that key.
ROW_IDENTITY_FIELDS = frozenset({"image", "id", "image_id", "caption_idx"})
STAGE1_IDENTITY_FIELDS = ROW_IDENTITY_FIELDS | {"source"}


class Corpus:
    def __init__(self, config, work):
        self.config, self.work = config, Path(work)
        self.db = sqlite3.connect(self.work / "inventory.sqlite")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS corpus_meta(key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS images(path TEXT, family TEXT, split TEXT, stage INTEGER, n INTEGER,
                PRIMARY KEY(path,split,stage));
            CREATE INDEX IF NOT EXISTS family_idx ON images(family);
            CREATE INDEX IF NOT EXISTS images_split_idx ON images(split,path);
            CREATE TABLE IF NOT EXISTS assets(path TEXT PRIMARY KEY, family TEXT, sha TEXT, error TEXT);
            CREATE INDEX IF NOT EXISTS asset_sha_idx ON assets(sha);
            CREATE TABLE IF NOT EXISTS corpus_rows(ordinal INTEGER PRIMARY KEY, id TEXT UNIQUE,
                manifest TEXT, line INTEGER, stage INTEGER, payload TEXT, row_sha TEXT,
                image TEXT, family TEXT, errors TEXT);
            CREATE TABLE IF NOT EXISTS judgments(id TEXT PRIMARY KEY, payload TEXT, label_check TEXT);
            CREATE TABLE IF NOT EXISTS results(id TEXT PRIMARY KEY, payload TEXT, stage INTEGER,
                sha TEXT, family TEXT, status TEXT, is_new INTEGER);
            CREATE TABLE IF NOT EXISTS batches(id TEXT PRIMARY KEY, rows INTEGER);
            CREATE TABLE IF NOT EXISTS candidates(id TEXT PRIMARY KEY, payload TEXT);
            CREATE TABLE IF NOT EXISTS allocation(id TEXT PRIMARY KEY, approved INTEGER, reason TEXT);
            CREATE TABLE IF NOT EXISTS retry_queue(ordinal INTEGER PRIMARY KEY, mode TEXT NOT NULL,
                reason TEXT NOT NULL, assessment TEXT, requested TEXT NOT NULL, batch TEXT);
            -- Loops after each committed batch (insertion order = commit order; rows are never replaced).
            CREATE TABLE IF NOT EXISTS batch_log(batch TEXT PRIMARY KEY, kind TEXT NOT NULL, committed_at REAL NOT NULL,
                stats TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS supervision(result_id TEXT PRIMARY KEY, batch TEXT NOT NULL, operation TEXT,
                decision TEXT NOT NULL, severity TEXT, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS tuning(batch TEXT PRIMARY KEY, payload TEXT NOT NULL);
            -- Written in the commit transaction of each batch: what the loops node needs, and the graph state the
            -- chunk node returned, so a crash between commit and checkpoint finishes this batch's loops first.
            CREATE TABLE IF NOT EXISTS pending_loops(batch TEXT PRIMARY KEY, record TEXT NOT NULL);
        """)

    def meta(self, key, default=None):
        row = self.db.execute("SELECT value FROM corpus_meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_meta(self, key, value):
        self.db.execute("INSERT OR REPLACE INTO corpus_meta VALUES(?,?)", (key, encode(value)))

    def verify_manifests(self):
        appended = []
        for manifest in self.meta("summary", {}).get("manifests", []):
            current = digest(manifest["path"])
            if current == manifest["sha256"]:
                continue
            if not appended_only(manifest):
                raise Paused("runtime_error", "original_manifest_changed")
            appended.append({"path": manifest["path"], "indexed_rows": manifest["rows"],
                             "indexed_sha256": manifest["sha256"], "current_sha256": current})
        for path, expected in self.db.execute("SELECT DISTINCT a.path,a.sha FROM assets a JOIN images i ON a.path=i.path WHERE i.split='evaluation'"):
            try:
                actual = digest(path)
            except OSError:
                actual = None
            if actual != expected:
                raise Paused("runtime_error", "registered_evaluation_image_changed:" + path)
        if appended:
            self.record_appended(appended)

    def record_appended(self, appended):
        """History of each grown manifest state this run accepted, once (status shows the file); the run ignores the new
        lines. Only an observation: an unreadable record is set aside and a failed write is skipped, never a stop."""
        import time
        path = self.work / "manifest-appended.json"
        try:
            try:
                seen = json.loads(path.read_text()) if path.exists() else []
                if not isinstance(seen, list):
                    raise TypeError("record_not_a_list")
                known = {(e["path"], e["current_sha256"]) for e in seen}
            except (ValueError, TypeError, KeyError):
                path.replace(path.with_name(path.name + ".corrupt-%d" % time.time()))
                seen, known = [], set()
            new = [e for e in appended if (e["path"], e["current_sha256"]) not in known]
            for entry in new:
                with open(entry["path"], "rb") as stream:
                    entry.update(current_rows=sum(1 for _ in stream), seen_at=time.time())
            if new:
                save(path, seen + new)
        except OSError:
            pass

    def index(self):
        if self.meta("index_complete", False):
            self.verify_manifests()
            return self.meta("summary")
        # Interrupted preparation has no inference effects and is rebuilt locally.
        with self.db:
            for name in ("images", "assets", "corpus_rows"):
                self.db.execute("DELETE FROM " + name)
        summaries, ordinal = [], 0
        for manifest in self.config.manifests:
            path = Path(manifest.path).resolve(strict=True)
            sha, counts, sources = hashlib.sha256(), Counter(), Counter()
            with path.open("rb") as stream:
                for line_number, raw in enumerate(stream, 1):
                    sha.update(raw)
                    counts["rows"] += 1
                    errors = []
                    try:
                        row = json.loads(raw)
                        if not isinstance(row, dict):
                            raise TypeError("record_not_object")
                    except (ValueError, TypeError):
                        if manifest.split == "evaluation":
                            raise ValueError("invalid_evaluation_record:" + str(path) + ":" + str(line_number))
                        row, errors = {"invalid_record": raw.decode("utf-8", errors="replace")}, ["invalid_json_record"]
                    try:
                        image = image_path(row, path)
                    except (ValueError, TypeError, OSError):
                        image = None
                        errors.append("invalid_image_reference")
                    errors += structural(row, manifest.stage)
                    turns = row.get("conversations")
                    turns = turns if isinstance(turns, list) else []
                    if row.get("tools") or row.get("tool_calls") or any(
                        isinstance(t, dict) and t.get("tool_calls") for t in turns
                    ):
                        errors.append("structured_tools_unsupported")
                    counts["structural_errors"] += bool(errors)
                    counts["image_rows" if image else "text_rows"] += 1
                    counts["think_rows"] += any(isinstance(t, dict) and t.get("think") for t in turns)
                    sources[str(row.get("source", "unspecified"))] += 1
                    fam = family(image, self.config.image_families) if image else None
                    if image:
                        self.db.execute("INSERT INTO images VALUES(?,?,?,?,1) ON CONFLICT(path,split,stage) DO UPDATE SET n=n+1",
                                        (image, fam, manifest.split, manifest.stage))
                        self.db.execute("INSERT OR IGNORE INTO assets VALUES(?,?,NULL,NULL)", (image, fam))
                    if manifest.split == "train":
                        ordinal += 1
                        identity = object_hash([str(path), line_number, raw.hex()])[:24]
                        self.db.execute("INSERT INTO corpus_rows VALUES(?,?,?,?,?,?,?,?,?,?)",
                            (ordinal, identity, str(path), line_number, manifest.stage, encode(row),
                             hashlib.sha256(raw).hexdigest(), image, fam, encode(sorted(set(errors)))))
                    if line_number % 10000 == 0:
                        self.db.commit()
            summaries.append({**manifest.model_dump(), "path": str(path), "sha256": sha.hexdigest(),
                              **counts, "sources": dict(sources)})
            self.db.commit()
        # Hash every distinct registered path, including evaluation mirrors.
        from PIL import Image
        cursor = self.db.execute("SELECT path FROM assets ORDER BY path")
        for (path,) in cursor:
            sha, error = None, None
            try:
                sha = digest(path)
                with Image.open(path) as img:
                    img.verify()
            except (OSError, ValueError):
                error = "image_unreadable"
            self.db.execute("UPDATE assets SET sha=?,error=? WHERE path=?", (sha, error, path))
        summary = {"manifests": summaries, "original_rows": ordinal,
            "scope": "all configured training rows; registered image paths hashed; semantic audit pending",
            "unique_image_paths": self.db.execute("SELECT COUNT(DISTINCT path) FROM images WHERE split='train'").fetchone()[0],
            "unique_image_hashes": self.db.execute("SELECT COUNT(DISTINCT sha) FROM assets WHERE sha IS NOT NULL").fetchone()[0],
            "unreadable_images": self.db.execute("SELECT COUNT(*) FROM assets WHERE error IS NOT NULL").fetchone()[0],
            "evaluation_scope": "registered evaluation paths, readable image hashes and declared/known families only",
            "batch_size": self.config.batch_size}
        self.set_meta("summary", summary)
        self.set_meta("index_complete", True)
        self.db.commit()
        return summary

    def evaluation_overlap(self, image, sha, fam, dhash=FROM_FILE):
        selection = self.config.full_selection
        splits = bool(selection and selection.include_split_folders and self.config.synthesis_only)
        # With include_split_folders, dataset val/test folders are training material; candidates were already
        # checked against the benchmark index, so only an explicit /evaluation/ folder counts by path.
        if evaluation_path(image) and not (splits and not re.search(r"/evaluation(?:/|$)", str(image), re.I)):
            return True
        if image and self.config.evaluation_index and self.config.synthesis_only:
            # Re-checked at allocation, so a rebuilt benchmark index also covers already-collected candidates.
            if getattr(self, "_benchmark", None) is None:
                from .eval_index import EvalIndex
                self._benchmark = EvalIndex(self.config.evaluation_index)
            if self._benchmark.matches(image, sha, dhash):
                return True
        # Three indexed lookups (path, family, byte hash) instead of one OR scan over every evaluation image.
        # '+split' keeps SQLite on the path/family/sha indexes instead of the split index.
        return bool(image and self.db.execute("""SELECT 1 FROM images WHERE path=? AND split='evaluation'
            UNION ALL SELECT 1 FROM images WHERE family=? AND +split='evaluation'
            UNION ALL SELECT 1 FROM assets a JOIN images i ON i.path=a.path WHERE a.sha=? AND +i.split='evaluation'
            LIMIT 1""", (image, fam, sha)).fetchone())

    def select(self):
        from .selection import select_representatives
        return select_representatives(self)

    def reselect(self):
        """Rebuild the audit queue under the configured policy (an imported k=1 history continues as all rows)."""
        with self.db:
            self.db.execute("DELETE FROM corpus_meta WHERE key IN ('selection_complete','selection_contract','selection_summary')")
        summary = self.select()
        with self.db:
            self.set_meta("summary", {**self.meta("summary"), **summary})
        return summary

    def unfinished_loops(self):
        """A committed batch whose loops never ran (the process died before the chunk checkpoint)."""
        row = self.db.execute("""SELECT record FROM pending_loops p WHERE NOT EXISTS
            (SELECT 1 FROM batch_log b WHERE b.batch=p.batch) ORDER BY rowid LIMIT 1""").fetchone()
        return json.loads(row[0]) if row else None

    def reset_loops(self):
        """A copied index starts its own supervisor, retrospective and improvement history."""
        with self.db:
            for table in ("batch_log", "supervision", "tuning", "pending_loops"):
                self.db.execute("DELETE FROM " + table)
            self.db.execute("DELETE FROM corpus_meta WHERE key IN ('supervision_ack_rowid','tuning','retrospective_acks','improvement',"
                            "'recipe_plan')")

    def requeue_unreviewed(self, row_ids, reason):
        """Send rows whose audit never produced a judgment back for a fresh audit (the requeue-failed path)."""
        import time
        requested = time.strftime("%Y-%m-%dT%H:%M:%S")
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO retry_queue SELECT ordinal,'reaudit',?,NULL,?,NULL FROM corpus_rows WHERE id=?",
                                [(reason, requested, r) for r in row_ids])
        return len(row_ids)

    def batch_results(self, identity):
        """Committed results of one batch (ids are '<batch>:<job>'; ';' sorts right after ':')."""
        return self.db.execute("SELECT id,payload,status FROM results WHERE id>=? AND id<? ORDER BY id",
                               (identity + ":", identity + ";")).fetchall()

    def supervision_stats(self, window):
        """Supervisor results since the last user acknowledgement; the stop rule reads the recent window."""
        after = self.meta("supervision_ack_rowid", 0)
        recent = [d for (d,) in self.db.execute(SUPERVISION_WINDOW, (after, window))]
        totals = dict(self.db.execute("SELECT decision,COUNT(*) FROM supervision GROUP BY decision"))
        severities = dict(self.db.execute("SELECT severity,COUNT(*) FROM supervision WHERE decision='reject' GROUP BY severity"))
        # Screening rejections of earlier runs and what their confirming model decided about them.
        screened = dict(self.db.execute("""SELECT decision,COUNT(*) FROM supervision
            WHERE json_extract(payload,'$.screening.decision')='reject' GROUP BY decision"""))
        return {"sampled": sum(totals.values()), "approved": totals.get("approve", 0), "rejected": totals.get("reject", 0),
                "unavailable": totals.get("unavailable", 0), "rejected_by_severity": severities,
                "screening_rejected": sum(screened.values()), "screening_overturned": screened.get("approve", 0),
                "screening_unconfirmed": screened.get("unavailable", 0),
                "window_samples": len(recent), "window_rejected": recent.count("reject"),
                "window_reject_rate": round(recent.count("reject") / len(recent), 4) if recent else None,
                "acknowledged_after_rowid": after}

    def queue_size(self):
        return self.db.execute("SELECT COUNT(*) FROM audit_queue").fetchone()[0]

    def retry_pending(self):
        return self.db.execute("SELECT COUNT(*) FROM retry_queue WHERE batch IS NULL").fetchone()[0]

    def retry_rows(self, limit):
        """Explicitly requeued representatives, before the main cursor advances."""
        query = ("SELECT r.*,a.sha,a.error,q.seq FROM retry_queue t JOIN audit_queue q ON q.ordinal=t.ordinal "
                 "JOIN corpus_rows r ON r.ordinal=t.ordinal LEFT JOIN assets a ON a.path=r.image "
                 "WHERE t.batch IS NULL ORDER BY t.ordinal LIMIT ?")
        rows = self.rows(None, None, query=(query, (limit,)))
        requests = {o: (m, a, r, why) for o, m, a, r, why in self.db.execute(
            "SELECT ordinal,mode,assessment,requested,reason FROM retry_queue WHERE batch IS NULL")}
        for row in rows:
            mode, assessment, requested, reason = requests[row["ordinal"]]
            row["requeue"] = mode
            row["requeue_requested"] = requested
            row["requeue_reason"] = reason
            if assessment:
                row["requeue_assessment"] = json.loads(assessment)
        return rows

    def rows(self, offset, limit, selected=False, query=None):
        manifests = {m["path"]: m["sha256"] for m in self.meta("summary")["manifests"]}
        rows = []
        query, parameters = query or ((
                 "SELECT r.*,a.sha,a.error,q.seq FROM audit_queue q JOIN corpus_rows r ON r.ordinal=q.ordinal "
                 "LEFT JOIN assets a ON a.path=r.image WHERE q.seq>? ORDER BY q.seq LIMIT ?") if selected else (
                 "SELECT r.*,a.sha,a.error,r.ordinal FROM corpus_rows r LEFT JOIN assets a ON a.path=r.image "
                 "WHERE r.ordinal>? ORDER BY r.ordinal LIMIT ?"), (offset, limit))
        for ordinal, identity, manifest, line, stage, payload, row_sha, image, fam, errors, sha, error, seq in self.db.execute(query, parameters):
            errors = json.loads(errors)
            if error:
                errors.append(error)
            row = json.loads(payload)
            if "structured_tools_unsupported" in errors:
                from .tool_support import validate_row_receipts
                try:
                    registry = getattr(self, "approvals", None)
                    prior = registry.get(registry.row_key(row, stage, sha)) if registry else None
                    roots = [*self.config.tool_receipt_roots, *(prior or {}).get("receipt_roots", [])]
                    validate_row_receipts(self.config.repo_root, row, roots, sha)
                    errors.remove("structured_tools_unsupported")
                except (ValueError, OSError, KeyError, TypeError):
                    pass
            rows.append({"ordinal": ordinal, "queue_seq": seq, "row_id": identity, "manifest": manifest, "line": line,
                "manifest_sha256": manifests[manifest], "row_sha256": row_sha, "stage": stage,
                "split": "train", "row": row, "image": image, "family": fam,
                "image_sha256": sha if not error else None, "structural_errors": errors,
                "evaluation_overlap": self.evaluation_overlap(image, sha, fam)})
        return rows

    def commit_batch(self, identity, state, loop=None):
        rows = state["inventory"]["rows"]
        if set(state["audits"]) != {r["row_id"] for r in rows}:
            raise Paused("runtime_error", "full_batch_judgment_incomplete")
        with self.db:
            if loop is not None:
                self.db.execute("INSERT OR REPLACE INTO pending_loops VALUES(?,?)", (identity, encode(loop)))
            if any(row.get("requeue") for row in rows):
                self.supersede_held_results(identity, {r["row_id"] for r in rows},
                    {r["row_id"] for r in rows if str(r.get("requeue_reason") or "").startswith("approved:")})
            for row in rows:
                self.db.execute("INSERT OR REPLACE INTO judgments VALUES(?,?,?)",
                    (row["row_id"], encode(state["audits"][row["row_id"]]), encode(row["label_check"])))
            self.commit_outcomes(identity, state["outcomes"])
            self.db.executemany("UPDATE retry_queue SET batch=? WHERE ordinal=? AND batch IS NULL",
                ((identity, r["ordinal"]) for r in rows if r.get("requeue")))
            from .selection import promote_fallbacks
            promote_fallbacks(self, rows, state["outcomes"], state["audits"])
            self.db.execute("INSERT OR REPLACE INTO batches VALUES(?,?)", (identity, len(rows)))

    def supersede_held_results(self, identity, row_ids, approved_row_ids=frozenset()):
        """A re-run replaces earlier non-approved outcomes of the same rows, and earlier approvals only for rows the user
        requeued because that approval itself is invalid (approved_row_ids, e.g. an edited box)."""
        stale = []
        query = "SELECT id,payload,status FROM results" + ("" if approved_row_ids else " WHERE status!='approved'")
        for key, payload, status in self.db.execute(query):
            if key.startswith(identity + ":"):
                continue
            if status == "approved":
                job = json.loads(payload)["job"]
                sources = job.get("source_ids") or [s.get("row_id") for s in job.get("sources", [])]
                if approved_row_ids & set(sources):
                    stale.append((key,))
                continue
            job = json.loads(payload)["job"]
            sources = job.get("source_ids") or [s.get("row_id") for s in job.get("sources", [])]
            if row_ids & set(sources):
                stale.append((key,))
        self.db.executemany("DELETE FROM results WHERE id=?", stale)

    def commit_outcomes(self, identity, outcomes):
        for key, result in outcomes.items():
            job = result["job"]
            self.db.execute("INSERT OR REPLACE INTO results VALUES(?,?,?,?,?,?,?)",
                (identity + ":" + key, encode(result), result.get("stage", job.get("stage", 0)),
                 job.get("image_sha256"), job.get("family"), result["status"], int(job["new"])))

    def audit_summary(self):
        decisions, taxonomy, tokens, unreviewed = Counter(), {}, 0, 0
        for payload, labels in self.db.execute("SELECT payload,label_check FROM judgments"):
            judgment, labels = json.loads(payload), json.loads(labels)
            decisions[judgment["decision"]] += 1
            tokens += labels.get("supervised_tokens", 0)
            if judgment.get("audit_completed") is False:
                unreviewed += 1
                continue
            for key, value in judgment["taxonomy"].items():
                taxonomy.setdefault(key, Counter())[str(value)] += 1
        dispositions = dict(self.db.execute("SELECT reason,COUNT(*) FROM dispositions GROUP BY reason"))
        return {"scope": "representatives semantically audited; remaining rows deterministically disposed",
                "rows_judged": sum(decisions.values()), "decisions": dict(decisions),
                "deterministic_dispositions": dispositions,
                "rows_processed": sum(decisions.values()) + sum(dispositions.values()),
                "unreviewed_rows": unreviewed,
                "taxonomy": {k: dict(v.most_common(32)) for k, v in taxonomy.items()}, "original_supervised_tokens": tokens}

    def examples(self, limit=40):
        # Illustrations only: no representativeness or error-rate extrapolation.
        return self.rows(0, limit)

    def synthesis_tables(self):
        self.db.execute("CREATE TABLE IF NOT EXISTS synthesis_choices(source_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS used_images(sha TEXT PRIMARY KEY, role TEXT NOT NULL)")

    def synthesis_choice(self, source_id):
        self.synthesis_tables()
        row = self.db.execute("SELECT payload FROM synthesis_choices WHERE source_id=?", (source_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def record_choice(self, candidate):
        """Persist the recipe/companion decision once, so a resumed batch rebuilds the same jobs."""
        with self.db:
            self.synthesis_tables()
            self.db.execute("INSERT OR IGNORE INTO synthesis_choices VALUES(?,?)", (candidate["source_id"], encode(candidate)))
            self.db.execute("INSERT OR IGNORE INTO used_images VALUES(?,?)", (candidate["image_sha256"], "primary"))
            for companion in candidate.get("companions", []):
                self.db.execute("INSERT OR IGNORE INTO used_images VALUES(?,?)", (companion["image_sha256"], "companion"))

    def recipe_attempts(self):
        """Synthesis jobs this run has fixed per recipe id: its recorded choices (a companion is part of its primary's job)."""
        self.synthesis_tables()
        return dict(self.db.execute("SELECT json_extract(payload,'$.task_recipe.id') AS recipe, COUNT(*) FROM synthesis_choices "
                                    "WHERE recipe IS NOT NULL GROUP BY recipe"))

    def used_as_companion(self, sha):
        self.synthesis_tables()
        row = self.db.execute("SELECT role FROM used_images WHERE sha=?", (sha,)).fetchone()
        return bool(row) and row[0] == "companion"

    def find_companion(self, candidate, fits, identity, scan=400):
        """An unused candidate that `fits` (any folder, any topic), claimed for this run; None when none is left.

        The scan starts at a position drawn from `identity`, so companions spread over the whole candidate order
        instead of crowding the next primaries, and looks at up to `scan` unused rows after it and again from the
        start. Unused rows are filtered in SQL; if a pick was claimed by another run meanwhile, the next fitting one
        is tried.
        """
        import time
        self.synthesis_tables()
        unused = "NOT EXISTS (SELECT 1 FROM used_images u WHERE u.sha=json_extract(c.payload,'$.image_sha256'))"
        point = object_hash(["companion", identity])
        if self.meta("candidate_order", False):
            top = self.db.execute("SELECT MAX(pos) FROM candidate_order").fetchone()[0]
            if top is None:
                return None
            if getattr(self, "_last_unused_pos", None) is None:
                # Reused ranks are stretched past the unused ones: start among the unused positions, so companions
                # keep about the configured reused share instead of landing in the reused-only tail.
                last = self.db.execute("SELECT MAX(pos) FROM candidate_order WHERE id < 'reuse:'").fetchone()[0]
                self._last_unused_pos = top if last is None else last
            start = int(point[:12], 16) % (self._last_unused_pos + 1)
            windows = ((start, top + 1), (0, start))
            query = ("SELECT c.payload FROM candidate_order o JOIN candidates c ON c.id=o.id WHERE o.pos >= ? AND o.pos < ? "
                     "AND " + unused + " ORDER BY o.pos LIMIT ?")
        else:
            # Without a fixed order the candidates are paged by id ("image:<sha>", then "reuse:<sha>"): start at a
            # hashed point among the image ids, so companions do not crowd the next scheduled primaries.
            point = "image:" + point
            windows = ((point, "\uffff"), ("", point))
            query = "SELECT c.payload FROM candidates c WHERE c.id >= ? AND c.id < ? AND " + unused + " ORDER BY c.id LIMIT ?"
        mine = str(Path(self.work).resolve())
        ledger = self.claims()
        try:
            for low, high in windows:
                for (payload,) in self.db.execute(query, (low, high, scan)):
                    other = json.loads(payload)
                    if other["image_sha256"] == candidate["image_sha256"] or not fits(other):
                        continue
                    with ledger:
                        fresh = ledger.execute("INSERT OR IGNORE INTO claims VALUES(?,?,?)",
                                               (other["image_sha256"], mine, time.time())).rowcount == 1
                        owner = ledger.execute("SELECT work FROM claims WHERE sha=?", (other["image_sha256"],)).fetchone()[0]
                    if owner == mine:
                        # Only a claim made here may be undone by unclaim(); an image this run already claimed
                        # as a scheduled primary keeps its claim.
                        return {**other, "_claimed_now": fresh}
        finally:
            ledger.close()
        return None

    def unclaim(self, candidates):
        """Release claims that find_companion newly took for companions that end up unused.

        Images this run had already claimed (e.g. its own scheduled primaries) keep their claim.
        """
        candidates = [c for c in candidates if c.get("_claimed_now")]
        if not candidates:
            return
        mine = str(Path(self.work).resolve())
        ledger = self.claims()
        try:
            with ledger:
                ledger.executemany("DELETE FROM claims WHERE sha=? AND work=?", [(c["image_sha256"], mine) for c in candidates])
        finally:
            ledger.close()

    def claims(self):
        """Shared ledger of images already claimed by any synthesis run using the same approval registry."""
        path = Path(self.approvals.path).parent / "synthesis-claims.sqlite"
        db = sqlite3.connect(path, timeout=60)
        db.execute("CREATE TABLE IF NOT EXISTS claims(sha TEXT PRIMARY KEY, work TEXT NOT NULL, claimed_at REAL NOT NULL)")
        return db

    def digests(self):
        """Shared cache of image file digests for every run using the same approval registry (see digest_cache)."""
        from .digest_cache import DigestCache
        return DigestCache(Path(self.approvals.path).parent / "image-digests.sqlite")

    def claimed_elsewhere(self, ledger, sha):
        row = ledger.execute("SELECT work FROM claims WHERE sha=?", (sha,)).fetchone()
        return row is not None and row[0] != str(Path(self.work).resolve())

    def claim_candidates(self, limit):
        """Claim up to `limit` candidates in order; ones claimed meanwhile by another run are dropped and
        replaced by the next candidate. Returns the number claimed (the schedulable attempts)."""
        import time
        mine = str(Path(self.work).resolve())
        ledger = self.claims()
        claimed = 0
        try:
            while claimed < limit:
                batch = self.candidate_batch(claimed, limit - claimed)
                if not batch:
                    break
                with ledger:
                    for candidate in batch:
                        ledger.execute("INSERT OR IGNORE INTO claims VALUES(?,?,?)",
                                       (candidate["image_sha256"], mine, time.time()))
                        owner = ledger.execute("SELECT work FROM claims WHERE sha=?", (candidate["image_sha256"],)).fetchone()[0]
                        if owner != mine:
                            with self.db:
                                self.db.execute("DELETE FROM candidates WHERE id=?", (candidate["source_id"],))
                                if self.meta("candidate_order", False):
                                    self.db.execute("DELETE FROM candidate_order WHERE id=?", (candidate["source_id"],))
                            break
                        claimed += 1
        finally:
            ledger.close()
        return claimed

    def release_claims(self):
        """Release this run's claims on images that did not become an approved synthesis result."""
        mine = str(Path(self.work).resolve())
        kept = approved_images(self.db)
        ledger = self.claims()
        try:
            with ledger:
                for (sha,) in ledger.execute("SELECT sha FROM claims WHERE work=?", (mine,)).fetchall():
                    if sha not in kept:
                        ledger.execute("DELETE FROM claims WHERE sha=? AND work=?", (sha, mine))
        finally:
            ledger.close()

    def collect_candidates(self, roots):
        from .data import iter_unused_images
        from .digest_cache import SCAN_WORKERS
        selection = self.config.full_selection
        key = {"roots": list(roots), "reuse": bool(selection and selection.reuse_trained_images),
               "splits": bool(selection and selection.include_split_folders), "evaluation_index": self.config.evaluation_index}
        share = getattr(selection, "reused_share", None) if selection else None
        if share:
            key["reused_share"] = share
        if self.config.annotation_index_dir:  # a pool collected without the photo indexes lacks every reused photo
            key["annotation_index_dir"] = self.config.annotation_index_dir
        if self.meta("candidate_roots") == key and self.meta("candidates_complete", False):
            return self.db.execute("SELECT COUNT(*) FROM candidates").fetchone()[0]
        with self.db:
            self.db.execute("DELETE FROM candidates")
            self.db.execute("DROP TABLE IF EXISTS candidate_families")
            self.db.execute("DROP TABLE IF EXISTS candidate_order")
            self.set_meta("candidate_order", False)  # in the same transaction as the drop
            self.db.execute("CREATE TABLE candidate_families(family TEXT PRIMARY KEY)")
        ledger, cache = self.claims(), self.digests()
        workers = getattr(self, "scan_workers", SCAN_WORKERS)
        for candidate in iter_unused_images(self.config, self.work, roots, cache, workers):
            # Path-unused copies of any registered image are also excluded.
            if self.db.execute("SELECT 1 FROM assets WHERE sha=? LIMIT 1", (candidate["image_sha256"],)).fetchone():
                continue
            # Another synthesis run already owns this image: two exports must never share it.
            if self.claimed_elsewhere(ledger, candidate["image_sha256"]):
                continue
            if self.db.execute("INSERT OR IGNORE INTO candidate_families VALUES(?)", (candidate["family"],)).rowcount == 0:
                continue
            self.db.execute("INSERT OR IGNORE INTO candidates VALUES(?,?)", (candidate["source_id"], encode(candidate)))
        if selection and selection.reuse_trained_images:
            self.set_meta("reused_candidates", self.collect_reused(ledger, roots, cache, workers))
            if share:
                self.order_candidates(share)
        ledger.close()
        cache.close()
        # A cache turned off by an error made this scan slower, never different; the plan records why.
        self.set_meta("digest_cache", {"path": str(cache.path), "error": cache.error})
        self.set_meta("candidate_roots", key)
        self.set_meta("candidates_complete", True)
        self.db.commit()
        return self.db.execute("SELECT COUNT(*) FROM candidates").fetchone()[0]

    @staticmethod
    def resolved_prefixes(roots, depth=4):
        """Resolved directory -> alias directory for each root and every symlinked directory inside it.

        Training paths are stored resolved (<dataset store>/...), while roots may be a real directory under data_root
        holding symlinks (<data_root>/aihub/<dataset> -> <dataset store>/...).
        """
        import os
        prefixes = {}
        for root in roots:
            root = os.path.abspath(root)
            prefixes[os.path.realpath(root)] = root
            base = root.count(os.sep)
            for current, dirs, _ in os.walk(root):
                for name in dirs:
                    full = os.path.join(current, name)
                    if os.path.islink(full):
                        prefixes.setdefault(os.path.realpath(full), full)
                if current.count(os.sep) - base >= depth:
                    dirs[:] = []
                dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(current, d))]
        # Keep only outermost prefixes so a path is matched once.
        return {r: a for r, a in prefixes.items() if not any(r != o and r.startswith(o.rstrip("/") + "/") for o in prefixes)}

    def existing_tasks(self, sha, limit=5):
        """Questions already trained on this photo under any path with the same bytes (e.g. VG and GQA copies)."""
        tasks = []
        for (payload,) in self.db.execute("""SELECT r.payload FROM corpus_rows r WHERE r.image IN
                (SELECT path FROM assets WHERE sha=?) ORDER BY r.ordinal LIMIT ?""", (sha, limit)):
            row = json.loads(payload)
            asked = [t.get("value", "") for t in row.get("conversations", []) if str(t.get("from", "")).lower() in ("human", "user")]
            text = " / ".join(asked) if asked else "(캡션) " + str(row.get("caption", ""))
            tasks.append(" ".join(text.replace("<image>", " ").split())[:300])
        return tasks

    def collect_reused(self, ledger, roots, cache=None, workers=1):
        """Training images under the roots that have host ground truth, offered after all unused ones."""
        from .annotations import annotation_for
        from .digest_cache import deferred, file_facts, outcome, scan
        prefixes = self.resolved_prefixes(roots)
        with self.db:  # committed on its own; the scan below is read-mostly
            self.db.execute("CREATE INDEX IF NOT EXISTS corpus_rows_image ON corpus_rows(image)")

        def inspect(item, row):
            # The file checks of the loop below, computed ahead on a worker thread (decoding dominates).
            path = item[0]
            exists = deferred(Path(path).is_file)
            if exists is not True:
                return (exists, None, None), None
            truth = deferred(lambda: annotation_for(path, self.config.annotation_index_dir) is not None)
            if truth is not True:
                return (True, truth, None), None
            facts, new = file_facts(path, row)
            return (True, True, facts.dhash if facts else None), new

        added = 0
        for resolved, alias in sorted(prefixes.items()):
            low = resolved.rstrip("/") + "/"
            high = low[:-1] + chr(ord("/") + 1)
            rows = self.db.execute("""SELECT DISTINCT i.path, i.family, a.sha FROM images i JOIN assets a ON a.path=i.path
                WHERE i.split='train' AND i.path >= ? AND i.path < ? AND a.sha IS NOT NULL AND a.error IS NULL
                ORDER BY i.path""", (low, high)).fetchall()
            for (path, fam, sha), (exists, truth, dhash) in scan(rows, inspect, cache, workers):
                if self.claimed_elsewhere(ledger, sha) or self.db.execute(
                        "SELECT 1 FROM candidate_families WHERE family=?", (fam,)).fetchone():
                    continue
                if not outcome(exists) or not outcome(truth):
                    continue  # no host ground truth: a different task could not be verified
                # Registered evaluation material and the benchmark index (checked inside for synthesis-only runs).
                if self.evaluation_overlap(path, sha, fam, dhash):
                    continue
                self.db.execute("INSERT OR IGNORE INTO candidate_families VALUES(?)", (fam,))
                candidate = {"source_id": "reuse:" + sha, "image": path, "source_alias": alias + path[len(resolved):],
                             "image_sha256": sha, "family": fam, "reused": True, "existing_tasks": self.existing_tasks(sha)}
                added += self.db.execute("INSERT OR IGNORE INTO candidates VALUES(?,?)",
                                         (candidate["source_id"], encode(candidate))).rowcount
            self.db.commit()
        return added

    def order_candidates(self, share):
        """Fixed interleaving: each image gets a rank from its own hash, reused ranks are stretched so that about
        `share` of any leading run of candidates is reused. Ranks never change, so offsets stay valid."""
        unused = self.db.execute("SELECT COUNT(*) FROM candidates WHERE id NOT LIKE 'reuse:%'").fetchone()[0]
        reused = self.db.execute("SELECT COUNT(*) FROM candidates WHERE id LIKE 'reuse:%'").fetchone()[0]
        stretch = (share / (1 - share)) * unused / reused if unused and reused else 1.0
        rank = lambda i: (int(hashlib.sha256(i.encode()).hexdigest()[:13], 16) / 16 ** 13) / (stretch if i.startswith("reuse:") else 1.0)
        ordered = sorted((rank(i), i) for (i,) in self.db.execute("SELECT id FROM candidates"))
        with self.db:
            # pos is the rowid, so a page is a short range scan; a removed candidate is removed here too.
            self.db.execute("DROP TABLE IF EXISTS candidate_order")
            self.db.execute("CREATE TABLE candidate_order(pos INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE)")
            self.db.executemany("INSERT INTO candidate_order(pos, id) VALUES(?,?)", ((k, i) for k, (_, i) in enumerate(ordered)))
            self.set_meta("candidate_order", True)
        return {"unused": unused, "reused": reused, "stretch": stretch}

    def candidate_batch(self, offset, limit):
        if self.meta("candidate_order", False):
            start = self.db.execute("SELECT pos FROM candidate_order ORDER BY pos LIMIT 1 OFFSET ?", (offset,)).fetchone()
            if start is None:
                return []
            return [json.loads(p) for (p,) in self.db.execute("""SELECT c.payload FROM candidate_order o JOIN candidates c
                ON c.id=o.id WHERE o.pos >= ? ORDER BY o.pos LIMIT ?""", (start[0], limit))]
        return [json.loads(p) for (p,) in self.db.execute("SELECT payload FROM candidates ORDER BY id LIMIT ? OFFSET ?", (limit, offset))]

    def allocate(self):
        preferred = 2 if self.config.stage_priority == "prefer_stage2" else 1
        every_row = self.config.representative_policy == "all_rows_v1"
        self.db.executescript("DELETE FROM allocation; DROP TABLE IF EXISTS claimed_hash; DROP TABLE IF EXISTS claimed_family;"
            "DROP TABLE IF EXISTS claimed_row; CREATE TABLE claimed_row(sha TEXT PRIMARY KEY);"
            "CREATE TABLE claimed_hash(sha TEXT PRIMARY KEY); CREATE TABLE claimed_family(family TEXT PRIMARY KEY);")
        for identity, payload, sha, fam, status in self.db.execute("""SELECT id,payload,sha,family,status FROM results
                ORDER BY (stage=?) DESC,is_new,id""", (preferred,)):
            result, reason = json.loads(payload), None
            if status != "approved":
                reason = "; ".join(result.get("reasons", [])) or "quality_hold"
            elif every_row and not result["job"].get("new"):
                # Every judged original keeps its own row; several rows may share one image. Only an identical
                # training row (same content and images, whatever its id) is a duplicate.
                images = ([(result["job"]["image"], sha, fam)] if result["job"].get("image") else []) + [
                    (e["image"], e["image_sha256"], e.get("family") or "path:" + e["image"])
                    for e in result["job"].get("extra_images", [])]
                naming = STAGE1_IDENTITY_FIELDS if result["stage"] == 1 else ROW_IDENTITY_FIELDS
                key = object_hash([result["stage"], {k: v for k, v in result["row"].items() if k not in naming},
                                   [h for _, h, _ in images]])
                if any(self.evaluation_overlap(path, h, f) for path, h, f in images):
                    reason = "evaluation_overlap"
                elif self.db.execute("INSERT OR IGNORE INTO claimed_row VALUES(?)", (key,)).rowcount == 0:
                    reason = "global_duplicate_row"
            elif result["job"].get("image"):
                # Every input image of the row (primary and companions) is checked and claimed.
                images = [(result["job"]["image"], sha, fam)] + [
                    (e["image"], e["image_sha256"], e.get("family") or "path:" + e["image"])
                    for e in result["job"].get("extra_images", [])]
                if any(self.evaluation_overlap(path, h, f) for path, h, f in images):
                    reason = "evaluation_overlap"
                elif any(self.db.execute("SELECT 1 FROM claimed_hash WHERE sha=?", (h,)).fetchone() or self.db.execute(
                        "SELECT 1 FROM claimed_family WHERE family=?", (f,)).fetchone() for _, h, f in images) \
                        or len({h for _, h, _ in images}) != len(images):
                    reason = "global_duplicate_image_or_known_family"
                else:
                    for _, h, f in images:
                        self.db.execute("INSERT OR IGNORE INTO claimed_hash VALUES(?)", (h,))
                        self.db.execute("INSERT OR IGNORE INTO claimed_family VALUES(?)", (f,))
            self.db.execute("INSERT INTO allocation VALUES(?,?,?)", (identity, int(reason is None), reason))
        self.db.commit()
        return self.output_summary()

    def output_summary(self):
        return {"approved": self.db.execute("SELECT COUNT(*) FROM allocation WHERE approved=1").fetchone()[0],
            "held": self.db.execute("SELECT COUNT(*) FROM allocation WHERE approved=0").fetchone()[0],
            "approved_new": self.db.execute("SELECT COUNT(*) FROM allocation a JOIN results r ON a.id=r.id WHERE a.approved=1 AND r.is_new=1").fetchone()[0],
            "stage_rows": {str(s): self.db.execute("SELECT COUNT(*) FROM allocation a JOIN results r ON a.id=r.id WHERE a.approved=1 AND r.stage=?", (s,)).fetchone()[0] for s in (1, 2)}}

    def close(self):
        if getattr(self, "_benchmark", None) is not None:
            self._benchmark.close()
        self.db.close()
