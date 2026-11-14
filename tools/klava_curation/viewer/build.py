"""Build the data files for the KLaVA curation viewer (index.html next to this file).

Reads one audit run and any number of synthesis runs strictly read-only and
writes the page plus JSON chunks (with inline base64 JPEG thumbnails) to
<out>/index.html and <out>/data/:

    <PY> -m tools.klava_curation.viewer.build --audit-run <audit run folder> \
        [--synth-run <run folder or export folder> ...] --out <folder>

SQLite access is limited to one metadata scan of `results` (selected columns
via json_extract), point lookups by primary key for the sampled rows, and
small tables (batch_log, corpus_meta), all through a read-only URI.
"""
from __future__ import annotations

import argparse
import base64
import collections
import concurrent.futures
import difflib
import hashlib
import io
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = 400_000_000  # some AI Hub scans exceed the default warning limit

# ---------------------------------------------------------------- settings
PAGE = Path(__file__).resolve().parent / "index.html"
BUILDER = "tools.klava_curation.viewer.build"
MARKER = ".klava-viewer"  # written into every output folder; only such a folder is rebuilt

# Set from the command line in main(); see parse_args().
AUDIT_RUN: Path
INVENTORY: Path
SYNTH_RUNS: list[Path] = []
# Synthesis samples use a fixed seed; audit samples are redrawn on every build unless --audit-seed is given.
DEFAULT_SEED = "klava-viewer"
SEED = DEFAULT_SEED
AUDIT_SEED = ""


def export_of(entry: Path) -> Path:
    """An entry is a run folder (its export/) or an export folder itself (e.g. a partial export)."""
    return entry if (entry / "stage2.jsonl").exists() else entry / "export"


def run_name(entry: Path) -> str:
    return entry.parent.name if (entry / "stage2.jsonl").exists() else entry.name


APPROVED_QUOTA = {"repair": 200, "think": 50, "unchanged": 50}
HELD_QUOTA = 80
SYNTH_PER_RECIPE = 8
SOURCE_FLOOR = 8           # minimum rows per source inside an approved quota

THUMB_SIDE = 320           # long side of input-image thumbnails
OBS_SIDE = 280             # long side of zoom_in observation thumbnails
JPEG_QUALITY = 70
CHUNK_LIMIT = 4_500_000    # bytes per data file (hard ceiling 8 MB)
TOTAL_LIMIT = 40_000_000   # bytes for index.html + data/*
MAX_TEXT = 6000            # characters kept per text field
KST = timezone(timedelta(hours=9))

OP_ORDER = ["unchanged", "think", "repair", "exclude"]
FORMAT_CODES = {
    "think_only_on_final_assistant", "last_think_not_fully_supervised",
    "invalid_combination_provenance", "unsupported_or_non_alternating_role",
}
HELD_CATS = [
    ("exclude_overlap", "제외 판정·평가셋 중복"),
    ("bbox_changed", "수정 중 좌표 변경"),
    ("supervisor", "감독 표본 거절"),
    ("format", "형식 검사 실패"),
    ("review_revise", "독립 검수의 수정 요구"),
    ("review_exclude", "독립 검수의 제외 판정"),
    ("other", "검수 미완료·기타"),
]
CODE_RE = re.compile(r"^[a-z][a-z0-9_]+(?::.*)?$")


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def now_kst():
    return datetime.now(KST)


def iso(ts: float | None):
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, KST).isoformat(timespec="seconds")


def rank(key: str, seed: str | None = None) -> str:
    """Stable pseudo-random rank: same seed and key give the same order (default: the synthesis seed)."""
    return hashlib.sha256(f"{SEED if seed is None else seed}:{key}".encode()).hexdigest()


def audit_rank(key: str) -> str:
    return rank(key, AUDIT_SEED)


def clip(text, limit=MAX_TEXT):
    if text is None:
        return ""
    text = str(text)
    return text if len(text) <= limit else text[:limit] + " …(생략)"


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


# ---------------------------------------------------------------- images
class Thumbs:
    def __init__(self):
        self.cache: dict[tuple[str, int], str | None] = {}
        self.meta: dict[str, dict] = {}
        self.failed: list[str] = []

    @staticmethod
    def key(path: str, side: int) -> str:
        return hashlib.sha1(f"{path}|{side}".encode()).hexdigest()[:14]

    def request(self, path: str | None, side: int) -> str | None:
        if not path:
            return None
        k = self.key(path, side)
        self.cache.setdefault((path, side), k)
        return k

    def _render(self, path: str, side: int):
        try:
            with Image.open(path) as im:
                w, h = im.size
                if im.format == "JPEG":
                    im.draft("RGB", (side * 2, side * 2))
                im = ImageOps.exif_transpose(im)
                if im.mode not in ("RGB", "L"):
                    bg = Image.new("RGB", im.size, (255, 255, 255))
                    rgba = im.convert("RGBA")
                    bg.paste(rgba, mask=rgba.split()[-1])
                    im = bg
                elif im.mode == "L":
                    im = im.convert("RGB")
                im.thumbnail((side, side), Image.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=JPEG_QUALITY, optimize=True, progressive=True)
                uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
                return {"u": uri, "w": w, "h": h, "tw": im.size[0], "th": im.size[1]}
        except Exception as exc:  # noqa: BLE001 - missing or unreadable files are reported
            return {"error": f"{type(exc).__name__}: {exc}"}

    def render_all(self):
        jobs = [(p, s, k) for (p, s), k in self.cache.items() if k not in self.meta]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            for (p, s, k), res in zip(jobs, pool.map(lambda j: self._render(j[0], j[1]), jobs)):
                if "error" in res:
                    self.failed.append(f"{p}: {res['error']}")
                    self.meta[k] = {"missing": True, "path": p}
                else:
                    self.meta[k] = res


THUMBS = Thumbs()


def existing(*paths):
    for p in paths:
        if p and os.path.exists(p):
            return p
    return next((p for p in paths if p), None)


# ---------------------------------------------------------------- turns
def norm_turn(t: dict) -> dict:
    role = t.get("from") or t.get("speaker") or "?"
    out = {"r": role, "v": clip(t.get("value"))}
    if t.get("think"):
        out["t"] = clip(t["think"])
    calls = t.get("tool_calls") or []
    if calls:
        out["tc"] = [{"n": c.get("name"), "a": c.get("arguments"), "id": c.get("id")} for c in calls]
    if role == "tool":
        out["n"] = t.get("name")
        try:
            parsed = json.loads(t.get("value") or "{}")
            output = parsed.get("output", parsed)
        except ValueError:
            output = None
        if isinstance(output, dict):
            output = dict(output)
            if isinstance(output.get("results"), list):
                output["results"] = [
                    {"title": r.get("title"), "url": r.get("url"), "content": clip(r.get("content"), 500)}
                    for r in output["results"][:5]
                ]
            out["out"] = output
            out["v"] = ""
        if t.get("image"):
            out["obs"] = THUMBS.request(t["image"], OBS_SIDE)
    return out


def norm_row(row: dict | None) -> list[dict] | None:
    if not row:
        return None
    conv = row.get("conversations")
    if conv:
        return [norm_turn(t) for t in conv]
    if row.get("caption"):
        return [{"r": "caption", "v": clip(row["caption"])}]
    return None


def sim(a: dict, b: dict) -> float:
    x, y = a.get("v", ""), b.get("v", "")
    if x == y:
        return 1.0
    if not x or not y:
        return 0.0
    sm = difflib.SequenceMatcher(None, x[:1500], y[:1500], autojunk=False)
    return sm.ratio()


def align(a: list[dict], b: list[dict]) -> list[list]:
    """Order-preserving turn alignment; same role only, weighted by text similarity."""
    n, m = len(a), len(b)
    score = [[0.0] * (m + 1) for _ in range(n + 1)]
    back = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            best, move = score[i + 1][j], 1
            if score[i][j + 1] > best:
                best, move = score[i][j + 1], 2
            if a[i]["r"] == b[j]["r"]:
                s = 0.3 + sim(a[i], b[j]) + score[i + 1][j + 1]
                if s > best:
                    best, move = s, 3
            score[i][j], back[i][j] = best, move
    pairs, i, j = [], 0, 0
    while i < n or j < m:
        if i == n:
            pairs.append([None, j]); j += 1
        elif j == m:
            pairs.append([i, None]); i += 1
        elif back[i][j] == 3:
            pairs.append([i, j]); i += 1; j += 1
        elif back[i][j] == 1:
            pairs.append([i, None]); i += 1
        else:
            pairs.append([None, j]); j += 1
    return pairs


# ---------------------------------------------------------------- audit
def held_category(reasons: list[str], review_decision: str | None) -> tuple[str, list[str], list[str]]:
    codes = [r for r in reasons if CODE_RE.match(r)]
    texts = [r for r in reasons if not CODE_RE.match(r)]
    names = {c.split(":")[0] for c in codes}
    if "excluded_or_evaluation_overlap" in names:
        cat = "exclude_overlap"
    elif "bbox_changed_in_repair" in names:
        cat = "bbox_changed"
    elif "supervisor_rejected" in names:
        cat = "supervisor"
    elif names & FORMAT_CODES or any(n.startswith("think_not_") for n in names):
        cat = "format"
    elif review_decision == "revise":
        cat = "review_revise"
    elif review_decision == "exclude":
        cat = "review_exclude"
    else:
        cat = "other"
    return cat, codes, texts


def source_label_key(src: str | None) -> str:
    return src or "unknown"


def allocate(groups: dict[str, list], quota: int, floor: int) -> dict[str, int]:
    total = sum(len(v) for v in groups.values())
    if total <= quota:
        return {k: len(v) for k, v in groups.items()}
    alloc = {k: min(len(v), floor) for k, v in groups.items()}
    remaining = quota - sum(alloc.values())
    if remaining < 0:  # more strata than the floor allows: trim the largest floors
        for k in sorted(alloc, key=lambda k: -len(groups[k])):
            while remaining < 0 and alloc[k] > 1:
                alloc[k] -= 1; remaining += 1
        return alloc
    spare = {k: len(v) - alloc[k] for k, v in groups.items()}
    spare_total = sum(spare.values())
    shares = {k: remaining * s / spare_total if spare_total else 0 for k, s in spare.items()}
    for k in groups:
        add = min(spare[k], int(shares[k]))
        alloc[k] += add
    left = quota - sum(alloc.values())
    for k in sorted(groups, key=lambda k: -(shares[k] - int(shares[k]))):
        if left <= 0:
            break
        if alloc[k] < len(groups[k]):
            alloc[k] += 1; left -= 1
    return alloc


def build_audit():
    t0 = time.time()
    uri = f"file:{INVENTORY}?mode=ro"
    db = sqlite3.connect(uri, uri=True, timeout=10)
    db.execute("PRAGMA query_only=1")
    inv_mtime = INVENTORY.stat().st_mtime
    wal = INVENTORY.with_name(INVENTORY.name + "-wal")
    if wal.exists():
        inv_mtime = max(inv_mtime, wal.stat().st_mtime)

    meta = dict(db.execute("SELECT key, value FROM corpus_meta WHERE key IN ('selection_summary')").fetchall())
    selection = json.loads(meta.get("selection_summary") or "{}")
    total_original = db.execute("SELECT count(*) FROM corpus_rows").fetchone()[0]

    batch_rows = db.execute("SELECT batch, kind, committed_at, stats FROM batch_log ORDER BY committed_at").fetchall()
    batch_log = []
    for batch, kind, committed, stats in batch_rows:
        s = json.loads(stats)
        ops = s.get("operation", {})
        approved = sum(v.get("approved", 0) for v in ops.values())
        attempts = sum(v.get("attempts", 0) for v in ops.values())
        batch_log.append({
            "batch": batch, "kind": kind, "committed_at": iso(committed),
            "approved": approved, "attempts": attempts, "held": attempts - approved,
            "ops": {op: [v.get("approved", 0), v.get("attempts", 0)] for op, v in ops.items()},
        })
    logged = {b["batch"]: b for b in batch_log}

    scan_started = time.time()
    scan = db.execute(
        """SELECT id, status, stage,
                  json_extract(payload, '$.job.operation'),
                  json_extract(payload, '$.job.sources[0].row.source'),
                  json_extract(payload, '$.job.sources[0].manifest'),
                  json_extract(payload, '$.independent_review.decision'),
                  CASE WHEN status = 'held' THEN json_extract(payload, '$.reasons') END
           FROM results"""
    ).fetchall()
    scan_seconds = time.time() - scan_started
    scanned_at = now_kst()

    by_op = collections.defaultdict(lambda: {"approved": 0, "held": 0})
    by_src = collections.defaultdict(lambda: {"approved": 0, "held": 0})
    by_batch = collections.defaultdict(lambda: {"approved": 0, "held": 0})
    held_by_cat = collections.Counter()
    held_by_cat_op = collections.defaultdict(collections.Counter)
    pools_approved = collections.defaultdict(lambda: collections.defaultdict(list))
    pools_held = collections.defaultdict(list)
    for rid, status, stage, op, src, manifest, rdec, reasons in scan:
        op = op or "unknown"
        src = source_label_key(src)
        batch = rid.split(":", 1)[0]
        by_op[op][status] += 1
        by_src[src][status] += 1
        by_batch[batch][status] += 1
        if status == "approved":
            if op in APPROVED_QUOTA:
                pools_approved[op][src].append(rid)
        else:
            cat, _, _ = held_category(json.loads(reasons or "[]"), rdec)
            held_by_cat[cat] += 1
            held_by_cat_op[cat][op] += 1
            pools_held[cat].append((rid, op))

    # --- choose samples (hash rank with AUDIT_SEED => a fresh draw on every build)
    chosen: list[tuple[str, str]] = []  # (result id, sample group)
    for op, quota in APPROVED_QUOTA.items():
        groups = {k: sorted(v, key=audit_rank) for k, v in pools_approved[op].items()}
        alloc = allocate(groups, quota, SOURCE_FLOOR)
        for src, n in alloc.items():
            chosen += [(rid, f"approved:{op}") for rid in groups[src][:n]]
    # held rows: an equal share per reason category first, then proportional;
    # inside a category, operations are interleaved so one op does not crowd out others
    held_groups = {}
    for cat, items in pools_held.items():
        per_op = collections.defaultdict(list)
        for rid, op in sorted(items, key=lambda x: audit_rank(x[0])):
            per_op[op].append(rid)
        lists = [per_op[k] for k in sorted(per_op)]
        mixed = []
        for i in range(max(len(x) for x in lists)):
            mixed += [x[i] for x in lists if i < len(x)]
        held_groups[cat] = mixed
    per_cat = max(1, HELD_QUOTA // max(1, len(held_groups)))
    held_alloc = allocate(held_groups, HELD_QUOTA, per_cat)
    for cat, n in held_alloc.items():
        chosen += [(rid, f"held:{cat}") for rid in held_groups[cat][:n]]

    # --- fetch payloads for the chosen ids only
    records = []
    judgments_needed = {}
    payloads = {}
    for rid, _ in sorted(chosen):
        row = db.execute("SELECT payload FROM results WHERE id = ?", (rid,)).fetchone()
        if row:
            payloads[rid] = json.loads(row[0])
    for rid, p in payloads.items():
        src0 = (p.get("job", {}).get("sources") or [{}])[0]
        if src0.get("row_id"):
            judgments_needed[src0["row_id"]] = None
    for row_id in sorted(judgments_needed):
        r = db.execute("SELECT payload FROM judgments WHERE id = ?", (row_id,)).fetchone()
        judgments_needed[row_id] = json.loads(r[0]) if r else None
    db.close()
    sql_seconds = time.time() - t0

    group_of = dict(chosen)
    for rid in sorted(payloads, key=audit_rank):  # mixed display order
        p = payloads[rid]
        job = p.get("job", {})
        src0 = (job.get("sources") or [{}])[0]
        orig_row = src0.get("row") or {}
        orig = norm_row(orig_row) or []
        final_row = p.get("row")
        fin, fin_kind = norm_row(final_row), "final"
        if fin is None:
            draft = p.get("draft") or {}
            fin = norm_row({"conversations": draft.get("conversations"), "caption": draft.get("caption")})
            fin_kind = "draft" if fin else "none"
        review = p.get("independent_review") or None
        judgment = judgments_needed.get(src0.get("row_id"))
        reasons = p.get("reasons") or []
        held = None
        if p.get("status") == "held":
            cat, codes, texts = held_category(reasons, (review or {}).get("decision"))
            held = {"cat": cat, "codes": codes, "text": texts}
        # images: final row and original point at the same file under different roots
        img_paths = []
        for cand in ((final_row or {}).get("images") or [], orig_row.get("images") or []):
            if cand:
                img_paths = cand
                break
        if not img_paths:
            one = existing((final_row or {}).get("image"), job.get("image"), orig_row.get("image"))
            img_paths = [one] if one else []
        sup = p.get("supervision")
        rec = {
            "k": "a",
            "id": job.get("id"),
            "rid": rid,
            "batch": rid.split(":", 1)[0],
            "migrated": rid.split(":", 1)[0] not in logged,
            "group": group_of[rid],
            "st": p.get("status"),
            "op": job.get("operation"),
            "src": source_label_key(orig_row.get("source")),
            "stage": src0.get("stage") or p.get("stage"),
            "manifest": Path(src0.get("manifest") or "").name,
            "line": src0.get("line"),
            "origId": orig_row.get("id") or orig_row.get("image_id"),
            "family": job.get("family"),
            "imgs": [THUMBS.request(x, THUMB_SIDE) for x in img_paths[:3] if x],
            "orig": orig,
            "fin": fin,
            "finKind": fin_kind,
            "pairs": align(orig, fin) if fin else [[i, None] for i in range(len(orig))],
            "judge": None if not judgment else {
                "d": judgment.get("decision"),
                "r": [clip(x, 1500) for x in judgment.get("reasons") or []],
                "model": model_label(judgment.get("historical_audit_model")),
                "imported": bool(judgment.get("historical_import")),
                "from": Path(judgment.get("imported_from") or "").parent.name or None,
            },
            "review": None if not review else {
                "d": review.get("decision"),
                "r": [clip(x, 1500) for x in review.get("reasons") or []],
                "grounded": review.get("grounded"),
                "objective": review.get("objective_met"),
                "model": model_label(review.get("historical_model")),
            },
            "held": held,
            "sup": None if not sup else {
                "d": sup.get("decision"), "sev": sup.get("severity"),
                "r": [clip(x, 1500) for x in sup.get("reasons") or []],
            },
            "tax": p.get("taxonomy") or (review or {}).get("taxonomy"),
        }
        rec["o"] = len(records)
        records.append(rec)

    def ordered_ops(d):
        keys = [k for k in OP_ORDER if k in d] + sorted(k for k in d if k not in OP_ORDER)
        return [{"op": k, **d[k]} for k in keys]

    def batch_key(name):
        kind, _, rest = name.partition("-")
        order = {"original": 0, "rows": 1, "retry": 2}.get(kind, 3)
        num = int(rest) if rest.isdigit() else 0
        committed = logged.get(name, {}).get("committed_at") or ""
        return (order if name not in logged else 5, committed, num, name)

    origin_batches = [
        {"batch": b, **v, "logged": b in logged, "committed_at": logged.get(b, {}).get("committed_at")}
        for b, v in sorted(by_batch.items(), key=lambda kv: batch_key(kv[0]))
    ]
    approved = sum(v["approved"] for v in by_op.values())
    held_total = sum(v["held"] for v in by_op.values())
    progress = read_json(AUDIT_RUN / "run" / "session-progress.json", {}) or {}
    runner = read_json(AUDIT_RUN / "runner-status.json", {}) or {}
    overview = {
        "run": str(AUDIT_RUN),
        "run_name": AUDIT_RUN.name,
        "inventory": str(INVENTORY),
        "inventory_mtime": iso(inv_mtime),
        "scanned_at": scanned_at.isoformat(timespec="seconds"),
        "runner_status": runner.get("status"),
        "progress_checked_at": to_kst(progress.get("checked_at")),
        "total_original_rows": total_original,
        "representative_rows": selection.get("representative_rows"),
        "deterministic_dispositions": selection.get("deterministic_dispositions"),
        "finalized": len(scan),
        "approved": approved,
        "held": held_total,
        "by_op": ordered_ops(by_op),
        "by_source": sorted(({"src": k, **v} for k, v in by_src.items()),
                            key=lambda x: -(x["approved"] + x["held"])),
        "held_categories": [
            {"cat": c, "label": label, "n": held_by_cat.get(c, 0), "ops": dict(held_by_cat_op.get(c, {}))}
            for c, label in HELD_CATS if held_by_cat.get(c)
        ],
        "batch_log": batch_log,
        "origin_batches": origin_batches,
        "migrated_from": sorted({(r["judge"] or {}).get("from") for r in records if (r["judge"] or {}).get("from")}),
    }
    timing = {"sql_seconds": round(sql_seconds, 2), "scan_seconds": round(scan_seconds, 2),
              "payload_lookups": len(payloads), "judgment_lookups": len(judgments_needed)}
    return records, overview, timing, held_cat_labels()


def to_kst(text):
    try:
        return datetime.fromisoformat(text).astimezone(KST).isoformat(timespec="seconds")
    except (TypeError, ValueError):
        return None


def held_cat_labels():
    return {c: label for c, label in HELD_CATS}


# ---------------------------------------------------------------- synthesis
SOURCE_PATTERNS = [
    ("chart_image_text_71706", "aihub_chart_71706"),
    ("table_image_text_71709", "aihub_table_71709"),
    ("multilingual_ocr_71730", "aihub_ocr_71730"),
    ("visualization_qa_71812", "aihub_vizqa_71812"),
    ("korean_gqa_71711", "aihub_korean_gqa_71711"),
    ("/coco/", "coco"),
    ("/gqa/", "gqa"),
    ("/vg/", "vg"),
]


def image_source(path: str) -> str:
    for needle, key in SOURCE_PATTERNS:
        if needle in path:
            return key
    return "other"


def build_synth():
    rows, run_of = {}, {}
    for run in SYNTH_RUNS:
        with (export_of(run) / "stage2.jsonl").open() as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    if r["id"] in rows:
                        raise SystemExit(f"row id {r['id']} appears in two synthesis exports")
                    rows[r["id"]] = r
                    run_of[r["id"]] = run_name(run)
    recipes: dict[str, dict] = {}
    by_recipe = collections.defaultdict(list)
    stats = {
        "rows": 0, "tool_calls": collections.Counter(), "rows_using": collections.Counter(),
        "calls_per_row": collections.Counter(), "images": collections.Counter(),
        "sources": collections.Counter(), "status": collections.Counter(),
        "recipe_rows": collections.Counter(), "think_turns": 0, "gpt_turns": 0, "mixed_source_rows": 0,
    }
    prov_by_id = {}
    def prov_lines():
        for run in SYNTH_RUNS:
            with (export_of(run) / "provenance.jsonl").open() as fh:
                yield from fh

    for line in prov_lines():
            if not line.strip():
                continue
            p = json.loads(line)
            rid = (p.get("row") or {}).get("id")
            row = rows.get(rid)
            if row is None:
                continue
            recipe = (p.get("job") or {}).get("task_recipe") or {}
            rcp = recipe.get("id") or "none"
            if rcp not in recipes:
                recipes[rcp] = {
                    "instruction": recipe.get("instruction"),
                    "required_tools": recipe.get("required_tools") or [],
                    "forbid_tools": recipe.get("forbid_tools"),
                    "images": recipe.get("images"),
                    "weight": recipe.get("weight"),
                    "kinds": recipe.get("kinds") or [],
                }
            imgs = row_images(row)
            used = [c.get("name") for t in row["conversations"] for c in (t.get("tool_calls") or [])]
            stats["rows"] += 1
            stats["status"][p.get("status")] += 1
            stats["recipe_rows"][rcp] += 1
            stats["images"][len(imgs)] += 1
            stats["sources"][image_source(imgs[0] or "") if imgs else "text"] += 1
            stats["mixed_source_rows"] += len({image_source(x or "") for x in imgs}) > 1 if imgs else 0
            stats["calls_per_row"][len(used)] += 1
            stats["tool_calls"].update(used)
            stats["rows_using"].update(set(used))
            for t in row["conversations"]:
                if t.get("from") == "gpt":
                    stats["gpt_turns"] += 1
                    stats["think_turns"] += bool(t.get("think"))
            by_recipe[rcp].append(rid)
            prov_by_id[rid] = {
                "review": p.get("independent_review") or {},
                "tax": p.get("taxonomy"),
                "job_id": (p.get("job") or {}).get("id"),
                "record": p.get("record_id"),
            }
    records = []
    for rcp in sorted(by_recipe):
        for rid in sorted(by_recipe[rcp], key=rank)[:SYNTH_PER_RECIPE]:
            row, pv = rows[rid], prov_by_id[rid]
            imgs = row_images(row)
            review = pv["review"]
            records.append({
                "k": "s",
                "id": rid,
                "run": run_of[rid],
                "record": pv["record"],
                "recipe": rcp,
                "src": image_source(imgs[0] or "") if imgs else "text",
                "nimg": len(imgs),
                "imgs": [THUMBS.request(x, THUMB_SIDE) for x in imgs],
                "turns": [norm_turn(t) for t in row["conversations"]],
                "tools": [((t.get("function") or {}).get("name")) for t in row.get("tools") or []],
                "used": sorted({c.get("name") for t in row["conversations"] for c in (t.get("tool_calls") or [])}),
                "review": {"d": review.get("decision"), "r": [clip(x, 1500) for x in review.get("reasons") or []],
                           "grounded": review.get("grounded"), "objective": review.get("objective_met")},
                "tax": pv["tax"],
            })
    # display order interleaves recipes: first sample of every recipe, then the second, ...
    position = collections.Counter()
    names = sorted(by_recipe)
    for rec in records:
        rec["o"] = position[rec["recipe"]] * 1000 + names.index(rec["recipe"])
        position[rec["recipe"]] += 1
    for rcp, meta in recipes.items():
        meta["count"] = stats["recipe_rows"][rcp]
        meta["sampled"] = sum(1 for r in records if r["recipe"] == rcp)
    exports = [export_of(run) for run in SYNTH_RUNS]
    overview = {
        "run": " + ".join(str(run) for run in SYNTH_RUNS),
        "run_name": " + ".join(run_name(run) for run in SYNTH_RUNS),
        "export": " + ".join(str(e) for e in exports),
        "export_mtime": iso(max(((e / "stage2.jsonl").stat().st_mtime for e in exports), default=None)),
        "rows_by_run": dict(collections.Counter(run_of[r] for r in prov_by_id)),
        "read_at": now_kst().isoformat(timespec="seconds"),
        "rows": stats["rows"],
        "status": dict(stats["status"]),
        "recipes": sorted(({"id": k, "n": v} for k, v in stats["recipe_rows"].items()), key=lambda x: -x["n"]),
        "tool_calls": dict(stats["tool_calls"].most_common()),
        "rows_using": dict(stats["rows_using"].most_common()),
        "calls_per_row": {str(k): v for k, v in sorted(stats["calls_per_row"].items())},
        "images": {str(k): v for k, v in sorted(stats["images"].items())},
        "sources": [{"src": k, "n": v} for k, v in stats["sources"].most_common()],
        "observation_files": sum(sum(1 for _ in (e / "observations").glob("*")) for e in exports if (e / "observations").exists()),
        "think_turns": stats["think_turns"],
        "mixed_source_rows": stats["mixed_source_rows"],
        "gpt_turns": stats["gpt_turns"],
    }
    return records, overview, recipes


# ---------------------------------------------------------------- output
def attach_images(records):
    used, missing = {}, 0
    for r in records:
        keys = list(r.get("imgs") or [])
        for t in (r.get("turns") or []) + (r.get("orig") or []) + (r.get("fin") or []):
            if t.get("obs"):
                keys.append(t["obs"])
        for k in keys:
            if k and k in THUMBS.meta:
                m = THUMBS.meta[k]
                if m.get("missing"):
                    missing += 1
                used[k] = m
    return used, missing


def chunk(records, prefix):
    files, current, current_imgs, size = [], [], {}, 0
    def flush():
        nonlocal current, current_imgs, size
        if current:
            files.append((f"{prefix}-{len(files) + 1:02d}.json", current, current_imgs))
        current, current_imgs, size = [], {}, 0
    for rec in records:
        imgs, _ = attach_images([rec])
        new_imgs = {k: v for k, v in imgs.items() if k not in current_imgs}
        rec_size = len(json.dumps(rec, ensure_ascii=False).encode()) + sum(
            len(json.dumps(v).encode()) + 20 for v in new_imgs.values())
        if current and size + rec_size > CHUNK_LIMIT:
            flush()
            new_imgs = imgs
        current.append(rec)
        current_imgs.update(new_imgs)
        size += rec_size
    flush()
    return files


def row_images(row):
    """The row's input images; a text-only row (no image or images key) has none."""
    if row.get("images"):
        return list(row["images"])
    return [row["image"]] if row.get("image") else []


def model_label(spec):
    """A recorded model ([model, effort]) as one label; nested lists are flattened."""
    if not spec:
        return None
    flat = []
    def walk(v):
        if isinstance(v, (list, tuple)):
            for x in v:
                walk(x)
        elif v is not None:
            flat.append(str(v))
    walk(spec)
    return "/".join(flat) or None


def is_run_folder(path: Path) -> bool:
    return (path / "run" / "journal.sqlite").exists() or ((path / "config.json").is_file() and (path / "run").is_dir())


def check_out(out_dir: Path, run_dirs: list[Path]) -> None:
    """Refuse an --out at, inside or above a run folder, a symlink, an existing --out without this builder's marker,
    and an --out the builder cannot write to (or, if it does not exist yet, cannot create)."""
    for path in (out_dir, *out_dir.parents):
        if is_run_folder(path):
            raise SystemExit(f"--out must not be inside a run folder: {path}")
    for run in run_dirs:
        if out_dir == run or run in out_dir.parents:
            raise SystemExit(f"--out must not be inside a run folder: {run}")
        if out_dir in run.parents:
            raise SystemExit(f"--out must not contain a run folder: {run}")
    if out_dir.is_symlink():
        raise SystemExit(f"--out must not be a symlink: {out_dir}")
    marker = out_dir / MARKER
    if out_dir.exists() and not (out_dir.is_dir() and marker.is_file() and not marker.is_symlink()):
        raise SystemExit(f"{out_dir} exists and has no {MARKER} from an earlier build; "
                         "choose a folder that does not exist yet")
    writable = next(p for p in (out_dir, *out_dir.parents) if p.exists())  # out_dir, or where it will be created
    if not os.access(writable, os.W_OK | os.X_OK):
        raise SystemExit(f"--out cannot be written: {writable} is not writable")


def write_out(out_dir: Path, run_dirs: list[Path], bodies: dict[str, str]) -> None:
    """Write data/ and index.html into a temporary folder inside out_dir, then swap them in.
    out_dir itself is only created, never moved, so its mode, group and ACLs stay as they are."""
    check_out(out_dir, run_dirs)  # again: out_dir may have changed during the build
    if not out_dir.exists():  # the marker is written only into a folder this call creates, never through a link
        out_dir.mkdir(parents=True)
        with open(out_dir / MARKER, "x") as marker:
            marker.write(f"written by {BUILDER}; a rebuild replaces data/ and index.html\n")
    for stale in out_dir.glob(".build-*"):  # left by an interrupted earlier build; they hold raw rows
        shutil.rmtree(stale) if stale.is_dir() and not stale.is_symlink() else stale.unlink()
    tmp = Path(tempfile.mkdtemp(prefix=".build-", dir=out_dir))
    data, old = out_dir / "data", out_dir / f"{tmp.name}-old-data"
    try:
        (tmp / "data").mkdir()
        for path, body in bodies.items():
            (tmp / path).write_text(body)
        shutil.copyfile(PAGE, tmp / "index.html")
        if data.exists():
            data.rename(old)
        try:
            (tmp / "data").rename(data)
        except BaseException:
            if old.exists():
                old.rename(data)  # put the earlier data back
            raise
        os.replace(tmp / "index.html", out_dir / "index.html")
        if old.exists():
            shutil.rmtree(old)
    finally:
        shutil.rmtree(tmp)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        prog=f"python -m {BUILDER}",
        description="Write the viewer page and its data/ folder from an audit run and synthesis runs (read-only).")
    ap.add_argument("--audit-run", required=True, type=Path,
                    help="audit run folder (contains run/inventory.sqlite)")
    ap.add_argument("--synth-run", action="extend", nargs="+", type=Path, default=[],
                    help="synthesis run folder (its export/) or an export folder with stage2.jsonl and "
                         "provenance.jsonl; repeat or list several to show them together")
    ap.add_argument("--out", required=True, type=Path,
                    help=f"output folder for index.html and data/; it must not exist yet or hold the {MARKER} "
                         "file of an earlier build; its data/ and index.html are then replaced")
    ap.add_argument("--seed", default=DEFAULT_SEED, help=f"fixed seed for synthesis samples (default {DEFAULT_SEED})")
    ap.add_argument("--audit-seed", default=None,
                    help="seed for audit samples; by default a new one per build (klava-audit-<UTC time>)")
    return ap.parse_args(argv)


def main(argv=None):
    global AUDIT_RUN, INVENTORY, SYNTH_RUNS, SEED, AUDIT_SEED
    args = parse_args(argv)
    AUDIT_RUN = args.audit_run.resolve()
    INVENTORY = AUDIT_RUN / "run" / "inventory.sqlite"
    SYNTH_RUNS = [p.resolve() for p in args.synth_run]
    SEED = args.seed
    AUDIT_SEED = args.audit_seed or "klava-audit-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(os.path.abspath(args.out))
    out_dir = out.parent.resolve() / out.name  # the last component is not followed, so a symlink is refused
    if not INVENTORY.is_file():
        raise SystemExit(f"no inventory at {INVENTORY}")
    for run in SYNTH_RUNS:
        for name in ("stage2.jsonl", "provenance.jsonl"):
            if not (export_of(run) / name).is_file():
                raise SystemExit(f"no {name} under {export_of(run)}")
    run_dirs = [AUDIT_RUN] + [r.parent if (r / "stage2.jsonl").exists() else r for r in SYNTH_RUNS]
    check_out(out_dir, run_dirs)

    started = time.time()
    log("audit: reading inventory (read-only) …")
    audit_records, audit_overview, audit_timing, held_labels = build_audit()
    log(f"audit: {len(audit_records)} sample rows, sql {audit_timing['sql_seconds']} s")
    log("synthesis: reading export …")
    synth_records, synth_overview, recipes = build_synth()
    log(f"synthesis: {len(synth_records)} sample rows from {synth_overview['rows']} rows")
    t_img = time.time()
    THUMBS.render_all()
    log(f"thumbnails: {len(THUMBS.meta)} images in {time.time() - t_img:.1f} s, failed {len(THUMBS.failed)}")

    bodies, files_meta = {}, []
    for kind, recs in (("audit", audit_records), ("synth", synth_records)):
        for name, recs_chunk, imgs in chunk(recs, kind):
            body = json.dumps({"kind": kind, "records": recs_chunk, "images": imgs},
                              ensure_ascii=False, separators=(",", ":"))
            bodies[f"data/{name}"] = body
            files_meta.append({"path": f"data/{name}", "kind": kind, "records": len(recs_chunk),
                               "images": len(imgs), "bytes": len(body.encode())})

    def count(recs, key):
        return dict(collections.Counter(key(r) for r in recs))

    index = {
        "title": "KLaVA 데이터 뷰어",
        "generated_at": now_kst().isoformat(timespec="seconds"),
        "builder": {"script": BUILDER, "seed": SEED, "audit_seed": AUDIT_SEED,
                    "quota": {"approved": APPROVED_QUOTA, "held": HELD_QUOTA, "synth_per_recipe": SYNTH_PER_RECIPE},
                    "thumb_side": THUMB_SIDE, "obs_side": OBS_SIDE, "jpeg_quality": JPEG_QUALITY,
                    **audit_timing},
        "audit": audit_overview,
        "synth": synth_overview,
        "recipes": recipes,
        "held_labels": held_labels,
        "samples": {
            "audit": len(audit_records),
            "audit_groups": count(audit_records, lambda r: r["group"]),
            "audit_sources": count(audit_records, lambda r: r["src"]),
            "synth": len(synth_records),
            "synth_recipes": count(synth_records, lambda r: r["recipe"]),
        },
        "images_failed": THUMBS.failed[:50],
        "files": files_meta,
    }
    index_body = json.dumps(index, ensure_ascii=False, separators=(",", ":"))
    bodies["data/index.json"] = index_body

    total = sum(f["bytes"] for f in files_meta) + len(index_body.encode()) + PAGE.stat().st_size
    biggest = max((f["bytes"] for f in files_meta), default=0)
    if biggest > 8_000_000 or total > TOTAL_LIMIT:
        raise SystemExit(f"size limit exceeded: largest file {biggest} B, total {total} B")
    write_out(out_dir, run_dirs, bodies)

    elapsed = time.time() - started
    print(json.dumps({
        "elapsed_seconds": round(elapsed, 1),
        "audit_samples": len(audit_records), "audit_groups": index["samples"]["audit_groups"],
        "synth_samples": len(synth_records), "recipes": len(recipes),
        "images": len(THUMBS.meta), "images_failed": len(THUMBS.failed),
        "files": [{"path": "data/index.json", "bytes": len(index_body.encode())}] + [
            {"path": f["path"], "records": f["records"], "images": f["images"], "bytes": f["bytes"]} for f in files_meta],
        "total_bytes_with_html": total,
        **audit_timing,
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
