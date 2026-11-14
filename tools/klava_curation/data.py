"""Read-only inventory and immutable, hash-addressed pilot inputs."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import sqlite3


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def object_hash(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


BOX = re.compile(r"\[\s*(\d*\.?\d+)\s*,\s*(\d*\.?\d+)\s*,\s*(\d*\.?\d+)\s*,\s*(\d*\.?\d+)\s*\]")
# LLaVA-derived sources whose boxes are normalized to the image padded to a square (measured against COCO/VG/GQA
# ground truth); the vision tower sees the unpadded image, so the host converts them later.
PADDED_BOX_SOURCES = frozenset({"coco", "vg", "en_replay"})
PADDED_BOX_NOTE = ("이 행의 [x1, y1, x2, y2] 좌표는 원본 데이터 규약대로 이미지를 긴 변 기준 정사각형으로 패딩한 좌표계의 0~1 비율이다"
                   "(짧은 변 쪽 양옆에 같은 여백). 호스트가 학습 전에 원본 이미지 기준으로 결정적으로 변환하므로, 좌표가 원본 이미지와 어긋나 보인다는 "
                   "이유만으로 오류로 판정하거나 고치지 않는다. 수정본은 좌표 값을 그대로 둔다.")
BOX_NOTE = "이 행의 [x1, y1, x2, y2] 좌표는 수정하지 않는다. 좌표 규약을 확인할 수 없으므로 좌표 값을 그대로 둔다."


def row_boxes(turns, field="value"):
    """Sorted 0-1 boxes in one text field of a row's turns (original 'from'/'value' or draft 'speaker'/'value')."""
    boxes = []
    for turn in turns or []:
        for match in BOX.findall(str(turn.get(field) or "")):
            box = tuple(float(x) for x in match)
            if all(0 <= x <= 1 for x in box):
                boxes.append(box)
    return sorted(boxes)


# Four 0-1 numbers written without the [x1, y1, x2, y2] brackets, e.g. "(0.1, 0.2, 0.3, 0.4)"; the loader only converts
# bracketed boxes, so a recovery must not introduce this form.
LOOSE_BOX = re.compile(r"(?<![\d.\[])(\d*\.?\d+)\s*,\s*(\d*\.?\d+)\s*,\s*(\d*\.?\d+)\s*,\s*(\d*\.?\d+)(?![\d.\]])")


def _turn_boxes(turn, field="value"):
    return [tuple(float(x) for x in m) for m in BOX.findall(str(turn.get(field) or ""))
            if all(0 <= float(x) <= 1 for x in m)]


def _loose_boxes(turns):
    found = []
    for turn in turns or []:
        text = BOX.sub(" ", str(turn.get("value") or ""))
        found += [tuple(float(x) for x in m) for m in LOOSE_BOX.findall(text)
                  if all(0 <= float(x) <= 1 for x in m) and any("." in x for x in m)]
    return found


def _role(turn):
    return str(turn.get("speaker") or turn.get("from") or "").lower().replace("human", "user").replace("gpt", "assistant")


def boxes_preserved(turns, original_turns):
    """A recovery never adds or moves a box; it may only delete question-answer pairs that hold boxes.

    - Every turn of the recovery that holds boxes keeps exactly the boxes of an original turn of the same role, and
      those original turns keep their order (a box cannot move to another question or answer).
    - A box disappears only together with its turn: the number of box-holding turns drops by at most the number of
      turns removed (deleting a box but keeping its question is not a pair deletion).
    - No four-number 0-1 tuple appears outside [x1, y1, x2, y2] brackets unless the original had it.
    - Thinks cite only boxes still in the recovery's values or in the original's thinks. Boxes compare as numbers.
    A box moved onto another turn of the same role is indistinguishable from deleting the other pair; the independent
    review is told to check that every kept question and answer still matches its own box.
    """
    turns, original_turns = list(turns or []), list(original_turns or [])
    k = 0
    for turn in turns:
        boxes = _turn_boxes(turn)
        if not boxes:
            continue
        while k < len(original_turns) and not (_role(original_turns[k]) == _role(turn)
                                               and _turn_boxes(original_turns[k]) == boxes):
            k += 1
        if k == len(original_turns):
            return False
        k += 1
    boxed = sum(bool(_turn_boxes(t)) for t in turns)
    original_boxed = sum(bool(_turn_boxes(t)) for t in original_turns)
    if original_boxed - boxed > max(0, len(original_turns) - len(turns)):
        return False
    if Counter(_loose_boxes(turns)) - Counter(_loose_boxes(original_turns)):
        return False
    cited = set(row_boxes(turns)) | set(row_boxes(original_turns, "think"))
    return set(row_boxes(turns, "think")) <= cited


PADDED_BOX_FRAME = "padded_square"  # the loader's marker (src/kava/data/vlm.py) for rows whose source name changed


def mark_box_frame(record):
    """(row, excluded reason) for export.

    A recovery of one padded-frame original keeps only original boxes (it may have deleted some) and is marked so the
    loader converts them, in values and thinks alike, to the frame the vision tower sees; a recovery that added or
    moved a box (boxes_preserved) is excluded (approved before the box guard; `requeue-failed --approved-bbox-changed`
    repairs it again). Original rows keep their source name, which the loader already recognises, and synthesized
    rows are left alone.
    """
    row, job = record["row"], record.get("job") or {}
    if job.get("new") or not isinstance(row, dict) or row.get("source") in PADDED_BOX_SOURCES:
        return row, None
    sources = job.get("sources") or []
    if len(sources) != 1:
        return row, None
    original = sources[0].get("row") or {}
    if not boxes_preserved(row.get("conversations"), original.get("conversations")):
        return row, "bbox_changed_in_repair"
    # A deletion can leave a think citing an original box while no value holds one; the loader converts both fields.
    boxed = row_boxes(row.get("conversations")) or row_boxes(row.get("conversations"), "think")
    if boxed and original.get("source") in PADDED_BOX_SOURCES:
        return {**row, "box_frame": PADDED_BOX_FRAME}, None
    return row, None


def model_source(source):
    """Keep every original data field; omit host-only indexing/label transcripts.

    The complete source remains in SQLite and graph state. Text evidence and
    actual tool receipts are never shortened by this projection.
    """
    if "row" not in source:
        return source
    value = {key: source[key] for key in ("row_id", "stage", "row", "structural_errors") if key in source}
    if source.get("label_check"):
        value["label_check"] = {key: source["label_check"][key] for key in
            ("passed", "errors", "last_answer_supervised", "last_think_supervised") if key in source["label_check"]}
    row = source.get("row") or {}
    if isinstance(row, dict) and row_boxes(row.get("conversations")):
        value["coordinate_note"] = PADDED_BOX_NOTE if row.get("source") in PADDED_BOX_SOURCES else BOX_NOTE
    return value


def image_path(row, manifest):
    value = row.get("image")
    if not value:
        return None
    if not isinstance(value, str):
        raise ValueError("single image path required")
    path = Path(value)
    return str((path if path.is_absolute() else Path(manifest).parent / path).resolve())


def family(path, overrides):
    if path in overrides:
        return "declared:" + overrides[path]
    p = Path(path)
    # Known video-understanding frame family: <clip>_<frame>_<index>.png (the clip is the family).
    if "korean_video_understanding_71866" in path:
        return "kvu:" + re.sub(r"_\d+_\d+$", "", p.stem)
    # COCO mirror roots and extensions must share an identity.
    if "coco" in path.lower() and re.fullmatch(r"\d{12}", p.stem):
        return "coco:" + p.stem
    return "path:" + path


def evaluation_path(path):
    return bool(path and re.search(r"/(?:validation|val\d*|test\d*|evaluation)(?:/|$)", str(path), re.I))


def structural(row, stage):
    errors = []
    if stage == 1:
        if not isinstance(row.get("caption"), str) or not row["caption"].strip():
            errors.append("empty_caption")
        if not row.get("image"):
            errors.append("stage1_requires_image")
    else:
        turns = row.get("conversations")
        if not isinstance(turns, list) or not turns:
            return ["missing_conversations"]
        roles = {"human": "human", "user": "human", "gpt": "gpt", "assistant": "gpt",
                 "system": "system", "tool": "tool", "function": "tool", "observation": "tool"}
        previous = None
        for i, turn in enumerate(turns):
            if not isinstance(turn, dict):
                errors.append("invalid_turn")
                continue
            role = roles.get(turn.get("from"))
            allowed = {None: {"system", "human"}, "system": {"human"}, "human": {"gpt"},
                       "gpt": {"human", "tool"}, "tool": {"tool", "gpt"}}
            if role not in allowed.get(previous, set()):
                errors.append("unsupported_or_non_alternating_role")
            previous = role
            if not isinstance(turn.get("value"), str) or (not turn["value"].strip() and not (
                role == "gpt" and turn.get("tool_calls"))):
                errors.append("empty_turn")
        if previous != "gpt":
            errors.append("last_turn_not_assistant")
    return sorted(set(errors))


def inventory(config, work):
    """Census of configured manifests; bounded reservoir is explicitly a sample.

    SQLite path/family index avoids retaining the multi-million-row corpus in RAM.
    Image byte hashes are only claimed for selected pilot inputs.
    """
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    dbpath = work / "inventory.sqlite"
    db = sqlite3.connect(dbpath)
    db.executescript("DROP TABLE IF EXISTS images; CREATE TABLE images(path TEXT, family TEXT, split TEXT, stage INTEGER, n INTEGER, PRIMARY KEY(path,split,stage)); CREATE INDEX family_idx ON images(family);")
    rng = random.Random(config.seed)
    summaries, reservoirs = [], {}
    for manifest in config.manifests:
        path = Path(manifest.path).resolve(strict=True)
        sha = hashlib.sha256()
        counts, sources, languages, dialogue = Counter(), Counter(), Counter(), Counter()
        sample = []
        with path.open("rb") as f, db:
            for line_no, raw in enumerate(f, 1):
                sha.update(raw)
                if not raw.strip():
                    continue
                counts["rows"] += 1
                try:
                    row = json.loads(raw)
                    if not isinstance(row, dict):
                        raise ValueError("row_not_object")
                    image = image_path(row, path)
                    errors = structural(row, manifest.stage)
                except (ValueError, TypeError) as exc:
                    counts["malformed"] += 1
                    row, image, errors = {"raw": raw.decode(errors="replace")}, None, [str(exc)]
                counts["structural_errors"] += bool(errors)
                counts["image_rows" if image else "text_rows"] += 1
                sources[str(row.get("source", "unspecified"))] += 1
                content = encode(row)
                languages["has_hangul" if re.search("[가-힣]", content) else "no_hangul"] += 1
                turns = row.get("conversations", [])
                if not isinstance(turns, list):
                    turns = []
                dialogue[str(sum(isinstance(t, dict) and t.get("from") in ("gpt", "assistant") for t in turns))] += 1
                counts["think_rows"] += any(isinstance(t, dict) and bool(t.get("think")) for t in turns)
                if image:
                    db.execute("INSERT INTO images VALUES(?,?,?,?,1) ON CONFLICT(path,split,stage) DO UPDATE SET n=n+1", (image, family(image, config.image_families), manifest.split, manifest.stage))
                item = {"row_id": object_hash([str(path), line_no, raw.hex()])[:24],
                        "manifest": str(path), "line": line_no, "row_sha256": hashlib.sha256(raw).hexdigest(),
                        "stage": manifest.stage, "split": manifest.split, "row": row,
                        "image": image, "family": family(image, config.image_families) if image else None,
                        "structural_errors": errors}
                if manifest.split == "train":
                    if len(sample) < config.original_limit:
                        sample.append(item)
                    else:
                        index = rng.randrange(counts["rows"])
                        if index < config.original_limit:
                            sample[index] = item
        for item in sample:
            item["manifest_sha256"] = sha.hexdigest()
        reservoirs[str(path)] = sample
        summaries.append({**manifest.model_dump(), "path": str(path), "sha256": sha.hexdigest(),
                          **counts, "sources": dict(sources), "language_proxy": dict(languages),
                          "assistant_turns": dict(dialogue)})
    selected = []
    pools = list(reservoirs.values())
    while any(pools) and len(selected) < config.original_limit:
        for pool in pools:
            if pool and len(selected) < config.original_limit:
                selected.append(pool.pop(0))
    # Include a second original for a selected image when possible: a bounded
    # second stream; retain per-row decisions even when the image is shared.
    chosen = {r["image"] for r in selected if r["image"]}
    duplicates = []
    selected_ids = {(r["manifest"], r["line"]) for r in selected}
    for manifest in config.manifests:
        if manifest.split != "train":
            continue
        path = Path(manifest.path).resolve()
        sha = next(s["sha256"] for s in summaries if s["path"] == str(path))
        with path.open("rb") as f:
            for line_no, raw in enumerate(f, 1):
                try:
                    row = json.loads(raw)
                    image = image_path(row, path)
                except (ValueError, TypeError, AttributeError):
                    continue
                if image in chosen and (str(path), line_no) not in selected_ids:
                    duplicates.append({"row_id": object_hash([str(path), line_no, raw.hex()])[:24], "manifest": str(path),
                        "line": line_no, "manifest_sha256": sha, "row_sha256": hashlib.sha256(raw).hexdigest(),
                        "stage": manifest.stage, "split": "train", "row": row, "image": image,
                        "family": family(image, config.image_families), "structural_errors": structural(row, manifest.stage)})
                    break
    for duplicate in duplicates[:1]:
        # Keep its matching primary original while replacing another row.
        for i in range(len(selected) - 1, -1, -1):
            if selected[i]["image"] != duplicate["image"]:
                selected[i] = duplicate
                break
    for row in selected:
        if row["image"]:
            try:
                row["image_sha256"] = digest(row["image"])
                from PIL import Image
                with Image.open(row["image"]) as img:
                    img.verify()
            except (OSError, ValueError) as exc:
                row["structural_errors"].append("image_unreadable:" + type(exc).__name__)
                row["image_sha256"] = None
            row["evaluation_overlap"] = evaluation_path(row["image"]) or db.execute("SELECT 1 FROM images WHERE split='evaluation' AND (path=? OR family=?) LIMIT 1", (row["image"], row["family"])).fetchone() is not None
    summary = {"manifests": summaries, "scope": "full configured-manifest census; raw asset contents not exhaustively reviewed",
        "unique_image_paths": db.execute("SELECT COUNT(DISTINCT path) FROM images WHERE split='train'").fetchone()[0],
        "unique_known_families": db.execute("SELECT COUNT(DISTINCT family) FROM images WHERE split='train'").fetchone()[0],
        "cross_stage_shared_paths": db.execute("SELECT COUNT(*) FROM (SELECT path FROM images WHERE split='train' GROUP BY path HAVING COUNT(DISTINCT stage)>1)").fetchone()[0],
        "evaluation_shared_families": db.execute("SELECT COUNT(*) FROM (SELECT family FROM images GROUP BY family HAVING COUNT(DISTINCT split)>1)").fetchone()[0],
        "evaluation_scope": "configured manifests only; unlisted evaluation sets are not certified",
        "pilot_rows": len(selected), "task_counts": "pending model audit; source tags are not tasks",
        "token_counts": "pending exact pilot label check; no corpus token census claimed"}
    db.close()
    result = {"summary": summary, "rows": selected}
    save(work / "inventory.json", result)
    return result


def unused_images(config, work, limit, source_roots=()):
    if limit <= 0:
        return []
    from itertools import islice
    candidates = iter_unused_images(config, work, source_roots)
    try:
        return list(islice(candidates, limit))
    finally:
        candidates.close()


def iter_unused_images(config, work, source_roots=(), cache=None, workers=1):
    """Pick actual files outside all indexed train/evaluation paths and families.

    Files are read on `workers` threads in walk order; `cache` (digest_cache.DigestCache) keeps what was learned
    from each file while its size and mtime_ns are unchanged.
    """
    from .digest_cache import file_facts, scan
    db = sqlite3.connect(Path(work) / "inventory.sqlite")
    db.execute("CREATE TEMP TABLE candidate_seen(sha TEXT PRIMARY KEY)")
    import os
    # Keep the verified logical data_root aliases while walking: the actual image
    # directories may be symlinks into a dataset store outside data_root.
    roots = [Path(os.path.abspath(p)) for p in source_roots] or [Path(os.path.abspath(config.data_root))]
    logical_root = Path(os.path.abspath(config.data_root))
    if any(not p.is_relative_to(logical_root) or not p.is_dir() for p in roots):
        db.close()
        raise ValueError("candidate_roots_outside_data_root")
    def walks():
        visited = set()
        for candidate_root in roots:
            for current, dirs, files in os.walk(candidate_root, followlinks=True):
                identity = str(Path(current).resolve())
                if identity in visited:
                    dirs[:] = []
                    continue
                visited.add(identity)
                yield current, dirs, files
    selection = getattr(config, "full_selection", None)
    splits = bool(selection and selection.include_split_folders)
    from .eval_index import EvalIndex
    benchmark = EvalIndex(config.evaluation_index) if getattr(config, "evaluation_index", None) else None

    def unregistered():
        for root, dirs, files in walks():
            dirs.sort()
            # Evaluation/validation material must not become synthetic training input. With include_split_folders,
            # dataset val/test splits are allowed and benchmark copies are excluded by content (evaluation_index).
            pattern = (r"(^|[_\-.])(eval|evaluation)(\d|[_\-.]|$)|평가" if splits else
                       r"(^|[_\-.])(val|valid|minival|test|testdev|test-dev|eval|validation)(\d|[_\-.]|$)|검증|평가")
            dirs[:] = [d for d in dirs if not re.search(pattern, d, re.I)]
            for name in sorted(files):
                path = Path(root, name)
                if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                    continue
                alias = str(path)
                path = path.resolve()
                if evaluation_path(path) and not (splits and not re.search(r"/evaluation(?:/|$)", str(path), re.I)):
                    continue
                fam = family(str(path), config.image_families)
                if db.execute("SELECT 1 FROM images WHERE path=? OR family=? LIMIT 1", (str(path), fam)).fetchone():
                    continue
                yield str(path), alias, fam

    try:
        for (path, alias, fam), facts in scan(unregistered(), lambda item, row: file_facts(item[0], row, bool(benchmark)),
                                              cache, workers):
            if facts is None:  # unreadable
                continue
            if facts.error is not None:
                raise facts.error
            if not facts.verified:
                continue
            sha = facts.sha
            if db.execute("INSERT OR IGNORE INTO candidate_seen VALUES(?)", (sha,)).rowcount == 0:
                continue
            if benchmark and benchmark.matches(path, sha, facts.dhash):
                continue
            yield {"source_id": "image:" + sha, "image": path, "source_alias": alias, "image_sha256": sha, "family": fam}
    finally:
        db.close()
        if benchmark:
            benchmark.close()


# 결과가 이미지인 도구(src/kava/tooling.py IMAGE_RESULT_TOOLS와 같아야 한다).
IMAGE_RESULT_TOOLS = {"zoom_in"}


# An annotated photo object at most this share of the image area is "small": seeing its details takes a zoom_in.
SMALL_OBJECT_AREA = 0.02
# Below this share a box is a part box or noise, too small to show any detail even when zoomed.
TINY_OBJECT_AREA = 0.002


def truth_boxes(truth):
    """Normalized [x1, y1, x2, y2] boxes of the annotated objects (photos) or text lines (scene text)."""
    items = list((truth or {}).get("objects") or []) + list((truth or {}).get("lines") or [])
    return [i["bbox"] for i in items if isinstance(i, dict) and isinstance(i.get("bbox"), list) and len(i["bbox"]) == 4
            and all(isinstance(v, (int, float)) for v in i["bbox"])]


# A table cell or chart value that is one number: thousands separators, a sign (△/▲ and ▽/▼ mark change in Korean
# tables), an accounting parenthesis and a percent sign are allowed; text, ranges and dates are not.
NUMERIC_VALUE = re.compile(r"[-+\u2212△▲▽▼]?\(?[-+\u2212]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\)?%?")
# Values in one row, column or series that an aggregation question needs at least.
AGGREGATE_VALUES = 4


def data_line(values):
    """A row, column or series holding at least AGGREGATE_VALUES numbers that are data: not all years (1900-2100), not
    a run of consecutive integers (ranks, numbering, years) and not one repeated value (a label spread over merged cells)."""
    from decimal import Decimal
    texts = [t for t in (str(v).strip() for v in values) if NUMERIC_VALUE.fullmatch(t)]
    if len(texts) < AGGREGATE_VALUES:
        return False
    found = [Decimal(re.sub(r"[^\d.]", "", t)) * (-1 if t.lstrip("(")[:1] in "-\u2212" else 1) for t in texts]
    years = all(re.fullmatch(r"\d{4}", t) and 1900 <= int(t) <= 2100 for t in texts)
    steps = {b - a for a, b in zip(found, found[1:])}
    run = all(v == v.to_integral_value() for v in found) and steps in ({1}, {-1})
    return not (years or run or len(set(found)) == 1)


def aggregatable_series(truth):
    """A table or chart with a row, column or series of data (data_line). A table's first row and first column are its
    labels; a chart's series_values hold values only."""
    truth = truth or {}
    if truth.get("kind") == "table":
        grid = [row[1:] for row in (truth.get("cells") or [])[1:]]
    elif truth.get("kind") == "chart":
        grid = [series if isinstance(series, list) else [] for series in truth.get("series_values") or []]
    else:
        return False
    columns = [[row[k] for row in grid if k < len(row)] for k in range(max(map(len, grid), default=0))]
    return any(data_line(line) for line in grid + columns)


TRUTH_FILTERS = {
    "multi_series_unprinted_chart": lambda t: (t or {}).get("kind") == "chart" and len((t or {}).get("legend") or []) >= 2
                                              and (t or {}).get("values_printed_on_chart") is False,
    "small_object": lambda t: (t or {}).get("kind") == "photo_objects" and any(
        TINY_OBJECT_AREA <= (b[2] - b[0]) * (b[3] - b[1]) <= SMALL_OBJECT_AREA for b in truth_boxes(t)),
    # Two or more series to tell apart by the legend, printed values or not: every AI-Hub 71706 chart prints its values
    # (is_datalabel true in all of its labels), so multi_series_unprinted_chart never matches one. A pie
    # chart's legend names its slices, not series.
    "multi_series_chart": lambda t: (t or {}).get("kind") == "chart" and len((t or {}).get("legend") or []) >= 2
                                    and not str((t or {}).get("chart_type") or "").startswith("원형"),
    "located_target": lambda t: bool(truth_boxes(t)),
    "aggregatable_series": aggregatable_series,
    # A calculation needs two values: scene text with one number or none (a route number, a shop name) leaves nothing
    # to calculate, and such rows were not approved.
    "numeric_scene_text": lambda t: (t or {}).get("kind") == "scene_text" and len(_line_numbers(t)) >= 2,
    # date_calc and convert_unit on images: scene text holding a full date (year, month and
    # day) for a date question, or a number with a convertible unit for a conversion question.
    "dated_scene_text": lambda t: (t or {}).get("kind") == "scene_text" and bool(FULL_DATE.search(_line_text(t))),
    "unit_scene_text": lambda t: (t or {}).get("kind") == "scene_text" and bool(UNIT_AMOUNT.search(_line_text(t))),
}
FULL_DATE = re.compile(r"(?<![\d.\-])(?:19|20)\d{2}\s*(?:[.\-/]|년)\s*(?:0?[1-9]|1[0-2])\s*(?:[.\-/]|월)\s*(?:0?[1-9]|[12]\d|3[01])(?![\d]|[.\-/]\d)")
UNIT_AMOUNT = re.compile(r"(?<![\d.])\d+(?:[.,]\d+)?\s*(?:km/h|km|cm|mm|kg|mg|mL|ml|m2|㎡|㎢|평|℃|°C|°F|mph|ft|lb|oz|ha|g|m|L|ℓ)(?![A-Za-z])")
# Filters that only photo ground truth (the COCO / VG / GQA indexes) can meet.
PHOTO_TRUTH_FILTERS = {"small_object"}


# A table or chart a text-only question quotes whole (graph.truth_text) stays small enough to read and to train on.
TEXT_TABLE_ROWS, TEXT_TABLE_COLUMNS, TEXT_TABLE_CHARS = 30, 8, 2000


def truth_rows(truth):
    """The ground truth of a table or chart as rows (a header row first) for a text table, or None when its shape is
    ragged, unclear (a chart whose category axis cannot be told) or too large to quote."""
    truth = truth or {}
    rows = None
    if truth.get("kind") == "table":
        cells = truth.get("cells")
        if isinstance(cells, list) and len(cells) >= 2 and all(isinstance(r, list) and r for r in cells) \
                and len({len(r) for r in cells}) == 1:
            rows = [[str(v) for v in r] for r in cells]
    elif truth.get("kind") == "chart":
        series = truth.get("series_values")
        legend = [str(v) for v in truth.get("legend") or []]
        if isinstance(series, list) and series and all(isinstance(v, list) and v for v in series) \
                and len({len(v) for v in series}) == 1:
            count = len(series[0])
            if str(truth.get("chart_type") or "").startswith("원형") and len(series) == 1 and len(legend) == count:
                categories, names = legend, ["값"]
            else:
                axes = [[str(v) for v in labels] for labels in (truth.get("axis_label") or {}).values()
                        if isinstance(labels, list) and len(labels) == count]
                if len(axes) > 1:
                    # Both axes have as many labels as there are values: the category axis is the one that is not all
                    # numbers, or else the one of years (2019, 2020, ...).
                    named = [a for a in axes if not all(re.fullmatch(r"[-\d.,%]+", v or "0") for v in a)]
                    years = [a for a in axes if all(re.fullmatch(r"(?:19|20)\d{2}(?:년)?", v) for v in a)]
                    axes = named if len(named) == 1 else years if len(years) == 1 else []
                names = legend if len(legend) == len(series) else (["값"] if len(series) == 1 else None)
                categories = axes[0] if len(axes) == 1 else None
                if names is None:
                    categories = None
            if categories:
                rows = [["구분", *names]] + [[c, *[str(v[k]) for v in series]] for k, c in enumerate(categories)]
    if not rows or len(rows) > TEXT_TABLE_ROWS + 1 or len(rows[0]) > TEXT_TABLE_COLUMNS \
            or sum(len(v) + 3 for r in rows for v in r) > TEXT_TABLE_CHARS:
        return None
    return rows


def _line_text(truth):
    return " ".join(str(line.get("text", "")) for line in truth.get("lines") or [] if isinstance(line, dict))


def _line_numbers(truth):
    """The numbers written in a scene-text annotation's lines (not its metadata such as the category name)."""
    from .annotations import numbers
    return numbers(" ".join(str(line.get("text", "")) for line in truth.get("lines") or [] if isinstance(line, dict)))


# The abilities a reused image was already trained on, read from its existing tasks (corpus.existing_tasks: the human
# turns of its training rows, or "(캡션) ..." for a caption row) by the request verbs of the training data's fixed
# templates. A caption row is a caption only: its free text ("전사가 서 있다", a warrior) asks nothing.
CAPTION_TASK = "(캡션)"
EXISTING_TASK_KINDS = {
    "transcribe": re.compile(r"전사해|글자를 모두 읽|모든 텍스트를 읽"),
    "summary": re.compile(r"요약해"),
    "describe": re.compile(r"자세히 설명해|구체적으로 (풀어서 )?설명해|수치를 포함해 내용을 설명해|데이터를 읽어서 설명해"),
}


def existing_task_kinds(tasks):
    """The kinds (EXISTING_TASK_KINDS, or "caption") that a reused image's existing tasks ask."""
    kinds = set()
    for task in tasks or ():
        if not isinstance(task, str):
            continue
        if task.startswith(CAPTION_TASK):
            kinds.add("caption")
            continue
        kinds |= {k for k, pattern in EXISTING_TASK_KINDS.items() if pattern.search(task)}
    return kinds


def recipes_for(recipes, kind, truth=None, reused=False, existing_tasks=()):
    """Recipes that fit an image's ground-truth kind (a recipe without kinds fits any image), its truth_filter and,
    for a reused training image, the recipe's allow_reused and reuse_conflicts (against the image's existing tasks)."""
    values = [r.model_dump() if hasattr(r, "model_dump") else dict(r) for r in recipes]
    trained = existing_task_kinds(existing_tasks) if reused else set()
    return [r for r in values if (not r.get("kinds") or kind in r["kinds"])
            # A made-up text question takes a candidate without ground truth: annotated images stay for the recipes
            # that use them.
            and not (r.get("modality") == "text" and r.get("text_source") == "none" and truth)
            and not (r.get("modality") == "text" and r.get("text_source") == "truth" and truth_rows(truth) is None)
            and (not r.get("truth_filter") or TRUTH_FILTERS[r["truth_filter"]](truth))
            and (not reused or r.get("allow_reused", True))
            and not trained & set(r.get("reuse_conflicts") or ())]


def pick_recipe(recipes, identity):
    """Deterministic weighted recipe for a synthesis job (same job id -> same recipe)."""
    if not recipes:
        return None
    values = [r.model_dump() if hasattr(r, "model_dump") else dict(r) for r in recipes]
    point = int(hashlib.sha256(("recipe:" + identity).encode()).hexdigest(), 16) % sum(r["weight"] for r in values)
    for recipe in values:
        point -= recipe["weight"]
        if point < 0:
            return recipe
    raise AssertionError("unreachable")


def observation_images(receipts):
    """실행 영수증에서 확대본 (경로, 해시)."""
    images = []
    for receipt in receipts:
        output = receipt.get("output", {})
        if not isinstance(output, dict) or not output.get("crop_path"):
            continue
        if receipt["request"]["name"] in IMAGE_RESULT_TOOLS:
            images.append((output["crop_path"], output["crop_sha256"]))
    return images


def source_image(job):
    """The image path a candidate row names: an original's own path string when it
    names the job's file. The job's image is the host's resolved path, or another copy of the same file (a COCO image
    that GQA also ships); a reviewer comparing it with the original held rows as if the image had changed."""
    if not job.get("new"):
        for source in job.get("sources") or []:
            raw = (source.get("row") or {}).get("image")
            if isinstance(raw, str) and Path(raw).is_absolute() and Path(raw).is_file() and (
                    Path(raw).resolve() == Path(job["image"]).resolve() or digest(raw) == job["image_sha256"]):
                return raw
    return job["image"]


def canonical(draft, job):
    row = {"id": "curated_" + job["id"], "source": "klava_data_curation"}
    if job.get("extra_images"):
        row["images"] = [job["image"], *[e["image"] for e in job["extra_images"]]]
    crops = {r["request"]["call_id"]: r["output"]["crop_path"] for r in draft.get("tool_receipts", [])
             if r["request"]["name"] in IMAGE_RESULT_TOOLS}
    if job.get("image") and (job.get("task_recipe") or {}).get("modality") != "text":
        row["image"] = source_image(job)  # a text row (SynthesisRecipe.modality "text") is exported without one
    if draft["stage"] == 1:
        row["caption"] = draft["caption"]
    else:
        row["conversations"] = [{"from": t["speaker"], "value": t["value"],
                                 **({"think": t["think"]} if t["think"] else {}),
                                 **({"tool_calls": t["tool_calls"]} if t.get("tool_calls") else {}),
                                 **({"name": t["name"]} if t.get("name") else {}),
                                 **({"tool_call_id": t["tool_call_id"]} if t.get("tool_call_id") else {}),
                                 **({"image": crops[t["tool_call_id"]]} if t["speaker"] == "tool"
                                    and t.get("tool_call_id") in crops else {})}
                                for t in draft["conversations"]]
        if draft.get("tools"):
            row["tools"] = draft["tools"]
        if draft.get("tool_receipts"):
            row["tool_receipts"] = draft["tool_receipts"]
    return row
