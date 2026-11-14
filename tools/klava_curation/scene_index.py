"""Compact Visual Genome / GQA ground truth keyed by image file, with integrity statistics (no model calls).

Visual Genome (objects with attributes, region descriptions) and GQA scene graphs (objects, attributes,
relations) are hundreds of MB of JSON; annotations.annotation_for reads this small SQLite index instead.
Build-time checks: every annotated image must exist on disk with the annotated width/height; mismatches are
counted and left out of the index. The annotation tool's practice marks are left out too (`_practice`).
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sqlite3
import zipfile

DEFAULT_INDEX = Path.home() / ".local/state/klava-curation/scene-annotations.sqlite"
MAX_OBJECTS, MAX_REGIONS = 40, 30


def index_path(directory=None):
    """The index in Config.annotation_index_dir, or the default one under the home directory."""
    return Path(directory) / DEFAULT_INDEX.name if directory else DEFAULT_INDEX


def _json(archive, member=None):
    with zipfile.ZipFile(archive) as z:
        name = member or next(n for n in z.namelist() if n.endswith(".json"))
        with z.open(name) as handle:
            return json.load(handle)


def _box(x, y, w, h, width, height):
    """Normalized [x1,y1,x2,y2] clipped to the image, or None when nothing of it lies inside."""
    x1, y1 = min(1.0, max(0.0, x / width)), min(1.0, max(0.0, y / height))
    x2, y2 = min(1.0, max(0.0, (x + w) / width)), min(1.0, max(0.0, (y + h) / height))
    if x2 - x1 <= 0.001 or y2 - y1 <= 0.001:
        return None
    return [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)]


def _pick(items, limit=MAX_OBJECTS):
    """Largest objects plus some of the smallest ones (the ones zoom_in is for), largest first."""
    if len(items) <= limit:
        return items
    small = limit // 3
    return items[:limit - small] + items[-small:]


def _key(o):
    return ((o.get("names") or [""])[0].strip(), o["x"], o["y"], o["w"], o["h"])


def _region_key(r):
    return (" ".join(str(r.get("phrase", "")).split()).lower(), r["x"], r["y"], r["width"], r["height"])


def _practice(entries, regions):
    """The annotation tool's practice marks in Visual Genome, found by their repetition across images.

    About 1,000 images carry the same small object set at the same pixel boxes whatever the photo shows (names that do
    not fit the scene), and GQA scene graphs inherited them. An object set repeated whole in another image is such a
    set, and so is the same set of names alone at other boxes (the tool scaled it to the image size); the repeated sets'
    boxes mark the same objects where they were renamed or mixed with real ones. A region phrase at the same pixel box
    in three or more images is one too.
    Returns the image ids whose whole object set is practice, the practice object boxes and the practice regions.
    """
    sets = {}
    for entry in entries:
        objects = [o for o in entry.get("attributes", []) if o.get("names")]
        if objects:
            sets.setdefault(tuple(sorted(map(_key, objects))), []).append(entry["image_id"])
    repeated = {s: ids for s, ids in sets.items() if len(ids) > 1}
    names = {frozenset(k[0] for k in s) for s in repeated if len({k[0] for k in s}) > 1}
    seen = Counter(k for rs in regions.values() for k in {_region_key(r) for r in rs})
    return ({i for s, ids in sets.items() if s in repeated or frozenset(k[0] for k in s) in names for i in ids},
            {k[1:] for s in repeated for k in s}, {k for k, n in seen.items() if n > 2})


def _size(path):
    from PIL import Image
    try:
        with Image.open(path) as opened:
            return None if opened.getexif().get(0x0112, 1) not in (0, 1) else opened.size
    except Exception:
        return None


def build_vg(db, stats, vg_root):
    vg_root = Path(vg_root)
    notes = vg_root / "annotations"
    images = {}
    for item in _json(notes / "image_data.json.zip"):
        folder = item["url"].rstrip("/").split("/")[-2]  # VG_100K or VG_100K_2
        images[item["image_id"]] = (folder, f"{item['image_id']}.jpg", item["width"], item["height"])
    regions = {}
    for entry in _json(notes / "region_descriptions.json.zip"):
        for r in entry.get("regions", []):
            regions.setdefault(r["image_id"], []).append(r)
    entries = _json(notes / "attributes.json.zip")
    whole, boxes, phrases_seen = _practice(entries, regions)
    rows, practice = [], set()
    for entry in entries:
        image_id = entry["image_id"]
        if image_id not in images:
            stats["vg_annotation_without_image_data"] += 1
            continue
        folder, name, width, height = images[image_id]
        path = vg_root / folder / name
        if not path.is_file():
            stats["vg_missing_file"] += 1
            continue
        if _size(path) != (width, height):
            stats["vg_size_mismatch_or_rotated"] += 1
            continue
        objects = []
        for o in sorted(entry.get("attributes", []), key=lambda o: -(o["w"] * o["h"])):
            if not o.get("names") or o["w"] <= 0 or o["h"] <= 0:
                continue
            if image_id in whole or (o["x"], o["y"], o["w"], o["h"]) in boxes:
                practice.add(image_id)
                stats["vg_practice_objects_dropped"] += 1
                continue
            box = _box(o["x"], o["y"], o["w"], o["h"], width, height)
            if box:
                objects.append({"name": o["names"][0].strip(), "attributes": sorted({a.strip() for a in o.get("attributes") or []})[:5],
                                "bbox": box})
        phrases = []
        for r in sorted(regions.get(image_id, []), key=lambda r: -(r["width"] * r["height"])):
            if _region_key(r) in phrases_seen:
                stats["vg_practice_regions_dropped"] += 1
                continue
            phrase = " ".join(str(r.get("phrase", "")).split())
            box = _box(r["x"], r["y"], r["width"], r["height"], width, height) if r["width"] > 0 and r["height"] > 0 else None
            if phrase and box:
                phrases.append({"phrase": phrase, "bbox": box})
        if not objects and not phrases and image_id in practice:
            stats["vg_practice_only"] += 1
            continue
        value = {"width": width, "height": height, "objects": _pick(objects), "regions": _pick(phrases, MAX_REGIONS)}
        rows.append(("vg", f"{folder}/{name}", json.dumps(value, ensure_ascii=False)))
        stats["vg_indexed"] += 1
    db.executemany("INSERT OR REPLACE INTO images VALUES(?,?,?)", rows)
    db.commit()
    return practice


def build_gqa(db, stats, gqa_root, practice=()):
    """GQA scene graphs; a graph of an image with Visual Genome practice objects is left out whole (its objects,
    location and weather came from them)."""
    practice, gqa_root = {str(i) for i in practice}, Path(gqa_root)
    archive = gqa_root / "annotations/sceneGraphs.zip"
    with zipfile.ZipFile(archive) as z:
        members = [n for n in z.namelist() if n.endswith("_sceneGraphs.json")]
    for member in sorted(members):
        split = Path(member).name.split("_")[0]  # train / val
        graphs = _json(archive, member)
        rows = []
        for image_id, graph in graphs.items():
            if image_id in practice:
                stats["gqa_practice_graph"] += 1
                continue
            path = gqa_root / "images" / f"{image_id}.jpg"
            if not path.is_file():
                stats["gqa_missing_file"] += 1
                continue
            width, height = graph["width"], graph["height"]
            if _size(path) != (width, height):
                stats["gqa_size_mismatch_or_rotated"] += 1
                continue
            objects = graph.get("objects", {})
            items = []
            for key, o in sorted(objects.items(), key=lambda kv: -(kv[1]["w"] * kv[1]["h"])):
                if o["w"] <= 0 or o["h"] <= 0:
                    continue
                relations = [f"{r['name']} {objects[r['object']]['name']}" for r in o.get("relations", []) if r.get("object") in objects]
                box = _box(o["x"], o["y"], o["w"], o["h"], width, height)
                if box:
                    items.append({"name": o["name"], "attributes": sorted(set(o.get("attributes", [])))[:5],
                                  "relations": relations[:5], "bbox": box})
            value = {"width": width, "height": height, "split": split, "objects": _pick(items),
                     "location": graph.get("location"), "weather": graph.get("weather")}
            rows.append(("gqa", f"images/{image_id}.jpg", json.dumps(value, ensure_ascii=False)))
            stats["gqa_indexed_" + split] += 1
        db.executemany("INSERT OR REPLACE INTO images VALUES(?,?,?)", rows)
        db.commit()
        del graphs


def build(vg_root, gqa_root, output=DEFAULT_INDEX):
    output = Path(output)
    temporary = output.with_suffix(".building")
    temporary.unlink(missing_ok=True)
    db = sqlite3.connect(temporary)
    db.execute("CREATE TABLE images(source TEXT, file TEXT, value TEXT, PRIMARY KEY(source, file))")
    db.execute("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT)")
    stats = Counter()
    build_gqa(db, stats, gqa_root, build_vg(db, stats, vg_root))
    db.execute("INSERT INTO meta VALUES('stats', ?)", (json.dumps(stats, sort_keys=True),))
    db.commit()
    db.close()
    temporary.replace(output)
    return dict(stats)


def lookup(source, file, index=DEFAULT_INDEX):
    if not Path(index).is_file():
        return None
    db = sqlite3.connect(f"file:{index}?mode=ro", uri=True)
    try:
        row = db.execute("SELECT value FROM images WHERE source=? AND file=?", (source, file)).fetchone()
    finally:
        db.close()
    return json.loads(row[0]) if row else None


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build the Visual Genome / GQA annotation index (read-only on the datasets).")
    parser.add_argument("--visual-genome", required=True, help="Visual Genome folder (annotations/, VG_100K/, VG_100K_2/)")
    parser.add_argument("--gqa", required=True, help="GQA folder (annotations/sceneGraphs.zip, images/)")
    parser.add_argument("--output", default=str(DEFAULT_INDEX))
    args = parser.parse_args()
    print(json.dumps(build(args.visual_genome, args.gqa, args.output), indent=2, sort_keys=True))
