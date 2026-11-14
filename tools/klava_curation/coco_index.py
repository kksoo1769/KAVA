"""Compact COCO 2017 ground truth (objects with boxes, captions) keyed by image file (no model calls).

The raw instances files are hundreds of MB; annotations.annotation_for reads this small SQLite index instead.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sqlite3

DEFAULT_INDEX = Path.home() / ".local/state/klava-curation/coco-annotations.sqlite"
SPLITS = ("train2017", "val2017")


def index_path(directory=None):
    """The index in Config.annotation_index_dir, or the default one under the home directory."""
    return Path(directory) / DEFAULT_INDEX.name if directory else DEFAULT_INDEX


def build(annotations_dir, output=DEFAULT_INDEX):
    annotations_dir, output = Path(annotations_dir), Path(output)
    temporary = output.with_suffix(".building")
    temporary.unlink(missing_ok=True)
    db = sqlite3.connect(temporary)
    db.execute("CREATE TABLE images(split TEXT, file_name TEXT, value TEXT, PRIMARY KEY(split, file_name))")
    count = 0
    for split in SPLITS:
        instances = json.loads((annotations_dir / f"instances_{split}.json").read_text())
        captions = json.loads((annotations_dir / f"captions_{split}.json").read_text())
        names = {c["id"]: c["name"] for c in instances["categories"]}
        objects, texts = defaultdict(list), defaultdict(list)
        for a in instances["annotations"]:
            objects[a["image_id"]].append(a)
        for a in captions["annotations"]:
            texts[a["image_id"]].append(" ".join(a["caption"].split()))
        rows = []
        for image in instances["images"]:
            width, height = image["width"], image["height"]
            items = []
            for a in sorted(objects[image["id"]], key=lambda a: -a["area"]):
                x, y, w, h = a["bbox"]
                items.append({"category": names[a["category_id"]], "crowd": bool(a.get("iscrowd")),
                              "bbox": [round(max(0.0, x / width), 3), round(max(0.0, y / height), 3),
                                       round(min(1.0, (x + w) / width), 3), round(min(1.0, (y + h) / height), 3)]})
            rows.append((split, image["file_name"], json.dumps(
                {"width": width, "height": height, "objects": items, "captions": texts[image["id"]]}, ensure_ascii=False)))
        db.executemany("INSERT INTO images VALUES(?,?,?)", rows)
        db.commit()
        count += len(rows)
        del instances, captions
    db.close()
    temporary.replace(output)
    return count


def lookup(split, file_name, index=DEFAULT_INDEX):
    if not Path(index).is_file():
        return None
    db = sqlite3.connect(f"file:{index}?mode=ro", uri=True)
    try:
        row = db.execute("SELECT value FROM images WHERE split=? AND file_name=?", (split, file_name)).fetchone()
    finally:
        db.close()
    return json.loads(row[0]) if row else None


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build the compact COCO 2017 annotation index (read-only on COCO).")
    parser.add_argument("--annotations", required=True, help="COCO annotations folder (instances_*.json, captions_*.json)")
    parser.add_argument("--output", default=str(DEFAULT_INDEX))
    args = parser.parse_args()
    print(build(args.annotations, args.output), "COCO images indexed")
