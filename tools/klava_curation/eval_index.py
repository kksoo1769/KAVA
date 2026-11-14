"""Benchmark image index: exact hashes and 64-bit difference hashes of evaluation images (no model calls).

Benchmarks (VLMEvalKit LMUData) store re-encoded copies of public images (COCO, GQA, ...), so a byte hash
alone misses them. A candidate is treated as evaluation material when its sha256 matches, its file name is
cited by a benchmark row (image_path), or its dHash is within MAX_DISTANCE bits of any benchmark image.
dHash survives resizing and re-encoding but not crops, letterboxing or flips (measured: 2% crop 51%, 5% crop 3%). Blank-ish images collide easily; excluding them is the
safe direction.
"""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import os
from pathlib import Path
import sqlite3
import sys

HASH_VERSION = "dhash64-lanczos-jpegdraft64-v2"  # bump whenever dhash() changes; old indexes are refused
MAX_DISTANCE = 3  # 4 bands of 16 bits: any hash within 3 bits shares at least one band exactly
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif")


def dhash(image):
    """64-bit difference hash of a PIL image (grayscale 9x8, left/right gradients)."""
    from PIL import Image
    if image.format == "JPEG":
        image.draft("L", (64, 64))  # DCT-scaled decode: the hash only needs a tiny grayscale picture
    small = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = small.tobytes()  # one byte per pixel in mode L
    value = 0
    for row in range(8):
        for col in range(8):
            value = (value << 1) | (pixels[row * 9 + col] > pixels[row * 9 + col + 1])
    return value


def file_dhash(source):
    """dhash of an image file (path or binary file object), or None when it cannot be decoded."""
    return file_dhash_outcome(source)[0]


def file_dhash_outcome(source):
    """(dhash or None, whether that outcome belongs to the bytes): running out of memory says nothing about the file,
    so a cache must not remember it."""
    from PIL import Image
    try:
        with Image.open(source) as opened:
            return dhash(opened), True
    except MemoryError:
        return None, False
    except Exception:  # unreadable or a decompression bomb: never a candidate
        return None, True


FROM_FILE = object()  # matches(): no precomputed dhash, decode the file


def bands(value):
    return [(i, (value >> (16 * i)) & 0xFFFF) for i in range(4)]


def _schema(db):
    db.execute("CREATE TABLE IF NOT EXISTS images(sha TEXT, dhash INTEGER, source TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS bands(band INTEGER, value INTEGER, dhash INTEGER)")
    db.execute("CREATE INDEX IF NOT EXISTS bands_lookup ON bands(band, value)")
    db.execute("CREATE INDEX IF NOT EXISTS images_sha ON images(sha)")
    # File names that benchmark rows cite (GQA testdev "n<number>.jpg", MME, POPE_local): copies of the same
    # photo keep the name in their source dataset even when cropped or re-encoded.
    db.execute("CREATE TABLE IF NOT EXISTS names(name TEXT PRIMARY KEY)")


def _add(db, raw, source):
    from PIL import Image
    try:
        with Image.open(io.BytesIO(raw)) as opened:
            value = dhash(opened)
    except Exception:  # an undecodable benchmark entry has nothing to compare (counted by the caller)
        return False
    signed = value - (1 << 64) if value >= 1 << 63 else value  # SQLite integers are signed 64-bit
    db.execute("INSERT INTO images VALUES(?,?,?)", (hashlib.sha256(raw).hexdigest(), signed, source))
    db.executemany("INSERT INTO bands VALUES(?,?,?)", [(i, v, signed) for i, v in bands(value)])
    return True


def build(roots, output):
    """Index every image file under the roots and every base64 `image` cell of their TSV files."""
    csv.field_size_limit(sys.maxsize)
    output = Path(output)
    temporary = output.with_suffix(".building")
    temporary.unlink(missing_ok=True)
    db = sqlite3.connect(temporary)
    _schema(db)
    count, sources = 0, {}
    for root in roots:
        for current, _, files in os.walk(root, followlinks=True):
            for name in sorted(files):
                path = Path(current, name)
                if path.suffix.lower() in IMAGE_SUFFIXES:
                    stat = sources.setdefault(str(path.parent), {"files": 0, "indexed": 0, "failed": 0})
                    stat["files"] += 1
                    ok = _add(db, path.read_bytes(), str(path))
                    stat["indexed" if ok else "failed"] += 1
                    count += ok
                elif path.suffix.lower() == ".tsv":
                    stat = sources.setdefault(str(path), {"rows": 0, "image_cells": 0, "indexed": 0, "failed": 0, "names": 0})
                    with path.open(newline="", encoding="utf-8") as handle:
                        for row in csv.DictReader(handle, delimiter="\t"):
                            stat["rows"] += 1
                            for cited in (row.get("image_path") or "").replace("[", " ").replace("]", " ").replace("'", " ").replace(",", " ").split():
                                base = Path(cited).name
                                if len(Path(base).stem) >= 6 and any(c.isdigit() for c in base):
                                    stat["names"] += db.execute("INSERT OR IGNORE INTO names VALUES(?)", (base,)).rowcount
                            cell = row.get("image") or ""
                            if len(cell) > 256:  # short cells point at another row's image
                                stat["image_cells"] += 1
                                try:
                                    ok = _add(db, base64.b64decode(cell), f"{path}#{row.get('index')}")
                                except ValueError:
                                    ok = False
                                stat["indexed" if ok else "failed"] += 1
                                count += ok
            db.commit()
    db.execute("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT)")
    db.execute("INSERT INTO meta VALUES('roots', ?)", ("\n".join(map(str, roots)),))
    db.execute("INSERT INTO meta VALUES('images', ?)", (str(count),))
    db.execute("INSERT INTO meta VALUES('hash_version', ?)", (HASH_VERSION,))
    import json
    db.execute("INSERT INTO meta VALUES('sources', ?)", (json.dumps(sources, sort_keys=True),))
    db.commit()
    db.close()
    temporary.replace(output)
    failed = {k: v["failed"] for k, v in sources.items() if v["failed"]}
    if failed:  # a truncated download (e.g. an MD5 mismatch) must be visible, not silently skipped
        print("decode failures:", json.dumps(failed, ensure_ascii=False), file=sys.stderr)
    return count


class EvalIndex:
    def __init__(self, path):
        self.db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
        try:
            version = self.db.execute("SELECT value FROM meta WHERE key='hash_version'").fetchone()
        except sqlite3.OperationalError:
            version = None
        if not version or version[0] != HASH_VERSION:
            self.db.close()
            raise ValueError("benchmark index was built with another hash; rebuild it with eval_index")

    def close(self):
        self.db.close()

    def matches(self, path, sha=None, value=FROM_FILE):
        """True when the image equals or nearly equals a benchmark image.

        `value` is the file's file_dhash when the caller already has it (a candidate scan's digest cache)."""
        if sha and self.db.execute("SELECT 1 FROM images WHERE sha=? LIMIT 1", (sha,)).fetchone():
            return True
        if self.db.execute("SELECT 1 FROM names WHERE name=? LIMIT 1", (Path(path).name,)).fetchone():
            return True
        if value is FROM_FILE:
            value = file_dhash(path)
        if value is None:
            return True
        for band, part in bands(value):
            for (other,) in self.db.execute("SELECT dhash FROM bands WHERE band=? AND value=?", (band, part)):
                if bin((other & 0xFFFFFFFFFFFFFFFF) ^ value).count("1") <= MAX_DISTANCE:
                    return True
        return False


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build the benchmark image index (read-only on the benchmarks).")
    parser.add_argument("--root", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(build(args.root, args.output), "benchmark images indexed")
