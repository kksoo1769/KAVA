"""Shared cache of what a candidate scan learns from an image file: sha256, PIL verify and the benchmark dhash.

Every synthesis run walks the same source roots, and decoding each file for the benchmark dhash took most of the
plan node (hours per run). A row describes the bytes at one real path and is used only while the file keeps
its size, mtime_ns, inode and ctime_ns under the same decoder versions; any other file is read again (a copy that
keeps size and mtime, e.g. `cp -p`, still changes the inode or ctime). Several runs scan at once,
so the file is WAL with a busy timeout and batched write transactions. No model calls.
"""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
from itertools import batched
import json
import os
from pathlib import Path
import sqlite3
from typing import NamedTuple

import PIL
from PIL import features

from .eval_index import HASH_VERSION, file_dhash_outcome

TABLE = "files_v2"  # a new layout gets a new table, so runs frozen at different versions can share the file
SCAN_WORKERS = 4  # reads, hashing and decoding release the GIL; the host is shared with live runs
CHUNK = 64
# verify() and dhash() outcomes can change with Pillow and its codecs; the sha256 never does.
DECODER = "pillow-{} jpeg-{} zlib-{} zlib-ng-{} webp-{}".format(
    PIL.__version__, *(features.version(f) for f in ("libjpeg_turbo", "zlib", "zlib_ng", "webp")))


class Facts(NamedTuple):
    sha: str
    verified: bool
    dhash: int | None  # file_dhash: None when the file cannot be decoded (a benchmark match)
    error: Exception | None = None  # verify raised something other than OSError/ValueError


def _signed(value):
    return value - (1 << 64) if value is not None and value >= 1 << 63 else value  # SQLite integers are signed


class DigestCache:
    """Real path -> (size, mtime_ns, sha, verified, decoder, dhash, dhash_version, ino, ctime_ns) in one shared SQLite file."""

    # The cache never changes a scan's result, only its speed: a corrupt, locked or unreadable cache file turns it
    # off for the rest of the scan (`error` says why) instead of failing the plan.
    def __init__(self, path):
        self.path, self.db, self.error = Path(path), None, None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(self.path, timeout=60)
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=NORMAL")  # a lost write only means reading that file again
            # dhash_version is NULL when the dhash was never computed (a seeded row); dhash NULL with a version means
            # the file could not be decoded.
            self.db.execute(f"""CREATE TABLE IF NOT EXISTS {TABLE}(path TEXT PRIMARY KEY, size INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL, sha TEXT NOT NULL, verified INTEGER NOT NULL, decoder TEXT NOT NULL,
                dhash INTEGER, dhash_version TEXT, ino INTEGER NOT NULL, ctime_ns INTEGER NOT NULL) WITHOUT ROWID""")  # long real paths are stored once
            self.db.commit()
        except (sqlite3.Error, OSError) as exc:
            self.disable(exc)

    def disable(self, exc):
        self.error = f"{type(exc).__name__}: {exc}"
        if self.db is not None:
            try:
                self.db.close()
            except sqlite3.Error:
                pass
        self.db = None

    def lookup(self, paths):
        paths = list(paths)
        if self.db is None or not paths:
            return {}
        try:
            return {row[0]: row[1:] for row in self.db.execute(
                f"SELECT * FROM {TABLE} WHERE path IN (" + ",".join("?" * len(paths)) + ")", paths)}
        except sqlite3.Error as exc:
            self.disable(exc)
            return {}

    def store(self, rows):
        if rows and self.db is not None:
            try:
                with self.db:
                    self.db.executemany(f"INSERT OR REPLACE INTO {TABLE} VALUES(?,?,?,?,?,?,?,?,?,?)", rows)
            except sqlite3.Error as exc:
                self.disable(exc)

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None


def _verify(raw):
    """(verified, error) as the scan's Image.open(path).verify() would end on these bytes."""
    from PIL import Image
    try:
        with Image.open(io.BytesIO(raw)) as image:
            image.verify()
        return True, None
    except (OSError, ValueError):
        return False, None
    except Exception as exc:  # the sequential scan let it propagate; raised again where the scan reaches the file
        return False, exc


def file_facts(path, row=None, need_dhash=True):
    """(Facts of the bytes now at `path`, row to store or None); (None, None) when the file cannot be read.

    `row` is this path's cached row: while size, mtime_ns, inode and ctime_ns are unchanged the file is not opened at all."""
    try:
        stat = os.stat(path)
        same = row is not None and (row[0], row[1], row[7], row[8], row[4]) == (
            stat.st_size, stat.st_mtime_ns, stat.st_ino, stat.st_ctime_ns, DECODER)
        if same and (row[6] == HASH_VERSION or not need_dhash):
            dhash = row[5] & 0xFFFFFFFFFFFFFFFF if row[5] is not None else None
            return Facts(row[2], bool(row[3]), dhash), None
        with open(path, "rb") as handle:
            stat = os.fstat(handle.fileno())
            raw = handle.read()
    except OSError:
        return None, None
    if same and (row[0], row[1], row[7], row[8]) == (stat.st_size, stat.st_mtime_ns, stat.st_ino, stat.st_ctime_ns):
        # only the dhash is missing (seeded) or outdated
        sha, (verified, error) = row[2], (bool(row[3]), None)
    else:
        sha, (verified, error) = hashlib.sha256(raw).hexdigest(), _verify(raw)
    dhash, settled = file_dhash_outcome(io.BytesIO(raw)) if need_dhash else (None, True)
    facts = Facts(sha, verified, dhash, error)
    if error is not None or not settled:
        return facts, None
    return facts, (str(path), stat.st_size, stat.st_mtime_ns, sha, int(verified), DECODER, _signed(dhash),
                   HASH_VERSION if need_dhash else None, stat.st_ino, stat.st_ctime_ns)


def deferred(function, *args):
    """function(*args), or the exception it raised, so a check computed ahead fails only where the scan reaches it."""
    try:
        return function(*args)
    except Exception as exc:
        return exc


def outcome(value):
    if isinstance(value, Exception):
        raise value
    return value


def scan(items, compute, cache=None, workers=SCAN_WORKERS, chunk=CHUNK):
    """(item, result) for each item, in item order; compute(item, cached row of item[0]) -> (result, row to store).

    With workers > 1 the next chunks are computed ahead on threads, one task per chunk (a cache hit is too small
    to pay for a future of its own), and taken back in submission order; the caller still makes every
    order-dependent decision (duplicates, families) one item at a time. An exception is raised at its own item."""
    pool = ThreadPoolExecutor(workers) if workers > 1 else None
    window, rows = deque(), []

    def run(batch, known):
        return [deferred(compute, item, known.get(item[0])) for item in batch]

    def drain():
        batch, results = window.popleft()
        for item, value in zip(batch, results.result() if pool else results):
            result, row = outcome(value)
            if row is not None:
                rows.append(row)
            yield item, result
        if cache is not None and len(rows) >= 1024:
            cache.store(rows)
            rows.clear()

    try:
        for batch in batched(items, chunk):
            known = cache.lookup(item[0] for item in batch) if cache is not None else {}
            window.append((batch, pool.submit(run, batch, known) if pool else
                           map(lambda item, known=known: compute(item, known.get(item[0])), batch)))
            if len(window) > 2 * workers:  # keep every worker busy while the caller consumes
                yield from drain()
        while window:
            yield from drain()
        if cache is not None:
            cache.store(rows)
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)


def seed_from_run(cache_path, inventory, scan_started):
    """Fill the cache from a finished synthesis run's non-reused candidates (their sha256 is known, verify passed).

    Only files whose current mtime_ns and ctime_ns are older than that run's scan start are seeded, so the stored hash is the hash
    of the current bytes. The dhash is not in the candidates table: the next scan still reads these files once."""
    if scan_started.tzinfo is None:
        raise ValueError("scan_start_needs_a_timezone")
    before = int(scan_started.timestamp()) * 10 ** 9
    source = sqlite3.connect(f"file:{Path(inventory).resolve()}?mode=ro", uri=True)
    cache = DigestCache(cache_path)
    counts, rows = Counter(), []
    try:
        complete = source.execute("SELECT value FROM corpus_meta WHERE key='candidates_complete'").fetchone()
        if not complete or not json.loads(complete[0]):
            raise ValueError("source_candidates_incomplete")

        def flush():
            # An existing row for the same bytes (it may hold the dhash) is kept.
            with cache.db:
                counts["seeded"] += cache.db.executemany(f"""INSERT INTO {TABLE} VALUES(?,?,?,?,1,?,NULL,NULL,?,?)
                    ON CONFLICT(path) DO UPDATE SET size=excluded.size, mtime_ns=excluded.mtime_ns, sha=excluded.sha,
                    verified=1, decoder=excluded.decoder, dhash=NULL, dhash_version=NULL, ino=excluded.ino,
                    ctime_ns=excluded.ctime_ns
                    WHERE ({TABLE}.size, {TABLE}.mtime_ns, {TABLE}.ino, {TABLE}.ctime_ns, {TABLE}.decoder) !=
                          (excluded.size, excluded.mtime_ns, excluded.ino, excluded.ctime_ns, excluded.decoder)""",
                    rows).rowcount
            rows.clear()

        for (payload,) in source.execute("SELECT payload FROM candidates WHERE id NOT LIKE 'reuse:%'"):
            candidate = json.loads(payload)
            try:
                stat = os.stat(candidate["image"])
            except OSError:
                counts["missing"] += 1
                continue
            if stat.st_mtime_ns >= before or stat.st_ctime_ns >= before:  # changed (or replaced) since the scan
                counts["modified_since_scan_start"] += 1
                continue
            rows.append((candidate["image"], stat.st_size, stat.st_mtime_ns, candidate["image_sha256"], DECODER,
                         stat.st_ino, stat.st_ctime_ns))
            if len(rows) >= 1000:
                flush()
        flush()
    finally:
        source.close()
        cache.close()
    return dict(counts)


if __name__ == "__main__":
    import argparse
    from datetime import datetime
    parser = argparse.ArgumentParser(description="Seed the shared digest cache from a finished synthesis run (no model calls).")
    parser.add_argument("--cache", required=True, help="image-digests.sqlite next to the approval registry")
    parser.add_argument("--inventory", required=True, help="finished run's inventory.sqlite (read-only)")
    parser.add_argument("--scan-started", required=True, help="that run's candidate scan start, ISO 8601 with offset")
    args = parser.parse_args()
    print(json.dumps(seed_from_run(args.cache, args.inventory, datetime.fromisoformat(args.scan_started))))
