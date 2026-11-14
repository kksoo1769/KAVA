"""Durable credit reservations; unknown remote effects retain their reservation."""
import json
from pathlib import Path
import sqlite3
import time
from .data import object_hash


class SearchNeedsReconciliation(RuntimeError):
    """An earlier identical query has an unknown remote effect; it must not be sent again automatically."""


class SearchBudgetExhausted(RuntimeError):
    """The durable cap was reached at reservation time: nothing was reserved or sent. Only this search's job is held
    (web_search_budget_exhausted), as when graph.execute_tools finds no credit before the search; concurrent jobs that
    passed that check together race for the last credits, and the loser must not pause the whole run."""


def _prepare(db):
    """Schema and WAL setup. Switching the journal mode and racing DDL can report "database is locked" at once,
    without honouring the busy timeout, when many workers open a new ledger together: retry briefly."""
    for attempt in range(100):
        try:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('PRAGMA synchronous=FULL')
            db.execute('CREATE TABLE IF NOT EXISTS searches(id TEXT PRIMARY KEY, status TEXT, started REAL, output TEXT, query_key TEXT)')
            columns = {row[1] for row in db.execute('PRAGMA table_info(searches)')}
            if 'query_key' not in columns:
                db.execute('ALTER TABLE searches ADD COLUMN query_key TEXT')
            # Every time, so a setup interrupted between ALTER and UPDATE never leaves NULL keys behind
            # (a NULL key would let a query with an unknown remote effect be resent).
            db.execute('UPDATE searches SET query_key=id WHERE query_key IS NULL')
            db.commit()
            db.execute('CREATE INDEX IF NOT EXISTS search_query_idx ON searches(query_key,started)')
            db.execute('CREATE TABLE IF NOT EXISTS credit_contract(id INTEGER PRIMARY KEY, cap INTEGER)')
            db.execute('CREATE TABLE IF NOT EXISTS credit_blocks(reason TEXT)')
            db.commit()
            return
        except sqlite3.OperationalError as exc:
            if 'locked' not in str(exc) and 'busy' not in str(exc):
                raise
            db.rollback()
            time.sleep(min(0.5, 0.01 * (attempt + 1)))
    raise sqlite3.OperationalError('tavily ledger stayed locked during setup')


def budgeted_search(path, limit, service, query, execute):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    key = object_hash([service, query])
    query_key = key
    with sqlite3.connect(path, timeout=30) as db:
        _prepare(db)
        db.execute('BEGIN IMMEDIATE')
        if db.execute('SELECT 1 FROM credit_blocks LIMIT 1').fetchone():
            from .journal import Paused
            raise Paused('usage_limit', 'tavily_usage_requires_reconciliation')
        cap = db.execute('SELECT cap FROM credit_contract WHERE id=1').fetchone()
        if cap is None:
            db.execute('INSERT INTO credit_contract VALUES(1,?)', (limit,))
        elif cap[0] != limit:
            raise ValueError('tavily_credit_contract_changed')
        prior = db.execute('SELECT status,started,output FROM searches WHERE query_key=? ORDER BY started DESC LIMIT 1', (query_key,)).fetchone()
        if prior:
            if prior[0] == 'completed' and time.time() - prior[1] < 86400:
                return {**json.loads(prior[2]), 'search_cache_reused': True, 'search_observed_at': prior[1]}
            if prior[0] != 'completed':
                # A crashed or failed request may have reached the provider: never resend the same query.
                # This blocks only this search (the item is held), not the whole run.
                raise SearchNeedsReconciliation('search_effect_requires_reconciliation')
            key = object_hash([key, time.time_ns()])
        used = db.execute('SELECT COUNT(*) FROM searches').fetchone()[0]
        if used >= limit:
            raise SearchBudgetExhausted('tavily_credit_budget_exhausted')
        started = time.time()
        db.execute('INSERT INTO searches VALUES(?,?,?,NULL,?)', (key, 'intent', started, query_key))
        db.commit()
    from .journal import Paused
    try:
        output = execute(query)
    except Paused as exc:
        if exc.status == 'usage_limit':
            with sqlite3.connect(path, timeout=30) as db:
                db.execute('INSERT INTO credit_blocks VALUES(?)', (str(exc),))
        raise
    except Exception:
        # The provider may have received the request: keep the reservation and mark it so the same
        # query is never resent automatically (see SearchNeedsReconciliation).
        with sqlite3.connect(path, timeout=30) as db:
            db.execute('UPDATE searches SET status=? WHERE id=?', ('failed', key))
        raise
    with sqlite3.connect(path, timeout=30) as db:
        db.execute('UPDATE searches SET status=?,output=? WHERE id=?', ('completed', json.dumps(output, ensure_ascii=False), key))
    return {**output, 'search_cache_reused': False, 'search_observed_at': started}


def remaining(path, limit):
    """Credits left under the durable cap (no network)."""
    path = Path(path)
    if not path.exists():
        return limit
    with sqlite3.connect("file:" + str(path) + "?mode=ro", uri=True, timeout=30) as db:
        try:
            used = db.execute('SELECT COUNT(*) FROM searches').fetchone()[0]
        except sqlite3.OperationalError:
            return limit
    return max(0, limit - used)
