"""Local audit-queue assignment (k=1 representatives or every row). Union byte-identical assets and known families first."""
from .data import object_hash


def select_representatives(corpus):
    db, cfg = corpus.db, corpus.config
    if cfg.representative_policy == "all_rows_v1":
        contract = {"policy": "all_rows_v1", "stage_priority": cfg.stage_priority,
                    "order": "already_judged_first,group_id,stage,row_sha,id", "fallbacks": 0}
    else:
        contract = {"policy": cfg.representative_policy, "stage_priority": cfg.stage_priority,
                    "order": "valid_structure,readable_image,row_sha,id", "fallbacks": 2}
    if corpus.meta("selection_complete"):
        if corpus.meta("selection_contract") != contract:
            raise ValueError("representative_selection_contract_changed")
        return corpus.meta("selection_summary")
    # Index interruption can rebuild this local stage without inference effects.
    parent = {}
    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for fam, sha in db.execute("SELECT family,sha FROM assets WHERE sha IS NOT NULL"):
        a, b = root("f:" + fam), root("h:" + sha)
        if a != b:
            parent[max(a, b)] = min(a, b)
    with db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS asset_groups(path TEXT PRIMARY KEY, group_id TEXT);
            CREATE INDEX IF NOT EXISTS asset_group_idx ON asset_groups(group_id);
            CREATE TABLE IF NOT EXISTS representative_candidates(ordinal INTEGER PRIMARY KEY, group_id TEXT, rank INTEGER);
            CREATE INDEX IF NOT EXISTS representative_group_idx ON representative_candidates(group_id,rank);
            CREATE TABLE IF NOT EXISTS audit_queue(seq INTEGER PRIMARY KEY, ordinal INTEGER UNIQUE, group_id TEXT);
            CREATE TABLE IF NOT EXISTS dispositions(ordinal INTEGER PRIMARY KEY, reason TEXT);
            DELETE FROM asset_groups; DELETE FROM representative_candidates;
            DELETE FROM audit_queue; DELETE FROM dispositions;
        """)
        db.executemany("INSERT INTO asset_groups VALUES(?,?)", (
            (path, root("f:" + fam)) for path, fam in db.execute("SELECT path,family FROM assets")))
        # Evaluation reservation propagates through both family and byte aliases.
        db.executescript("""
            DROP TABLE IF EXISTS reserved_groups;
            CREATE TABLE reserved_groups(group_id TEXT PRIMARY KEY);
            INSERT OR IGNORE INTO reserved_groups
              SELECT g.group_id FROM asset_groups g JOIN images i ON i.path=g.path WHERE i.split='evaluation';
        """)
        from .data import evaluation_path
        db.executemany("INSERT OR IGNORE INTO reserved_groups VALUES(?)", (
            (group,) for path, group in db.execute("SELECT path,group_id FROM asset_groups") if evaluation_path(path)))
        preferred = 2 if cfg.stage_priority == "prefer_stage2" else 1
        if cfg.representative_policy == "all_rows_v1":
            # Every row outside an evaluation group is judged on its own. Rows already judged (an imported
            # history) come first so the completed prefix stays contiguous; rows of one image stay adjacent.
            db.execute("""INSERT INTO audit_queue(ordinal,group_id)
                SELECT r.ordinal,COALESCE(g.group_id,'text:'||r.id) FROM corpus_rows r
                  LEFT JOIN asset_groups g ON g.path=r.image
                WHERE NOT EXISTS (SELECT 1 FROM reserved_groups e WHERE e.group_id=g.group_id)
                ORDER BY EXISTS(SELECT 1 FROM judgments j WHERE j.id=r.id) DESC,
                  COALESCE(g.group_id,'text:'||r.id),(r.stage=?) DESC,r.row_sha,r.id""", (preferred,))
            db.execute("""INSERT INTO dispositions SELECT r.ordinal,'evaluation_overlap'
                FROM corpus_rows r WHERE NOT EXISTS(SELECT 1 FROM audit_queue q WHERE q.ordinal=r.ordinal)""")
            summary = {"representative_rows": db.execute("SELECT COUNT(*) FROM audit_queue").fetchone()[0],
                "deterministic_dispositions": db.execute("SELECT COUNT(*) FROM dispositions").fetchone()[0],
                "selection_contract_sha256": object_hash(contract), "fallback_limit": 0,
                "scope": "semantic audit of every non-evaluation row; evaluation-group rows deterministically disposed"}
            corpus.set_meta("selection_contract", contract)
            corpus.set_meta("selection_summary", summary)
            corpus.set_meta("selection_complete", True)
            return summary
        db.execute("""INSERT INTO representative_candidates
            SELECT ordinal,group_id,ranking FROM (
              SELECT r.ordinal,COALESCE(g.group_id,'text:'||r.id) AS group_id,
                ROW_NUMBER() OVER (PARTITION BY COALESCE(g.group_id,'text:'||r.id)
                  ORDER BY (r.stage=?) DESC,
                    (json_array_length(r.errors)=0 AND a.error IS NULL) DESC,r.row_sha,r.id) AS ranking
              FROM corpus_rows r LEFT JOIN asset_groups g ON g.path=r.image
                LEFT JOIN assets a ON a.path=r.image
              WHERE NOT EXISTS (SELECT 1 FROM reserved_groups e WHERE e.group_id=g.group_id)
            )""", (preferred,))
        # A fallback stays within the primary's Stage; never move a family across Stages.
        db.execute("""DELETE FROM representative_candidates WHERE ordinal IN (
            SELECT c.ordinal FROM representative_candidates c JOIN corpus_rows r ON r.ordinal=c.ordinal
              JOIN representative_candidates p ON p.group_id=c.group_id AND p.rank=1
              JOIN corpus_rows primary_row ON primary_row.ordinal=p.ordinal
            WHERE r.stage!=primary_row.stage)""")
        db.execute("INSERT INTO audit_queue(ordinal,group_id) SELECT ordinal,group_id FROM representative_candidates WHERE rank=1 ORDER BY group_id")
        db.execute("""INSERT INTO dispositions SELECT r.ordinal,
            CASE WHEN EXISTS(SELECT 1 FROM asset_groups g JOIN reserved_groups e ON e.group_id=g.group_id WHERE g.path=r.image)
              THEN 'evaluation_overlap' ELSE 'not_selected_k1' END
            FROM corpus_rows r WHERE NOT EXISTS(SELECT 1 FROM audit_queue q WHERE q.ordinal=r.ordinal)""")
        summary = {"representative_rows": db.execute("SELECT COUNT(*) FROM audit_queue").fetchone()[0],
            "deterministic_dispositions": db.execute("SELECT COUNT(*) FROM dispositions").fetchone()[0],
            "selection_contract_sha256": object_hash(contract), "fallback_limit": 2,
            "scope": "semantic audit of representatives; deterministic disposition of remaining rows"}
        corpus.set_meta("selection_contract", contract)
        corpus.set_meta("selection_summary", summary)
        corpus.set_meta("selection_complete", True)
    return summary


def promote_fallbacks(corpus, rows, outcomes, audits):
    """Content rejection may select another row; uncertain effects never cause retries."""
    db = corpus.db
    if corpus.config.representative_policy == "all_rows_v1":
        return  # every row is already queued; there is nothing to promote
    accepted = {r for result in outcomes.values() if result['status'] == 'approved'
                for r in result['job'].get('source_ids', [s['row_id'] for s in result['job'].get('sources', [])])}
    failures = {r for result in outcomes.values() if result.get('failure')
                for r in result['job'].get('source_ids', [s['row_id'] for s in result['job'].get('sources', [])])}
    for row in rows:
        if row['row_id'] in accepted or row['row_id'] in failures or audits[row['row_id']].get('audit_completed') is False:
            continue
        group = db.execute("SELECT group_id FROM audit_queue WHERE ordinal=?", (row['ordinal'],)).fetchone()[0]
        seq = row['queue_seq']
        if db.execute('SELECT 1 FROM audit_queue WHERE group_id=? AND seq>? LIMIT 1', (group, seq)).fetchone():
            # Batch commit may be replayed after its graph checkpoint was lost.
            # An already promoted fallback is an effect, not another promotion.
            continue
        attempts = db.execute("SELECT COUNT(*) FROM audit_queue WHERE group_id=?", (group,)).fetchone()[0]
        if attempts >= 3:
            continue
        candidate = db.execute("""SELECT ordinal FROM representative_candidates c WHERE group_id=?
            AND NOT EXISTS(SELECT 1 FROM audit_queue q WHERE q.ordinal=c.ordinal) ORDER BY rank LIMIT 1""", (group,)).fetchone()
        if candidate:
            db.execute("INSERT INTO audit_queue(ordinal,group_id) VALUES(?,?)", (candidate[0], group))
            db.execute("DELETE FROM dispositions WHERE ordinal=?", candidate)
