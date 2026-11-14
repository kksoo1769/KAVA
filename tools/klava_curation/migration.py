"""Offline transfer to a new implementation-bound run; never dispatch models."""
import ast
import json
from pathlib import Path
import sqlite3
import shutil

from . import model_registry
from .contracts import Audit, Config, CRITERIA_VERSION, PROMPTS, Taxonomy, served_models
from .data import digest, encode, save, object_hash
from .full import FullEngine


def definitions(path):
    tree = ast.parse(Path(path).read_text())
    values, nodes = {}, {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ("PROMPTS", "BASE", "KOREAN_STYLE"):
                    values[target.id] = ast.literal_eval(node.value)
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            nodes[node.name] = node
    return values, nodes


def source_roles(binding):
    """The source run's role -> [model, effort], from its bound model registry."""
    return {role: list(pair) for role, pair in binding["model_registry"]["roles"].items()}


def same_model(binding, config, role):
    """The source run's model for `role` is the current one: the same pair and the same identity (checkpoint, precision,
    effort fields, limits)."""
    models = model_registry.of(config)
    pair = list(models.pair(role))
    if source_roles(binding).get(role) != pair:
        return False
    return model_registry.same_identity(binding["model_registry"]["models"].get(pair[0]), models, *pair)


def context_values(code):
    """BASE and KOREAN_STYLE of a code copy (instructions.py)."""
    return definitions(Path(code) / "instructions.py")[0]


def compatible_history(binding, config, allow_loader_change):
    """Scope of a historical import: the same corpus, instruction and criteria; any model arrangement.

    The judgments stay valid as records of what the source run's own models decided (checked against the source run's
    bound registry, and receipts against the current registry's entries, historical ones included).
    Only k=1 -> all rows may change the queue; nothing partial is reused.
    """
    if binding["criteria"] != CRITERIA_VERSION:
        raise ValueError("migration_criteria_or_loader_changed")
    if binding["loader_sha256"] != digest(Path(config.repo_root) / "src/kava/data/vlm.py") and not allow_loader_change:
        raise ValueError("migration_criteria_or_loader_changed")
    if binding.get("tooling_sha256") != digest(Path(config.repo_root) / "src/kava/tooling.py") and not allow_loader_change:
        raise ValueError("migration_tooling_changed")
    template = Path(config.repo_root) / "src/kava/data/klava_chat_template.jinja"
    if binding.get("template_sha256") != (digest(template) if template.exists() else None) and not allow_loader_change:
        raise ValueError("migration_template_changed")
    for key in ("manifests", "data_root", "image_families", "audit_instruction", "stage_priority"):
        if binding["config"].get(key) != config.model_dump().get(key):
            raise ValueError("migration_scope_changed:" + key)
    before, after = binding["config"].get("representative_policy"), config.representative_policy
    if before != after and (before, after) != ("k1_hash_v1", "all_rows_v1"):
        raise ValueError("migration_scope_changed:representative_policy")


def compatible_source(binding, source_code, config, allow_loader_change=False, historical=False):
    source_code = Path(source_code)
    for name, sha in binding["code"].items():
        if digest(source_code / name) != sha:
            raise ValueError("migration_source_code_not_bound:" + name)
    if historical:
        return compatible_history(binding, config, allow_loader_change)
    current = Path(__file__).parent
    old_values, old_nodes = definitions(source_code / "contracts.py")
    new_values, new_nodes = definitions(current / "contracts.py")
    if not same_model(binding, config, "audit") or old_values["PROMPTS"]["audit"] != PROMPTS["audit"]:
        raise ValueError("migration_audit_criteria_changed")
    for name in ("Strict", "Audit", "Assessment", "Taxonomy", "role_prompt"):
        if ast.dump(old_nodes[name]) != ast.dump(new_nodes[name]):
            raise ValueError("migration_audit_contract_changed:" + name)
    old_values, new_values = context_values(source_code), context_values(current)
    if any(old_values[name] != new_values[name] for name in ("BASE", "KOREAN_STYLE")):
        raise ValueError("migration_worker_context_changed")
    _, old_nodes = definitions(source_code / "graph.py")
    _, new_nodes = definitions(current / "graph.py")
    old_fn = next(n for n in old_nodes["Engine"].body if isinstance(n, ast.FunctionDef) and n.name == "worker_context")
    new_fn = next(n for n in new_nodes["Engine"].body if isinstance(n, ast.FunctionDef) and n.name == "worker_context")
    if ast.dump(old_fn) != ast.dump(new_fn):
        raise ValueError("migration_original_task_context_changed")
    if binding["criteria"] != CRITERIA_VERSION:
        raise ValueError("migration_criteria_or_loader_changed")
    # A loader/tooling change (e.g. multi-image tool rows) is allowed only on explicit request:
    # the offline gate re-checks every partial candidate label with the new loader and export
    # re-checks every approved row, so no old label result is trusted silently.
    if binding["loader_sha256"] != digest(Path(config.repo_root) / "src/kava/data/vlm.py") and not allow_loader_change:
        raise ValueError("migration_criteria_or_loader_changed")
    if binding.get("tooling_sha256") != digest(Path(config.repo_root) / "src/kava/tooling.py") and not allow_loader_change:
        raise ValueError("migration_tooling_changed")
    template = Path(config.repo_root) / "src/kava/data/klava_chat_template.jinja"
    if binding.get("template_sha256") != (digest(template) if template.exists() else None) and not allow_loader_change:
        raise ValueError("migration_template_changed")
    for key in ("manifests", "data_root", "image_families", "audit_instruction", "new_image_limit", "max_calls", "model_seconds", "stage_priority", "representative_policy", "text_audit_batch_size"):
        if binding["config"].get(key) != config.model_dump().get(key):
            raise ValueError("migration_scope_changed:" + key)


def backup(source, destination):
    with sqlite3.connect("file:" + str(source) + "?mode=ro", uri=True) as src:
        with sqlite3.connect(destination) as dst:
            src.backup(dst)


def audit_receipt(old, assessment, archive, folder='inherited-audits'):
    """Resolve the original completed receipt across any number of transfers.

    Store inherited receipts in a separate archive ledger, so final approval
    proofs survive without counting reused effects as new calls. Also used for
    the draft/review proofs of imported results (folder 'inherited-results').
    """
    identity = assessment['call_id']
    direct = old.execute('SELECT id,node,request,status,started,elapsed,response,error FROM calls WHERE id=?', (identity,)).fetchone()
    candidates = [(None, direct)] if direct else []
    candidates.extend((row[0], row[1:]) for row in old.execute(
        'SELECT origin,id,node,request,status,started,elapsed,response,error FROM prior_calls WHERE id=?', (identity,)))
    matches = []
    for origin, row in candidates:
        if row[3] != 'completed' or not row[6]:
            continue
        response = json.loads(row[6])
        if response.get('thread_id') != assessment.get('thread_id'):
            continue
        matches.append((origin, row))
    if not matches:
        raise ValueError('migration_completed_%s_receipt_missing:' % ('audit' if folder == 'inherited-audits' else 'result') + identity)
    if len({encode([row[2], row[3], row[6]]) for _, row in matches}) != 1:
        raise ValueError('migration_completed_audit_receipt_ambiguous:' + identity)
    origin, row = next((item for item in matches if item[0] is None), matches[0])
    if origin is None:
        return row[2], row[3], row[6], archive
    receipts = archive / folder
    receipts.mkdir(exist_ok=True)
    with sqlite3.connect(receipts / 'journal.sqlite') as db:
        db.execute('CREATE TABLE IF NOT EXISTS calls(id TEXT PRIMARY KEY,node TEXT,request TEXT,status TEXT,started REAL,elapsed REAL,response TEXT,error TEXT)')
        db.execute('CREATE TABLE IF NOT EXISTS origins(id TEXT,origin TEXT,PRIMARY KEY(id,origin))')
        saved = db.execute('SELECT request,response FROM calls WHERE id=?', (identity,)).fetchone()
        if saved and saved != (row[2], row[6]):
            raise ValueError('migration_inherited_audit_receipt_collision:' + identity)
        db.execute('INSERT OR IGNORE INTO calls VALUES(?,?,?,?,?,?,?,?)', row)
        db.executemany('INSERT OR IGNORE INTO origins VALUES(?,?)', [(identity, o) for o, _ in matches if o])
    return row[2], row[3], row[6], receipts


def unreviewed_audit_receipt(old, assessment, archive):
    """Preserve an audit failure as a hold, never as a completed judgment."""
    identity = assessment['call_id']
    failure = assessment.get('failure', {})
    if failure.get('call_id') != identity or failure.get('role') != 'audit' or failure.get('automatic_retry') is not False:
        raise ValueError('migration_unreviewed_audit_failure_invalid:' + identity)
    status = failure.get('status')
    if status not in ('intent', 'uncertain', 'failed', 'completed'):
        raise ValueError('migration_unreviewed_audit_status_invalid:' + identity)
    direct = old.execute('SELECT id,node,request,status,started,elapsed,response,error FROM calls WHERE id=?', (identity,)).fetchone()
    candidates = [(None, direct)] if direct else []
    candidates.extend((r[0], r[1:]) for r in old.execute(
        'SELECT origin,id,node,request,status,started,elapsed,response,error FROM prior_calls WHERE id=?', (identity,)))
    matches = [(origin, row) for origin, row in candidates
        if row[3] == status and json.loads(row[2]).get('role') == 'audit']
    if not matches or len({encode([r[2], r[3], r[6]]) for _, r in matches}) != 1:
        raise ValueError('migration_unreviewed_audit_receipt_missing_or_ambiguous:' + identity)
    origin, row = next((r for r in matches if r[0] is None), matches[0])
    if origin is None:
        return row[2], row[3], row[6], archive
    receipts = archive / 'inherited-audit-failures'
    receipts.mkdir(exist_ok=True)
    with sqlite3.connect(receipts / 'journal.sqlite') as db:
        db.execute('CREATE TABLE IF NOT EXISTS calls(id TEXT PRIMARY KEY,node TEXT,request TEXT,status TEXT,started REAL,elapsed REAL,response TEXT,error TEXT)')
        saved = db.execute('SELECT request,status,response FROM calls WHERE id=?', (identity,)).fetchone()
        if saved and saved != (row[2], row[3], row[6]):
            raise ValueError('migration_inherited_audit_failure_collision:' + identity)
        db.execute('INSERT OR IGNORE INTO calls VALUES(?,?,?,?,?,?,?,?)', row)
    return row[2], row[3], row[6], receipts


def historical_result_receipts(engine, old, archive, binding, used):
    """Approved results of a historical source: copy each proof's completed receipt into the archive.

    Earlier run folders may be gone; the receipt is found in the source journal (calls or inherited prior_calls),
    must match the thread, the source run's model for its role and the registry entry of the model that answered, and
    is stored under archive/inherited-results so the result's receipt_work points at a file that exists.
    """
    models = source_roles(binding)
    registry = model_registry.of(engine.config)
    resolved = {}
    for identity, payload in engine.corpus.db.execute("SELECT id,payload FROM results WHERE status='approved'").fetchall():
        result = json.loads(payload)
        if result.get("approval_reuse"):
            continue  # reused from the approval registry: its proofs live with the registry, not in this journal
        for key in ("draft", "independent_review"):
            proof = result.get(key) or {}
            if not proof.get("call_id") or proof.get("approval_reuse"):
                continue
            effect = audit_receipt(old, proof, archive, folder='inherited-results')
            request, response = json.loads(effect[0]), json.loads(effect[2])
            # The source run's model for the role, or the model an earlier historical import recorded.
            allowed = {models[request["role"]][0], (proof.get("historical_model") or [None])[0]}
            served, valid = (request["model"][0], None), request["model"][0] in allowed
            if not valid or response.get("status") != "completed":
                raise ValueError("migration_result_receipt_invalid:" + proof["call_id"])
            used.add(served[0])
            if binding["live"] and not registry.accepts(served[0], response):
                # The model (and its provider and account kind) must be a registry entry, historical ones included.
                raise ValueError("migration_requires_managed_model_receipts:" + str(served[0]))
            resolved[(identity, key)] = (str(effect[3]), list(request["model"]) if list(request["model"]) != list(registry.pair(request["role"])) else None)
    return resolved


def preserve_partial_effects(engine, old, binding, source_work, source_code, archive, used):
    """Keep job/revision identities independent of a changed batch boundary.

    Reuse requires the complete, identical request at invocation time. An
    ambiguous job/revision stays quarantined even if its request changes.
    Tool-bearing partial batches need a separate receipt/continuation transfer.
    """
    inherited_table = old.execute("SELECT 1 FROM sqlite_master WHERE name='migrated_effects'").fetchone()
    inherited_count = old.execute('SELECT COUNT(*) FROM migrated_effects').fetchone()[0] if inherited_table else 0
    if old.execute("SELECT COUNT(*) FROM calls WHERE json_extract(request,'$.role') IN ('draft','review')").fetchone()[0] == 0 and not inherited_count:
        return {'mapped': 0, 'completed': 0, 'quarantined': 0}
    current = Path(__file__).parent
    old_values, old_contracts = definitions(Path(source_code) / 'contracts.py')
    new_values, new_contracts = definitions(current / 'contracts.py')
    # Only the roles whose effects are reused; supervisor/retrospective/judgment roles may differ.
    if (any(not same_model(binding, engine.config, role) for role in ('draft', 'review'))
            or any(old_values['PROMPTS'].get(role) != new_values['PROMPTS'].get(role) for role in ('draft', 'review'))):
        raise ValueError('migration_partial_model_or_prompt_changed')
    for name in ('Draft', 'Review', 'Turn', 'ToolCall'):
        if name in old_contracts or name in new_contracts:
            if ast.dump(old_contracts[name]) != ast.dump(new_contracts[name]):
                raise ValueError('migration_partial_schema_changed:' + name)
    for filename, cls, methods in (
        ('graph.py', 'Engine', ('draft','continue_draft','execute_tools','check','review','aggregate','worker_context','source_evidence','call')),
        ('full.py', 'CorpusBatch', ('inspect','setup','aggregate')),
    ):
        _, before = definitions(Path(source_code) / filename)
        _, after = definitions(current / filename)
        for name in methods:
            fn = lambda nodes: next(n for n in nodes[cls].body if isinstance(n, ast.FunctionDef) and n.name == name)
            if ast.dump(fn(before)) != ast.dump(fn(after)):
                raise ValueError('migration_partial_behavior_changed:' + name)
    for name in ('data.py', 'labels.py', 'tool_support.py', 'efficiency.py'):
        if digest(Path(source_code) / name) != digest(current / name):
            raise ValueError('migration_partial_contract_changed:' + name)
    # The registry path may differ: the draft and review models were compared above.
    exempt = {'batch_size', 'concurrency', 'persistent_workers', 'failure_policy', 'repo_root', 'model_registry'}
    exempt |= {k for k in Config.model_fields if k.startswith(('supervision_', 'retrospective_'))}
    for key, value in engine.config.model_dump().items():
        # A field added after the source run was bound counts as its default there. Bindings hold JSON (lists, not tuples).
        before = binding['config'].get(key, Config.model_fields[key].get_default(call_default_factory=True))
        if key not in exempt and json.loads(encode(before)) != json.loads(encode(value)):
            raise ValueError('migration_partial_config_changed:' + key)
    if old.execute("SELECT COUNT(*) FROM artifacts WHERE kind='host_tool_observations'").fetchone()[0]:
        raise ValueError('migration_partial_tools_require_separate_transfer')
    mapping = {}
    for path in source_work.glob('batches/*/jobs.json'):
        namespace = path.parent.name
        for job in json.loads(path.read_text()):
            for revision in range(binding['config']['max_revisions'] + 1):
                key = [job['id'], revision]
                for role in ('draft', 'review'):
                    identity = object_hash([role, [namespace, key]])[:32]
                    mapping[identity] = object_hash([role, key])
    counts = {'mapped': 0, 'completed': 0, 'quarantined': 0}
    for identity, request, status, response in old.execute("SELECT id,request,status,response FROM calls WHERE json_extract(request,'$.role') IN ('draft','review')"):
        if identity not in mapping:
            raise ValueError('migration_partial_call_identity_unmapped:' + identity)
        if response and status == 'completed':
            receipt = json.loads(response)
            req = json.loads(request)
            if receipt.get('status') != 'completed' or receipt.get('call_id') != identity:
                raise ValueError('migration_partial_receipt_invalid:' + identity)
            pair = (receipt.get('model'), receipt.get('effort'))
            used.add(pair[0])
            if binding['live'] and (pair not in served_models(req['model'])
                                    or not model_registry.of(engine.config).accepts(pair[0], receipt)):
                raise ValueError('migration_partial_managed_receipt_invalid:' + identity)
            output = json.loads(receipt['output'])
            if any(t.get('tool_calls') for t in output.get('conversations', [])):
                raise ValueError('migration_partial_tools_require_separate_transfer')
        engine.journal.db.execute('INSERT INTO migrated_effects VALUES(?,?,?,?,?,?)',
            (mapping[identity], identity, request, status, response, str(archive)))
        counts['mapped'] += 1
        counts['completed'] += status == 'completed'
        counts['quarantined'] += status in ('intent','uncertain','failed')
    if inherited_table:
        for row in old.execute('SELECT key,id,request,status,response,receipt_work FROM migrated_effects'):
            if engine.journal.db.execute('SELECT 1 FROM migrated_effects WHERE key=?', (row[0],)).fetchone():
                continue
            engine.journal.db.execute('INSERT INTO migrated_effects VALUES(?,?,?,?,?,?)', row)
            counts['mapped'] += 1
            counts['completed'] += row[3] == 'completed'
            counts['quarantined'] += row[3] in ('intent','uncertain','failed')
    engine.journal.db.commit()
    return counts


def migrate(config, work, source_work, source_code, backend=None, label_checker=None, allow_loader_change=False,
            historical=False):
    """Archive all effects and reuse verified judgments and partial job effects.

    historical=True continues a run made with another model arrangement: its completed judgments and committed
    results are imported as history (receipts checked against the source code's models); its unfinished batches
    and any other partial effect are archived only, so those rows are judged again by the current models.
    """
    if config.execution_mode != "full":
        raise ValueError("migration_requires_full_mode")
    work, source_work = Path(work).resolve(), Path(source_work).resolve()
    if work == source_work or work.exists():
        raise ValueError("migration_requires_new_empty_work_path")
    if work.is_relative_to(Path(config.repo_root).resolve()) or work.is_relative_to(Path(config.data_root).resolve()):
        raise ValueError("migration_work_must_be_separate")
    with sqlite3.connect("file:" + str(source_work / "journal.sqlite") + "?mode=ro", uri=True) as db:
        binding = json.loads(db.execute("SELECT value FROM meta WHERE key='binding'").fetchone()[0])
    if binding["live"] != (True if backend is None else backend.live):
        raise ValueError("migration_test_and_live_evidence_must_not_mix")
    if binding["config"].get("synthesis_only"):
        raise ValueError("migration_source_must_be_an_audit_run")
    compatible_source(binding, source_code, config, allow_loader_change, historical)
    from . import lineage
    from .approvals import registry_path
    registry = registry_path(config, work, True if backend is None else backend.live)
    # Only the scope's active audit run may be continued; an older run would leave later judgments behind.
    lineage.check_source(registry, config.model_dump(), source_work)
    models = model_registry.of(config)
    audit_model = source_roles(binding)["audit"] if historical else list(models.pair("audit"))
    used = set()  # models whose receipts this migration carries over (their registry entries go into migration.json)
    with sqlite3.connect("file:" + str(source_work / "inventory.sqlite") + "?mode=ro", uri=True) as db:
        if db.execute("SELECT COUNT(*) FROM results WHERE is_new=1").fetchone()[0]:
            raise ValueError("migration_of_in_progress_synthesis_requires_separate_plan")
    # Do not snapshot an active writer and silently turn its intent into a retry.
    import contextlib
    import fcntl
    # A live journal holds run.lock exclusively; this shared lock refuses a source writer starting at any point of the
    # migration (not only the copy), so nothing is committed there after the snapshot and before the hand-over.
    stack = contextlib.ExitStack()
    try:
        lock = stack.enter_context((source_work / "run.lock").open("a"))
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("migration_source_run_in_use") from exc
        work.mkdir(parents=True)
        archive = work / "prior-run"
        archive.mkdir()
        backup(source_work / "journal.sqlite", archive / "journal.sqlite")
        if (source_work / 'graph.sqlite').exists():
            backup(source_work / 'graph.sqlite', archive / 'graph.sqlite')
        if (source_work / 'batches').exists():
            shutil.copytree(source_work / 'batches', archive / 'batches')
        backup(source_work / "inventory.sqlite", work / "inventory.sqlite")
        with sqlite3.connect(archive / "journal.sqlite") as db:  # our copy: receipt lookups by id
            db.execute("CREATE INDEX IF NOT EXISTS prior_calls_by_id ON prior_calls(id)")
        engine = FullEngine(config, work, backend, label_checker)
    except BaseException:
        stack.close()
        raise
    try:
        engine.corpus.reset_loops()
        engine.corpus.verify_manifests()
        if not engine.corpus.meta("index_complete", False):
            raise ValueError("migration_requires_completed_local_index")
        with sqlite3.connect("file:" + str(archive / "journal.sqlite") + "?mode=ro", uri=True) as old:
            preserved = ({'mapped': 0, 'completed': 0, 'quarantined': 0, 'skipped': 'historical_import_reuses_no_partial_effects'}
                         if historical else preserve_partial_effects(engine, old, binding, source_work, source_code, archive, used))
            effects = list(old.execute("SELECT id,node,request,status,started,elapsed,response,error FROM calls"))
            inherited = list(old.execute("SELECT origin,id,node,request,status,started,elapsed,response,error FROM prior_calls"))
            with engine.journal.db:
                engine.journal.db.executemany("INSERT INTO prior_calls VALUES(?,?,?,?,?,?,?,?,?)",
                    [(str(source_work), *row) for row in effects])
                engine.journal.db.executemany("INSERT OR IGNORE INTO prior_calls VALUES(?,?,?,?,?,?,?,?,?)", inherited)
            assessments, requeued = {}, []
            if historical:
                # The committed judgments are the record. A row whose committed judgment is an audit failure was never
                # judged: it is requeued for the current models (reaudit) instead of being imported as a hold.
                for row_id, payload in engine.corpus.db.execute("SELECT id,payload FROM judgments"):
                    assessment = json.loads(payload)
                    if assessment.get("audit_completed") is False:
                        requeued.append(row_id)
                    elif assessment.get("call_id") and not assessment.get("approval_reuse"):
                        assessments[row_id] = {**assessment, "row_id": row_id}
            else:
                for kind, payload in old.execute("SELECT kind,payload FROM artifacts WHERE kind IN ('imported_original_judgment','original_judgment') ORDER BY CASE kind WHEN 'imported_original_judgment' THEN 0 ELSE 1 END"):
                    value = json.loads(payload)
                    assessment = value['assessment'] if kind == 'imported_original_judgment' else value
                    assessments[assessment['row_id']] = assessment
            imported, inherited_audits, unreviewed = 0, 0, 0
            for assessment in assessments.values():
                if not assessment.get("call_id") or assessment.get("approval_reuse"):
                    continue  # host exclusions, and judgments backed by the approval registry's own proofs
                failed = assessment.get('audit_completed') is False
                effect = unreviewed_audit_receipt(old, assessment, archive) if failed else audit_receipt(old, assessment, archive)
                request, response = json.loads(effect[0]), json.loads(effect[2]) if effect[2] else {}
                # The source run's audit model, or the model an earlier historical import recorded for this judgment.
                allowed = ([audit_model]
                           + ([list(assessment["historical_audit_model"])] if assessment.get("historical_audit_model") else []))
                known = request["model"] in allowed
                if request["role"] != "audit" or not known or (not failed and response.get("status") != "completed"):
                    raise ValueError("migration_audit_receipt_invalid:" + json.dumps(request["model"]))
                served_model = request["model"][0]
                if effect[1] == 'completed':
                    used.add(served_model)
                if binding["live"] and effect[1] == 'completed' and not models.accepts(served_model, response):
                    raise ValueError("migration_requires_managed_model_receipts:" + str(served_model))
                if not failed:
                    Taxonomy.model_validate(assessment["taxonomy"])
                if failed:
                    if assessment.get('decision') != 'exclude' or assessment.get('taxonomy', {}).get('task') != 'unreviewed':
                        raise ValueError('migration_unreviewed_audit_cannot_be_approved')
                else:
                    parsed = Audit.model_validate_json(response["output"]).model_dump()["assessments"]
                    recorded_assessment = next((a for a in parsed if a["row_id"] == assessment["row_id"]), None)
                    if (not recorded_assessment or recorded_assessment["taxonomy"] != assessment["taxonomy"]
                            or (recorded_assessment["decision"] != "pass" and assessment["decision"] == "pass")):
                        raise ValueError("migration_judgment_not_backed_by_receipt")
                inputs = json.loads(request["payload"]["text"])["rows"]
                source = next((r for r in inputs if r["row_id"] == assessment["row_id"]), None)
                found = engine.corpus.db.execute("SELECT ordinal FROM corpus_rows WHERE id=?", (assessment["row_id"],)).fetchone()
                if not source or not found:
                    raise ValueError("migration_original_source_missing")
                current = engine.corpus.rows(found[0] - 1, 1)[0]
                if (source["row"] != current["row"] or source["stage"] != current["stage"]
                        or (source.get("image_sha256") and source["image_sha256"] != current.get("image_sha256"))):
                    raise ValueError("migration_original_source_changed")
                if current.get("image") and digest(current["image"]) != current["image_sha256"]:
                    raise ValueError("migration_original_image_changed")
                images = request["payload"].get("images", [])
                # Rows of one image content share an audit call (image_audit_batch_size > 1), so the call may name
                # another path of the same file (a COCO image that Visual Genome or GQA also ships).
                if current.get("image") and current["image"] not in images and not any(
                        Path(p).is_file() and digest(p) == current["image_sha256"] for p in images):
                    raise ValueError("migration_original_visual_evidence_missing")
                restored = {**assessment, "receipt_work": str(effect[3]), "imported_from": str(source_work)}
                if list(request["model"]) != list(models.pair("audit")):
                    restored["historical_audit_model"] = list(request["model"])
                if historical or assessment.get("historical_import"):
                    # Judged under another run's prompts and contract: history only, never a registry approval.
                    restored["historical_import"] = True
                engine.journal.artifact("imported-audit:" + current["row_id"], "imported_original_judgment", {
                    "assessment": restored, "row_sha256": current["row_sha256"], "image_sha256": current.get("image_sha256"),
                    "stage": current["stage"]})
                if engine.corpus.db.execute("SELECT 1 FROM judgments WHERE id=?", (current["row_id"],)).fetchone():
                    # Keep the committed judgment's receipt path current (requeue and approvals read it).
                    with engine.corpus.db:
                        engine.corpus.db.execute("UPDATE judgments SET payload=? WHERE id=?", (encode(restored), current["row_id"]))
                imported += not failed
                unreviewed += failed
                inherited_audits += not failed and effect[3] != archive
            if preserved['mapped']:
                from .preservation import verify_partial_reuse
                preserved['offline_verification'] = verify_partial_reuse(engine, old, source_work)
            resolved = historical_result_receipts(engine, old, archive, binding, used) if historical else {}
        reselected = None
        if requeued:
            # Processed before the main cursor in retry batches; their old holds are superseded at commit.
            engine.corpus.requeue_unreviewed(requeued, "historical_import_unreviewed")
        if historical and binding["config"].get("representative_policy") != config.representative_policy:
            # k=1 -> all rows: every row is queued; the imported judgments form the completed prefix.
            reselected = engine.corpus.reselect()
        outside = engine.corpus.db.execute("""SELECT COUNT(*) FROM judgments j JOIN corpus_rows r ON r.id=j.id
            WHERE NOT EXISTS (SELECT 1 FROM audit_queue q WHERE q.ordinal=r.ordinal)""").fetchone()[0]
        if outside:
            raise ValueError("migration_judged_rows_outside_queue:" + str(outside))
        count, cursor = engine.corpus.db.execute("SELECT COUNT(*),COALESCE(MAX(q.seq),0) FROM judgments j JOIN corpus_rows r ON j.id=r.id JOIN audit_queue q ON q.ordinal=r.ordinal").fetchone()
        if count != cursor:
            raise ValueError("migration_completed_prefix_has_gap")
        engine.corpus.set_meta("migration_original_cursor", cursor)
        with engine.corpus.db:
            for identity, payload in engine.corpus.db.execute("SELECT id,payload FROM results").fetchall():
                result = json.loads(payload)
                for key in ("draft", "independent_review"):
                    if (identity, key) in resolved:
                        result[key]["receipt_work"], model = resolved[(identity, key)]
                        if model:
                            result[key]["historical_model"] = model
                    elif result.get(key, {}).get("call_id"):
                        receipt_work = result[key].get("receipt_work", str(source_work))
                        result[key]["receipt_work"] = str(archive) if Path(receipt_work).resolve() == source_work else receipt_work
                engine.corpus.db.execute("UPDATE results SET payload=? WHERE id=?", (encode(result), identity))
        summary = {"status": "prepared_not_started", "source_work": str(source_work), "work": str(work),
            "historical_import": historical, "source_audit_model": audit_model, "reselected_queue": reselected,
            "unreviewed_rows_returned_to_queue": len(requeued),
            "preserved_partial_effects": preserved,
            "imported_original_judgments": imported, "completed_original_cursor": cursor,
            "imported_unreviewed_originals": unreviewed,
            "inherited_audit_receipts_preserved": inherited_audits,
            "historical_calls": len(effects) + len(inherited),
            "historical_unresolved_calls": sum(r[3] in ("intent", "uncertain", "failed") for r in effects)
                + sum(r[4] in ("intent", "uncertain", "failed") for r in inherited),
            "performance_settings": {key: {"previous": binding["config"].get(key), "current": config.model_dump().get(key)}
                for key in ("batch_size", "concurrency", "persistent_workers")
                if binding["config"].get(key) != config.model_dump().get(key)},
            "model_calls_during_migration": 0, "prior_usage": engine.journal.usage(include_calls=False),
            "failure_policy": config.failure_policy, "archive": str(archive), "source_code": str(Path(source_code).resolve()),
            # The registry entries (historical ones included) that accepted the carried-over receipts; the run binds only
            # the models it calls, so these are recorded here.
            "receipt_registry_entries": {name: (models.models[name].model_dump(mode="json", exclude_defaults=True)
                                                if name in models.models else None) for name in sorted(n for n in used if n)}}
        # The source stops for good and this run continues its audit. migration.json is written first under a
        # temporary name, so a failed hand-over leaves no prepared run and a failed write leaves no recorded one.
        summary["audit_lineage"] = {"source": "superseded", "work": "active", "ledger": str(lineage.ledger_path(registry))}
        save(work / "runtime-status.json", {"status": "not_started"})
        save(work / "migration.json.tmp", summary)
        lineage.hand_over(registry, config.model_dump(), source_work, work)
        (work / "migration.json.tmp").replace(work / "migration.json")
        return summary
    finally:
        engine.close()
        stack.close()
