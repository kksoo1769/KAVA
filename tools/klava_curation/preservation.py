"""Replay partial jobs locally; missing effects stop before any model dispatch."""
import json
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
from pydantic import ValidationError

from . import model_registry
from .contracts import Config, CRITERIA_VERSION, Draft
from .data import digest, encode, object_hash
from .efficiency import request_model
from .failures import ItemCallFailure, model_schema
from .full import CorpusBatch, BatchJournal


class NeedsNewEffect(Exception):
    pass


class ReplayJournal:
    def __init__(self, journal):
        self.journal = journal
        self.seen = set()
        self.label_archives = {}

    def inherited_label(self, job_id, revision, call_id):
        """Match an archived check to the exact completed draft being replayed."""
        with self.journal.lock:
            effect = self.journal.db.execute(
                'SELECT id,status,receipt_work,response FROM migrated_effects WHERE key=?',
                (object_hash(['draft', [job_id, revision]]),)).fetchone()
        if not effect or effect[1] != 'completed' or (call_id is not None and effect[0] != call_id):
            raise ValueError('offline_partial_label_receipt_unbound:' + str(call_id))
        if call_id is None:
            # Engine.draft retains an empty candidate when schema validation
            # fails; the completed raw receipt still has its exact call ID.
            try:
                self.journal.parse_output(Draft, json.loads(effect[3]), 'draft', effect[0])
            except ValidationError:
                pass
            else:
                raise ValueError('offline_partial_valid_draft_call_id_missing:' + effect[0])
        call_id = effect[0]
        root = str(Path(effect[2]).resolve())
        if root not in self.label_archives:
            with closing(sqlite3.connect(Path(root, 'journal.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
                candidates, labels = {}, {}
                for identity, kind, payload in db.execute(
                        "SELECT id,kind,payload FROM artifacts WHERE kind IN ('candidate','structural_label_check')"):
                    value = json.loads(payload)
                    if kind == 'candidate':
                        candidates[identity] = value.get('call_id')
                    else:
                        labels[identity] = value
            self.label_archives[root] = candidates, labels
        candidates, labels = self.label_archives[root]
        suffix = f'draft:{job_id}:{revision}'
        matches = []
        for identity, recorded_id in candidates.items():
            if not identity.endswith(suffix):
                continue
            prefix = identity[:-len(suffix)]
            namespace = prefix[:-1] if prefix.endswith(':') else None
            key = [namespace, [job_id, revision]] if namespace is not None else [job_id, revision]
            if object_hash(['draft', key])[:32] != call_id:
                continue
            if recorded_id is not None and recorded_id != call_id:
                raise ValueError('offline_partial_candidate_call_id_changed:' + call_id)
            label_id = prefix + f'check:{job_id}:{revision}'
            if label_id in labels:
                matches.append(labels[label_id])
        if not matches:
            raise ValueError('offline_partial_candidate_label_receipt_missing:' + str(call_id))
        if len({encode(value) for value in matches}) != 1:
            raise ValueError('offline_partial_candidate_label_receipt_ambiguous:' + str(call_id))
        return matches[0]

    def artifact(self, *args):
        pass

    def event(self, *args):
        pass

    def read_rows(self, *args):
        return iter(())

    def receipt_work(self, identity):
        return self.journal.receipt_work(identity)

    def invoke(self, backend, config, role, key, payload, schema, korean_style=False, effort_policy=None, migration_key=None):
        logical = object_hash([role, migration_key])
        with self.journal.lock:
            effect = self.journal.db.execute('SELECT id,request,status,response FROM migrated_effects WHERE key=?', (logical,)).fetchone()
        if not effect or effect[2] == 'not_dispatched':
            raise NeedsNewEffect()
        identity, request, status, response = effect
        if status != 'completed':
            raise ItemCallFailure(identity, role, status, 'offline_quarantine')
        expected = {'role': role, 'model': request_model(role, self.journal.config, (effort_policy or {}).get('effort')),
            'payload': payload, 'schema': model_schema(schema), 'korean_style': korean_style, 'criteria': CRITERIA_VERSION}
        if effort_policy:
            expected['effort_policy'] = effort_policy
        if request != encode(expected):
            raise ValueError('offline_partial_request_changed:' + identity)
        receipt = json.loads(response)
        self.seen.add(identity)
        return self.journal.parse_output(schema, receipt, role, identity), receipt


def verify_partial_reuse(engine, old, source_work):
    replay = ReplayJournal(engine.journal)
    checked_labels, checked_rows, checked_jobs = 0, 0, 0
    checked_outcomes, checked_proofs, checked_inherited_labels = 0, 0, 0

    def verify_result(child, result, audits):
        if result['status'] != 'approved':
            return 0
        receipts = [result['independent_review']]
        if result['job']['operation'] != 'unchanged':
            receipts.append(result['draft'])
        receipts.extend(audits[s['row_id']] for s in result['job']['sources'] if s.get('row_id') in audits)
        for receipt in receipts:
            child.approvals.proof(engine.work, receipt, persist=False)
        return len(receipts)
    artifacts = {(kind, identity): json.loads(payload) for identity, kind, payload in
        old.execute("SELECT id,kind,payload FROM artifacts WHERE kind IN ('batch_inputs','original_judgment','structural_label_check')")}
    values = engine.config.model_dump()
    values.update(execution_mode='pilot', selection=None, full_selection=None, required_tool_adapters=[], audit_instruction=None)
    cfg = Config.model_validate(values, context={"registry": model_registry.of(engine.config)})
    # A closed backend ensures the gate cannot accidentally send a model turn.
    class ClosedBackend:
        live = engine.backend.live

        def call(self, *args, **kwargs):
            raise AssertionError('offline_preservation_model_dispatch_forbidden')

    with tempfile.TemporaryDirectory(prefix='klava-partial-gate-') as temporary:
        for jobs_path in Path(source_work).glob('batches/*/jobs.json'):
            namespace = jobs_path.parent.name
            saved_inputs = artifacts.get(('batch_inputs', namespace + ':inputs'))
            if not saved_inputs or not saved_inputs['rows']:
                continue
            original_jobs = {j['id']: j for j in json.loads(jobs_path.read_text())}
            # Engine.aggregate writes jobs.json before CorpusBatch.aggregate
            # restores the original Stage. Compare the actual dispatched job.
            for job in original_jobs.values():
                if not job['new'] and len(job['sources']) == 1:
                    job['stage'] = job['sources'][0]['stage']
                    job['require_think'] = job['require_think'] and job['stage'] == 2
            assessments = {r['row_id']: artifacts[('original_judgment', namespace + ':audit:' + r['row_id'])]
                for r in saved_inputs['rows']}
            # Use the verified receipt locations in the new archive, including
            # inherited audits and quarantined original failures.
            for row_id in assessments:
                imported = engine.journal.get_artifact('imported-audit:' + row_id, 'imported_original_judgment')
                if imported:
                    assessments[row_id] = imported['assessment']
            for start in range(0, len(saved_inputs['rows']), engine.config.batch_size):
                rows = json.loads(encode(saved_inputs['rows'][start:start + engine.config.batch_size]))
                for row in rows:
                    if row.get('image') and digest(row['image']) != row['image_sha256']:
                        raise ValueError('offline_partial_image_changed:' + row['row_id'])
                selection = {'basis': 'explicit_user_request', 'user_instruction': engine.config.audit_instruction,
                    'objective': '원본의 과제·언어·의미와 근거를 보존하는 검수·복구',
                    'approved_target': 0, 'max_attempts': 0, 'require_think': True, 'source_roots': []}
                child = CorpusBatch(cfg, Path(temporary) / (namespace + '-' + str(start)), ClosedBackend(), engine.label_checker,
                    BatchJournal(replay, namespace + '-split-' + str(start)), {'summary': saved_inputs['summary'], 'rows': rows},
                    {}, True, selection)
                try:
                    inspected = child.inspect({})
                    for before, after in zip(saved_inputs['rows'][start:start + len(rows)], rows, strict=True):
                        if before.get('label_check') and before['label_check'] != after['label_check']:
                            raise ValueError('offline_partial_source_label_changed:' + after['row_id'])
                    checked_rows += len(rows)
                    state = {**inspected, **child.setup(inspected), 'audits': {r['row_id']: assessments[r['row_id']] for r in rows}}
                    # Examine intermediate effects even when a final registry hit
                    # could skip the job in the actual resumed run.
                    child.reuse_outcome = lambda job, choice: None
                    aggregated = child.aggregate(state)
                    jobs = aggregated['jobs']
                    for outcome in aggregated['outcomes'].values():
                        checked_proofs += verify_result(child, outcome, state['audits'])
                    for job in jobs:
                        if job != original_jobs.get(job['id']):
                            raise ValueError('offline_partial_job_changed:' + job['id'])
                        checked_jobs += 1
                        current = {'job': job, 'selection': selection, 'style': True, 'revision': -1, 'task_context': {}}
                        # The student contract is part of the complete request.
                        readiness = json.loads((Path(source_work) / 'original-readiness.json').read_text())
                        current['task_context'] = readiness
                        cache = json.loads((Path(source_work) / 'cache.json').read_text())
                        current['style'] = cache['style_enabled']
                        finished = True
                        while True:
                            try:
                                current.update(child.draft(current, {}))
                                if current.get('terminal_failure'):
                                    break
                                current.update(child.execute_tools(current))
                                if current.get('tool_pending'):
                                    raise ValueError('offline_partial_tools_require_separate_transfer')
                                current.update(child.check(current))
                                prior_label = artifacts.get(('structural_label_check', f"{namespace}:check:{job['id']}:{current['revision']}"))
                                if prior_label is None:
                                    prior_label = replay.inherited_label(job['id'], current['revision'], current['draft'].get('call_id'))
                                    checked_inherited_labels += 1
                                if prior_label != current['label_check']:
                                    raise ValueError('offline_partial_candidate_label_changed:' + job['id'])
                                checked_labels += 1
                                if current['errors']:
                                    if current['revision'] < cfg.max_revisions:
                                        continue
                                    break
                                current.update(child.review(current, {}))
                                if current.get('terminal_failure') or current['review']['decision'] != 'revise' or current['revision'] >= cfg.max_revisions:
                                    break
                            except NeedsNewEffect:
                                finished = False
                                break
                        if finished:
                            outcome = child.finish_job(current)['outcomes'][job['id']]
                            checked_proofs += verify_result(child, outcome, state['audits'])
                            checked_outcomes += 1
                finally:
                    child.close()
    expected = {identity for identity, in old.execute("SELECT id FROM calls WHERE status='completed' AND json_extract(request,'$.role') IN ('draft','review')")}
    if expected - replay.seen:
        raise ValueError('offline_partial_completed_effects_not_replayed:' + str(len(expected - replay.seen)))
    return {'status': 'passed', 'source_rows_checked': checked_rows, 'jobs_checked': checked_jobs,
        'candidate_labels_rechecked': checked_labels, 'completed_effects_replayed': len(replay.seen),
        'inherited_candidate_labels_rechecked': checked_inherited_labels,
        'final_outcomes_checked': checked_outcomes, 'approval_receipt_proofs_checked': checked_proofs,
        'model_calls': 0, 'tool_effects': 0}
