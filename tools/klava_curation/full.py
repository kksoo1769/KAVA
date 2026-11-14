"""One durable corpus workflow, with bounded original and synthesis subgraphs."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import closing, nullcontext
import json
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
import time

from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, Send, interrupt
from langchain_core.runnables import RunnableConfig
from langsmith import tracing_context

from pydantic import ValidationError

from . import model_registry
from .contracts import (Config, FullSelection, FullQuantity, Readiness, PreparationInput, Interpretation,
                        Retrospective, Supervision)
from .corpus import Corpus
from .data import digest, encode, mark_box_frame, model_source, object_hash, observation_images, save
from .efficiency import token_plan
from .failures import ItemCallFailure
from .graph import Engine, State, job_images, judged_observations, receipt_image, synthesis_guidance
from . import improvement
from . import memory
from .journal import Paused
from .tool_support import validate_row_receipts


class FullState(State, total=False):
    original_cursor: int
    original_readiness: dict
    original_preparation_input: dict
    original_round: int
    new_cursor: int
    new_approved: int
    verified_candidate_count: int
    output_summary: dict
    # The batch whose supervisor sample and retrospective run next (its own node, after the cursor is checkpointed).
    loop_batch: dict | None


# The evaluation report the synthesis diagnosis reads, cut at this length.
PLANNING_REPORT_CHARS = 60000
REASON_CODE = re.compile(r"^[a-z0-9_]+(:[a-zA-Z0-9_.\-]+)*$")


def batch_scope(size):
    """How a full run takes its new images, in the words the quantity model reads.

    The quantity model otherwise reads the per-batch size as a cap on the whole run."""
    return (f"new_image_batch_size={size}는 합성 배치 하나가 차례로 넘기는 후보 자리 수의 상한이다. 한 자리의 후보는 호스트 "
            "조건 때문에 건너뛰어질 수 있고(예: 다른 행의 동반 이미지로 이미 쓰였거나 맞는 레시피가 남지 않았을 때), 2장·3장 "
            "레시피는 같은 후보 풀에서 동반 이미지를 더 쓴다. max_attempts도 이 후보 자리 수로 세므로, 건너뛴 자리까지 포함되어 "
            "실제 작성 시도는 그보다 조금 적다. 실행은 approved_target이나 max_attempts에 닿을 때까지 배치를 이어 가며, "
            "max_attempts는 max_attempts_upper_bound(검증된 후보 수)까지 정할 수 있다. 다만 계획 단계에서 max_attempts만큼의 "
            "후보를 공용 원장에 미리 확보하므로, 이 실행이 끝날 때까지 다른 합성 실행은 그 후보를 쓰지 못한다. 계획 뒤에는 수량을 "
            "늘릴 수도 줄일 수도 없어서, 너무 적으면 실행이 일찍 끝나고 너무 많으면 이 실행을 포기해야 하며, 어느 쪽이든 새 실행이 필요하다. end_conditions의 recipe_attempt_cap은 레시피 하나의 시도 상한이라서, 그 수에 닿은 "
            "레시피는 더 배정되지 않고 모든 레시피가 닿으면 합성이 끝난다. 이것은 종료 조건이며 max_attempts의 상한이 아니다. "
            "배치 크기를 실행 전체의 신규 이미지 한도로 쓰지 않는다.")


# A quantity call re-sent this long after its cycle hours were computed (e.g. after a usage pause) pauses instead.
STALE_CYCLE_TIMING_HOURS = 0.5


def cycle_scope(context):
    """The cycle a full run belongs to, in the words the quantity model reads; empty without a cycle context.

    Without it the quantity model may size a cycle run for the whole remaining need (days of work), which would block
    the boundary synthesis behind one folder and outlive the allocation."""
    if not context:
        return ""
    stop = context.get("hours_until_hard_stop")
    return (" cycle_context: 이 실행은 검수 경계마다 되풀이하는 주기 합성의 한 주기이다. 이 계획 시점에서 다음 경계는 약 "
            f"{context['hours_until_next_boundary']:g}시간 뒤이고, 그 뒤로는 약 {context['replan_interval_hours']:g}시간마다 경계가 온다. "
            "경계마다 누적 분포로 다시 진단·계획하며, 그 경계에서 이 실행이 끝나지 않았으면 그 경계의 합성은 건너뛴다. "
            f"측정된 처리 속도는 시간당 후보 자리 {context['measured_slots_per_hour']:g}개(max_attempts와 같은 단위로, 건너뛴 자리 "
            f"포함), 후보 자리당 승인 {context['measured_approved_per_slot']:.3g}행({', '.join(context['measured_from'])} 기준)이다. "
            "승인이 모자라면 실행은 max_attempts까지 이어지므로, 실행 시간은 max_attempts ÷ measured_slots_per_hour로 어림한다. "
            "주기 합성에서는 일찍 끝나는 비용이 작고, 채우지 못한 몫은 다음 주기가 다시 계획한다."
            + (f" 약 {stop:g}시간 뒤에는 호스트가 더 진행할 수 없다." if stop is not None else ""))


def cycle_timing(context, now, recorded=None, status=None):
    """The cycle context as the quantity call reads it, with the absolute times turned into hours at `now`.

    A quantity call already in the journal (`recorded`: the cycle_context of its request, `status`: its status) keeps
    the hours it was sent with, since a re-sent call must carry the same request; while that call has not completed,
    hours computed more than STALE_CYCLE_TIMING_HOURS ago would go out stale, so it pauses instead. A new call (none
    recorded, or a new id after an authorized retry) gets fresh hours. The next boundary is the first one still ahead
    (the estimate plus whole cycles), so a plan that runs late is not told a boundary that has already passed.

    Fresh hours also check the operator's times, since a slip there (a wrong offset, a stale estimate) would reproduce
    the overlong run the context is for: it pauses when the estimate is more than 1.25 cycles ahead or a whole cycle
    behind, or when the hard stop has (all but) passed. These check the input, not the quantity; the config is bound
    by then, so a pause that time will not lift needs a new folder."""
    if context is None:
        return None
    import math
    from datetime import datetime
    if recorded is not None:
        age = now - datetime.fromisoformat(recorded["hours_computed_at"]).timestamp()
        if status != "completed" and age > STALE_CYCLE_TIMING_HOURS * 3600:
            # A not-dispatched call can only go out again as recorded; any other unfinished call can be retried
            # under a new id (authorize-retry), which gets fresh hours.
            remedy = "new_folder_required" if status == "not_dispatched" else "authorize_retry_or_new_folder"
            raise Paused("runtime_error", "cycle_timing_stale:%.2fh_old:%s" % (age / 3600, remedy))
        return recorded
    hours = lambda at: (datetime.fromisoformat(at).timestamp() - now) / 3600
    interval = context.replan_interval_hours
    estimate = hours(context.next_boundary_at)
    if estimate > interval * 1.25:
        raise Paused("runtime_error", "cycle_next_boundary_implausible:%.2fh_ahead_with_a_%gh_cycle:"
                     "resume_later_or_new_folder" % (estimate, interval))
    if estimate <= -interval:
        raise Paused("runtime_error", "cycle_next_boundary_implausible:%.2fh_behind_with_a_%gh_cycle:"
                     "new_folder_required" % (-estimate, interval))
    ahead = estimate if estimate > 0 else estimate + interval * max(1, math.ceil(-estimate / interval))
    stop = hours(context.hard_stop_at) if context.hard_stop_at else None
    if stop is not None and round(stop, 2) <= 0:
        raise Paused("runtime_error", "cycle_hard_stop_passed:new_folder_required")
    zone = datetime.fromisoformat(context.next_boundary_at).tzinfo
    return {"hours_computed_at": datetime.fromtimestamp(now, zone).isoformat(timespec="seconds"),
            "hours_until_next_boundary": round(ahead, 2) + 0.0, "replan_interval_hours": interval,
            "hours_until_hard_stop": None if stop is None else round(stop, 2) + 0.0,
            "measured_slots_per_hour": context.measured_slots_per_hour,
            "measured_approved_per_slot": context.measured_approved_per_slot, "measured_from": context.measured_from}


def set_recipe_plan(config, work, weights, excluded, reason):
    """The user's own recipe plan for a synthesis-only run before its first synthesis batch (replaces the diagnosis's).

    Checked against the configuration the run is bound to: weights stay inside its retrospective bounds and at least
    one recipe stays in use; nothing changes once a batch fixed its tuning or a recipe for a candidate. No model call."""
    import time as _time
    work = Path(work)
    if not isinstance(weights, dict) or not isinstance(excluded, list) or not all(isinstance(e, str) for e in excluded):
        raise ValueError("recipe_plan_file_needs_weights_object_and_excluded_list")
    if not all(type(v) in (int, float) for v in weights.values()):
        raise ValueError("recipe_plan_weights_must_be_numbers")
    if not (work / "inventory.sqlite").is_file() or not (work / "journal.sqlite").is_file():
        raise ValueError("recipe_plan_needs_an_existing_run_folder:" + str(work))
    with closing(sqlite3.connect("file:" + str(work / "journal.sqlite") + "?mode=ro", uri=True)) as journal:
        row = journal.execute("SELECT value FROM meta WHERE key='binding'").fetchone()
        tuned = journal.execute("SELECT COUNT(*) FROM artifacts WHERE kind='batch_tuning'").fetchone()[0]
    if not row:
        raise ValueError("recipe_plan_needs_a_bound_run")
    bound = Config.model_validate(json.loads(row[0])["config"])
    if not bound.synthesis_only:
        raise ValueError("recipe_plan_applies_to_synthesis_only_runs")
    if [r.id for r in bound.synthesis_recipes] != [r.id for r in config.synthesis_recipes]:
        raise ValueError("recipe_plan_config_differs_from_the_run_binding")
    if tuned:
        raise ValueError("recipe_plan_fixed_after_the_first_synthesis_batch")
    config = bound
    known = {r.id for r in config.synthesis_recipes}
    low, high = config.retrospective_min_multiplier, config.retrospective_max_multiplier
    unknown = sorted((set(weights) | set(excluded)) - known)
    if unknown:
        raise ValueError("recipe_plan_unknown_recipes:" + ",".join(unknown))
    if set(weights) & set(excluded):
        raise ValueError("recipe_plan_recipe_both_weighted_and_excluded")
    if known <= set(excluded):
        raise ValueError("recipe_plan_would_exclude_every_recipe")
    outside = sorted(k for k, v in weights.items() if not low <= float(v) <= high)
    if outside:
        raise ValueError("recipe_plan_weights_outside_bounds:" + ",".join(outside))
    corpus = Corpus(config, work)
    try:
        started = corpus.db.execute("SELECT COUNT(*) FROM batch_log WHERE kind='synthesis'").fetchone()[0]
        chosen = corpus.db.execute("SELECT COUNT(*) FROM sqlite_master WHERE name='synthesis_choices'").fetchone()[0] and \
            corpus.db.execute("SELECT COUNT(*) FROM synthesis_choices").fetchone()[0]
        if started or chosen:
            raise ValueError("recipe_plan_fixed_after_the_first_synthesis_batch")
        previous = corpus.meta("recipe_plan")
        tuning = corpus.meta("tuning") or {"recipe_weight": {}, "source_keep_rate": {}}
        tuning["recipe_weight"] = {k: float(v) for k, v in weights.items()}
        tuning["excluded_recipes"] = sorted(set(excluded))
        record = {"weights": tuning["recipe_weight"], "excluded": tuning["excluded_recipes"], "bounds": [low, high],
                  "unplanned": sorted(known - set(weights) - set(excluded)),
                  "set_by_user": {"reason": reason, "at": _time.time()}, "replaced": previous,
                  # Which run this is, so the user can see the plan went to the intended folder.
                  "work": str(work), "objective": config.full_selection.objective if config.full_selection else None}
        with corpus.db:
            corpus.set_meta("tuning", tuning)
            corpus.set_meta("recipe_plan", record)
        save(work / "recipe-plan.json", record)
        return record
    finally:
        corpus.db.close()


class BatchJournal:
    """Namespace effects, while enforcing one ledger and one aggregate budget."""
    def __init__(self, parent, namespace, requeued=False):
        self.parent, self.namespace, self.requeued = parent, namespace, requeued

    def invoke(self, backend, config, role, key, *args, **kwargs):
        # An explicit requeue asks for fresh calls: older migrated failures of the
        # same logical key must not re-quarantine the row.
        kwargs['migration_key'] = None if self.requeued else key
        return self.parent.invoke(backend, config, role, [self.namespace, key], *args, **kwargs)

    def artifact(self, identity, kind, value):
        self.parent.artifact(self.namespace + ":" + identity, kind, value)

    def get_artifact(self, identity, kind):
        return self.parent.get_artifact(self.namespace + ":" + identity, kind)

    def event(self, node, kind, value):
        self.parent.event(self.namespace + ":" + node, kind, value)

    def failure_summary(self):
        return self.parent.failure_summary()


def held_reason_summary(counts, top=50, width=300):
    """Held reasons for the closing summary: totals and the most frequent ones, cut short.

    Every distinct reason verbatim outgrows a model's input limit at the end of a long run, and the run would stop
    before its export.
    """
    counts = Counter(dict(counts))
    common = counts.most_common(top)
    # Most holds have their own reviewer sentence, so the list covers few rows; the judge is told how few.
    return {"rows": sum(counts.values()), "distinct": len(counts), "rows_in_most_common": sum(n for _, n in common),
            "most_common": [[reason[:width], n] for reason, n in common]}


def relocate_observations(row, folder, final):
    """Copy zoom observations next to the export (content-addressed) and point the row at the copy.

    Exported rows must not depend on a run's working directory; the export path is final.
    """
    import shutil
    turns = row.get("conversations") or []
    if not any(isinstance(t, dict) and t.get("image") and t.get("from") == "tool" for t in turns):
        return row
    folder.mkdir(parents=True, exist_ok=True)
    row = json.loads(json.dumps(row))
    for turn in row["conversations"]:
        if turn.get("from") == "tool" and turn.get("image"):
            name = digest(turn["image"]) + ".png"
            if not (folder / name).exists():
                shutil.copyfile(turn["image"], folder / name)
            turn["image"] = str(Path(final) / name)
    return row




def audit_jobs(rows, policy, image_batch_size, text_batch_size):
    """Audit calls of a batch's rows in batch order (compare_judges.py groups its sample the same way)."""
    groups = defaultdict(list)
    text_counts = defaultdict(int)
    for row in rows:
        if not row.get('image') and text_batch_size > 1:
            stage = row['stage']
            key = f'text-{stage}-{text_counts[stage] // text_batch_size}'
            text_counts[stage] += 1
        elif policy == "all_rows_v1" and row.get('image_sha256'):
            # Rows of one image share an audit call only up to image_audit_batch_size (1 = calibrated default).
            sha = row['image_sha256']
            key = f'image-{sha}-{text_counts[sha] // image_batch_size}'
            text_counts[sha] += 1
        else:
            key = row.get('image_sha256') or row['row_id']
        groups[key].append(row)
    return [{"id": object_hash([key, [r["row_id"] for r in rows]])[:24], "rows": rows,
             "image": rows[0].get("image"), "image_sha256": rows[0].get("image_sha256")}
            for key, rows in groups.items()]


class CorpusBatch(Engine):
    def __init__(self, config, work, backend, labels, journal, inputs, context, style, selection, new=False):
        self.inputs, self.context, self.style = inputs, context, style
        self.batch_selection, self.new = selection, new
        super().__init__(config, work, backend, labels, journal=journal)

    def inspect(self, state):
        inv = self.inputs
        rows = inv["rows"]
        if len(rows) > self.config.batch_size:
            raise Paused("runtime_error", "full_batch_exceeds_bound")
        labels = self.label_checker([{"row": r["row"], "stage": r["stage"]} for r in rows])
        for row, label in zip(rows, labels, strict=True):
            row["label_check"] = label
        return {"inventory": inv}

    def setup(self, state):
        jobs = audit_jobs(state["inventory"]["rows"], self.config.representative_policy,
                          self.config.image_audit_batch_size, self.config.text_audit_batch_size)
        return {"selection": self.batch_selection, "readiness": self.context,
                "cache": {"style_enabled": self.style}, "audit_jobs": jobs,
                "plan": {"new_candidates": self.inputs.get("new_candidates", [])}}

    def audit(self, state, config: RunnableConfig):
        job = state["job"]
        allowed, blocked = [], {}
        for row in job["rows"]:
            reasons = []
            if row.get("evaluation_overlap"):
                reasons.append("evaluation_overlap")
            if "structured_tools_unsupported" in row["structural_errors"]:
                reasons.append("structured_tools_unsupported")
            reasons += [e for e in row["structural_errors"] if e in
                        ("image_unreadable", "invalid_image_reference", "invalid_json_record")]
            if reasons:
                assessment = {"row_id": row["row_id"], "decision": "exclude", "reasons": reasons,
                    "taxonomy": {"task": "host_excluded", "language": "other", "difficulty": "basic",
                        "visual_type": "other", "dialogue": "single", "reasoning_needed": False},
                    "call_id": None, "thread_id": None}
                blocked[row["row_id"]] = assessment
                self.journal.artifact("audit:" + row["row_id"], "original_judgment", assessment)
            else:
                allowed.append(row)
        if allowed:
            judged = super().audit({**state, "job": {**job, "rows": allowed}}, config)["audits"]
            blocked.update(judged)
        return {"audits": blocked}

    def aggregate(self, state):
        # Shared text audit input is a transport optimization; each text row
        # keeps its own recovery/approval and must never become a combine job.
        groups = []
        every_row = self.config.representative_policy == "all_rows_v1"
        for job in state['audit_jobs']:
            if not job.get('image'):
                groups.extend({**job, 'id': object_hash(['text', row['row_id']])[:24], 'rows': [row]} for row in job['rows'])
            elif every_row:
                # all_rows_v1: every row keeps its own outcome; rows sharing an image are never combined.
                groups.extend({**job, 'id': object_hash(['row', row['row_id']])[:24], 'rows': [row]} for row in job['rows'])
            else:
                groups.append(job)
        result = super().aggregate({**state, 'audit_jobs': groups})
        for job in result['jobs']:
            if not job['new'] and len(job['sources']) == 1:
                job['stage'] = job['sources'][0]['stage']
                job['require_think'] = job['require_think'] and job['stage'] == 2
        return result

    def build(self):
        audit, candidates = self.build_batches()
        graph = StateGraph(State)
        for name in ("inspect", "setup", "aggregate", "allocate", "finalize"):
            graph.add_node(name, getattr(self, name))
        graph.add_node("audit_batch", audit)
        graph.add_node("curation_batch", candidates)
        graph.add_edge(START, "inspect")
        graph.add_edge("inspect", "setup")
        graph.add_conditional_edges("setup", lambda s: [Send("audit_batch", {
            "job": j, "style": self.style, "task_context": self.context}) for j in s["audit_jobs"]] or "aggregate")
        graph.add_edge("audit_batch", "aggregate")
        graph.add_conditional_edges("aggregate", lambda s: [Send("curation_batch", {
            "job": j, "selection": s["selection"], "style": self.style, "revision": -1,
            "task_context": self.context}) for j in s["jobs"]] or "allocate")
        graph.add_edge("curation_batch", "allocate")
        graph.add_edge("allocate", "finalize")
        graph.add_edge("finalize", END)
        return graph.compile(checkpointer=self.saver)

    def execute(self):
        saved = self.graph.get_state(self.invoke_config)
        if not saved.values or saved.next:
            self.graph.invoke(None if saved.values else {"audits": {}, "outcomes": {}},
                              self.invoke_config, durability="sync")
        saved = self.graph.get_state(self.invoke_config)
        if saved.next:
            raise Paused("runtime_error", "full_child_batch_not_finished")
        return dict(saved.values)


class FullEngine(Engine):
    def __init__(self, config, work, backend=None, label_checker=None):
        if config.execution_mode != "full":
            raise ValueError("full engine requires execution_mode=full")
        # Checked before the journal binds the config: a refused path must not leave the work folder bound to it.
        if config.memory_path and (not Path(config.memory_path).is_absolute()
                                   or Path(config.memory_path).resolve().is_relative_to(Path(config.repo_root).resolve())
                                   or Path(config.memory_path).resolve().is_relative_to(Path(config.data_root).resolve())):
            raise ValueError("memory_path_must_be_absolute_outside_repository_and_originals")
        super().__init__(config, work, backend, label_checker)
        self.clock = time.time  # the plan's cycle timing reads it; tests set their own
        self.corpus = Corpus(config, self.work)
        self.corpus.approvals = self.approvals
        self.memory_store = memory.MemoryStore(config.memory_path) if config.memory_path else None
        self.memory_kind = "synthesis" if config.synthesis_only else "audit"

    def planning_input(self, state):
        """What the synthesis diagnosis plans from, computed once and kept in the journal (a re-run diagnosis sends the
        same request): the whole training data, the audit's judgments and results so far, earlier synthesis runs, the
        evaluation report and the tool budgets."""
        pinned = self.journal.get_artifact("diagnose:planning", "planning_input")
        if pinned is not None:
            return pinned
        report = None
        if self.config.evaluation_report:
            try:
                text = Path(self.config.evaluation_report).read_text(encoding="utf-8", errors="replace")
                report = {"path": self.config.evaluation_report, "text": text[:PLANNING_REPORT_CHARS],
                          "truncated": len(text) > PLANNING_REPORT_CHARS}
            except OSError as exc:
                report = {"unreadable": self.config.evaluation_report, "error": type(exc).__name__}
        budgets = {}
        if any("web_search" in r.required_tools for r in self.config.synthesis_recipes) or "web_search_trace" in self.config.tool_services:
            try:
                budgets["web_search_credits_left"] = self.web_budget()
            except Exception as exc:  # the ledger is shared state; its absence must not stop planning
                budgets["web_search_credits_left"] = {"unknown": type(exc).__name__}
        value = {"distribution": {"corpus": self.corpus_distribution(), "audit": self.audit_distribution(),
                                  "prior_synthesis": [self.prior_synthesis(run) for run in self.config.prior_synthesis_runs]},
                 "evaluation_report": report, "tool_budgets": budgets}
        self.journal.artifact("diagnose:planning", "planning_input", value)
        return value

    def corpus_distribution(self):
        """Every indexed training row by source: stages, images, multi-turn, think and tool calls, and how varied the
        first questions are (template-made sources repeat a handful of prompts)."""
        db, sources, prompts = self.corpus.db, {}, defaultdict(Counter)
        for source, stage, image, multi, think, tools, count in db.execute(
                "SELECT json_extract(payload,'$.source'),stage,image IS NOT NULL,"
                "COALESCE(json_array_length(payload,'$.conversations'),0)>2,instr(payload,'\"think\"')>0,"
                "instr(payload,'\"tool_calls\"')>0,COUNT(*) FROM corpus_rows GROUP BY 1,2,3,4,5,6"):
            entry = sources.setdefault(str(source), {"rows": 0, "stage": {}, "with_image": 0, "multi_turn": 0,
                                                     "with_think": 0, "with_tool_calls": 0})
            entry["rows"] += count
            entry["stage"][str(stage)] = entry["stage"].get(str(stage), 0) + count
            for key, flag in (("with_image", image), ("multi_turn", multi), ("with_think", think), ("with_tool_calls", tools)):
                entry[key] += count if flag else 0
        for source, question in db.execute("SELECT json_extract(payload,'$.source'),json_extract(payload,'$.conversations[0].value') "
                                           "FROM corpus_rows WHERE json_extract(payload,'$.conversations[0].value') IS NOT NULL"):
            prompts[str(source)][" ".join(str(question).replace("<image>", " ").split())[:160]] += 1
        total = sum(e["rows"] for e in sources.values())
        for source, entry in sources.items():
            asked = prompts.get(source)
            if asked:
                top = asked.most_common(5)
                entry["first_questions"] = {"rows": sum(asked.values()), "distinct": len(asked),
                                            "top5_share": round(sum(n for _, n in top) / sum(asked.values()), 4),
                                            "top5": [[q, n] for q, n in top]}
            entry["share"] = round(entry["rows"] / total, 4) if total else None
        return {"rows": total, "by_source": dict(sorted(sources.items(), key=lambda kv: -kv[1]["rows"])),
                "scope": "every row indexed for this run; rows appended to a manifest after indexing are in prior_synthesis"}

    def audit_distribution(self):
        """The audited originals by taxonomy with each category's decisions (this index), and the audit's results so far
        (this run's, or the source audit run's for a synthesis run, read-only)."""
        db = self.corpus.db
        judged = db.execute("SELECT COUNT(*) FROM judgments").fetchone()[0]
        dimensions = {}
        for name in ("task", "visual_type", "language", "dialogue", "difficulty", "reasoning_needed"):
            dimensions[name] = self.categories(db.execute(
                "SELECT json_extract(payload,'$.taxonomy." + name + "'),json_extract(payload,'$.decision'),COUNT(*) "
                "FROM judgments GROUP BY 1,2").fetchall(), judged)
        dimensions["source"] = self.categories(db.execute(
            "SELECT json_extract(c.payload,'$.source'),json_extract(j.payload,'$.decision'),COUNT(*) "
            "FROM judgments j JOIN corpus_rows c ON c.id=j.id GROUP BY 1,2").fetchall(), judged)
        base = self.corpus.meta("synthesis_base")
        results = {}
        try:
            reader = (closing(sqlite3.connect("file:" + str(Path(base) / "inventory.sqlite") + "?mode=ro", uri=True))
                      if base else nullcontext(db))
            with reader as source:
                results["by_operation"] = {}
                for operation, status, count in source.execute(
                        "SELECT json_extract(payload,'$.job.operation'),status,COUNT(*) FROM results WHERE is_new=0 GROUP BY 1,2"):
                    results["by_operation"].setdefault(str(operation), {})[status] = count
                # A reason code repeats; a reviewer's sentence is nearly always unique: codes are counted, sentences sampled.
                codes, texts = Counter(), []
                for (reason,) in source.execute("SELECT json_extract(payload,'$.reasons[0]') FROM results WHERE is_new=0 AND status='held'"):
                    if reason is not None and REASON_CODE.match(str(reason)):
                        codes[str(reason)] += 1
                    elif reason is not None and len(texts) < 12:
                        texts.append(str(reason)[:300])
                results["held_reason_codes"] = dict(codes.most_common(20))
                results["held_reason_examples"] = texts
            results["from"] = str(base) if base else "this run"
        except sqlite3.Error as exc:
            results = {"unreadable": str(base), "error": type(exc).__name__}
        return {"judged_rows": judged, "judgments": dimensions, "results": results,
                "scope": "the audit follows the queue order (image groups of one source family first), so the judged part "
                         "can cover a few sources only"}

    def prior_synthesis(self, run):
        """One earlier synthesis run: per-recipe attempts, approvals, holds and supervisor results from its index, the
        composition of its export in the training data, and its last retrospective's findings."""
        base, value = Path(run), {"run": str(run)}
        if base.name == "run" and (base / "inventory.sqlite").exists():
            base = base.parent  # the run directory itself (as --from and synthesis_base take it)
        try:
            with closing(sqlite3.connect("file:" + str(base / "run" / "inventory.sqlite") + "?mode=ro", uri=True)) as db:
                recipes = {}
                for (stats,) in db.execute("SELECT stats FROM batch_log WHERE kind='synthesis'"):
                    for recipe, entry in json.loads(stats).get("recipe", {}).items():
                        into = recipes.setdefault(recipe, {"attempts": 0, "approved": 0, "held": 0, "held_reasons": Counter()})
                        for field in ("attempts", "approved", "held"):
                            into[field] += entry.get(field, 0)
                        into["held_reasons"].update({str(k)[:160]: v for k, v in entry.get("held_reasons", {}).items()})
                for recipe, decision, count in db.execute(
                        "SELECT COALESCE(json_extract(r.payload,'$.job.task_recipe.id'),'none'),s.decision,COUNT(*) FROM supervision s "
                        "JOIN results r ON r.id=s.result_id GROUP BY 1,2"):
                    recipes.setdefault(str(recipe), {"attempts": 0, "approved": 0, "held": 0, "held_reasons": Counter()}) \
                        .setdefault("supervision", {})[decision] = count
            value["recipes"] = {k: {**v, "held_reasons": dict(v["held_reasons"].most_common(3))} for k, v in recipes.items()}
        except (sqlite3.Error, ValueError) as exc:
            value["recipes"] = {"unreadable": str(base / "run" / "inventory.sqlite"), "error": type(exc).__name__}
        exports = [base / "export"] + sorted(base.glob("export-partial-*"), reverse=True)
        export = next((e / "provenance.jsonl" for e in exports if (e / "provenance.jsonl").is_file()), None)
        value["export"] = self.export_composition(export) if export else None
        try:
            latest = json.loads((base / "run" / "retrospective.json").read_text()).get("latest") or {}
            value["last_retrospective_findings"] = (latest.get("findings") or [])[:6]
        except (OSError, ValueError):
            value["last_retrospective_findings"] = None
        return value

    @staticmethod
    def export_composition(path):
        """Recipes, tools and images of one export's rows (provenance.jsonl); damaged lines are counted, not fatal."""
        value = {"path": str(path), "rows": 0, "recipes": Counter(), "tools": Counter(), "images": Counter(), "bad_lines": 0}
        try:
            with path.open(encoding="utf-8", errors="replace") as stream:
                for line in stream:
                    try:
                        record = json.loads(line)
                        job, row = record.get("job") or {}, record.get("row") or {}
                        recipe = (job.get("task_recipe") or {}).get("id", "none")
                        # A multi-image row names its first image in `image` and all of them in `images`.
                        image = row.get("images") or row.get("image")
                        images = str(len(image) if isinstance(image, list) else int(bool(image)))
                        tools = [(call.get("function") or call).get("name", "unknown")
                                 for turn in row.get("conversations") or [] for call in turn.get("tool_calls") or []]
                    except (ValueError, AttributeError, TypeError):
                        value["bad_lines"] += 1
                        continue
                    value["rows"] += 1
                    value["recipes"][recipe] += 1
                    value["images"][images] += 1
                    value["tools"].update(tools)
        except OSError as exc:
            return {"path": str(path), "unreadable": type(exc).__name__}
        return {**value, **{k: dict(value[k].most_common()) for k in ("recipes", "tools", "images")}}

    @staticmethod
    def categories(rows, judged, top=25):
        merged = {}
        for category, decision, count in rows:
            entry = merged.setdefault(str(category), {"rows": 0, "decisions": {}})
            entry["rows"] += count
            entry["decisions"][str(decision)] = entry["decisions"].get(str(decision), 0) + count
        ranked = sorted(merged.items(), key=lambda kv: -kv[1]["rows"])
        return {category: {**entry, "share": round(entry["rows"] / judged, 4) if judged else None}
                for category, entry in ranked[:top]}

    def apply_recipe_plan(self, diagnosis):
        """The diagnosis's recipe plan as the run's starting recipe weights, inside the retrospective's bounds, and the
        recipes it leaves out; applied once, reported with the quantity for the user to confirm before the first batch.
        A run that fixes the bounds at 1 (a pilot, which compares recipes as configured) keeps its configuration."""
        known = {r.id for r in self.config.synthesis_recipes}
        if not known or self.corpus.meta("recipe_plan"):
            return
        if not self.config.synthesis_only:
            # Only a synthesis-only run stops after planning (`--plan`) for the user to confirm the plan before its first
            # batch; a combined audit-and-synthesis run would start its synthesis right after the diagnosis.
            record = {"weights": {}, "excluded": [], "refused": [{"refused": "plan_applies_to_synthesis_only_runs"}],
                      "proposed": diagnosis.get("recipe_plan") or []}
            with self.corpus.db:
                self.corpus.set_meta("recipe_plan", record)
            save(self.work / "recipe-plan.json", record)
            return
        low, high = self.config.retrospective_min_multiplier, self.config.retrospective_max_multiplier
        weights, excluded, refused, clamped, seen = {}, [], [], {}, set()
        for item in diagnosis.get("recipe_plan") or []:
            if item["recipe"] not in known:
                refused.append({**item, "refused": "unknown_recipe"})
            elif item["recipe"] in seen:
                refused.append({**item, "refused": "recipe_planned_twice"})
            elif low == high == 1:
                refused.append({**item, "refused": "plan_fixed_by_config"})
            elif not item["use"]:
                excluded.append(item["recipe"])
            else:
                weights[item["recipe"]] = min(high, max(low, float(item["multiplier"])))
                if weights[item["recipe"]] != float(item["multiplier"]):
                    clamped[item["recipe"]] = float(item["multiplier"])  # what the diagnosis asked, outside the bounds
            seen.add(item["recipe"])
        if excluded and known <= set(excluded):
            refused += [{"recipe": r, "refused": "would_exclude_every_recipe"} for r in excluded]
            excluded = []
        record = {"weights": weights, "excluded": sorted(set(excluded)), "refused": refused, "clamped_from": clamped,
                  "bounds": [low, high], "unplanned": sorted(known - set(weights) - set(excluded))}
        with self.corpus.db:
            if weights or excluded:  # an empty plan leaves the configured weights as they are
                tuning = self.corpus.meta("tuning") or {"recipe_weight": {}, "source_keep_rate": {}}
                tuning["recipe_weight"] = {**tuning.get("recipe_weight", {}), **weights}
                tuning["excluded_recipes"] = record["excluded"]
                self.corpus.set_meta("tuning", tuning)
            self.corpus.set_meta("recipe_plan", record)
        save(self.work / "recipe-plan.json", record)

    def memory_snapshot(self, journal, name, kind=None):
        """The active notes as a call or batch first saw them (kept in its journal), so a resume sends the same request."""
        if self.memory_store is None:
            return None
        snapshot = journal.get_artifact(name, "memory_snapshot")
        if snapshot is None:
            snapshot = self.memory_store.snapshot(kind or self.memory_kind)
            journal.artifact(name, "memory_snapshot", snapshot)
        return snapshot

    def call(self, role, key, data, schema, config, images=(), style=False, effort_policy=None):
        if memory.GROUP_OF.get(role) == "judgment":
            # Run-level judgments (readiness, diagnosis, quantity, interpretation) carry the notes of their own time.
            # (Batch calls get theirs from the batch engine's snapshot; this engine's own snapshot stays None.)
            data = memory.inject(data, role, self.memory_snapshot(self.journal, "memory:" + object_hash(["memory", role, key])[:24]))
        return super().call(role, key, data, schema, config, images, style, effort_policy)

    def index(self, state):
        if self.config.synthesis_only and not self.corpus.meta("synthesis_base"):
            # Never rebuild a 2.3M-row index by accident: synthesis runs start from prepare-synthesis.
            raise Paused("runtime_error", "synthesis_only_requires_prepare_synthesis")
        summary = self.corpus.index()
        summary = {**summary, **self.corpus.select()}
        self.corpus.set_meta("summary", summary)
        self.corpus.db.commit()
        from .schedule import schedule_plan
        text_rows = self.corpus.db.execute("SELECT COUNT(*) FROM audit_queue q JOIN corpus_rows r ON r.ordinal=q.ordinal WHERE r.image IS NULL").fetchone()[0]
        save(self.work / 'schedule-plan.json', schedule_plan(summary['representative_rows'], text_rows,
            concurrency=self.config.concurrency, target_days=self.config.target_days,
            persistent=self.config.persistent_workers, text_batch=self.config.text_audit_batch_size))
        save(self.work / "inventory.json", {"summary": summary, "row_storage": "inventory.sqlite"})
        return {"inventory": {"summary": summary, "rows": []}, "original_cursor": self.corpus.meta("migration_original_cursor", 0),
                "new_cursor": 0, "new_approved": 0}

    def prepare_originals(self, state, config: RunnableConfig):
        catalog = self.host_capabilities({**state, "selection": {"source_roots": []}})
        # Synthesis tools and preferences must not block original image/text audit.
        catalog["required_tool_adapters"] = []
        value, _ = self.call("prepare", ["original-readiness", state.get("original_round", 0)], {
            "selection": {"user_instruction": self.config.audit_instruction,
                "objective": "전체 원본의 각 과제·언어·의미·근거를 보존하는 검수와 필요한 복구. 합성 목표 선택은 이후 단계다."},
            "diagnosis": {"summary": state["inventory"]["summary"]}, "host_capabilities": catalog,
            "additional_user_information": state.get("original_preparation_input", {}),
            "known_constraints": {"max_len": self.config.max_len, "max_revisions": self.config.max_revisions},
        }, Readiness, config)
        ids = {r["id"] for r in value["requirements"]}
        if len(ids) != len(value["requirements"]) or not set(value["missing_information"]) <= ids:
            raise Paused("runtime_error", "readiness_missing_field_ids_invalid")
        value.update(host_capabilities=catalog,
            ready=value["recommendation"] == "ready" and not value["missing_information"]
                and set(value["input_modes"]) <= {"image", "text"})
        self.journal.artifact("original-readiness:" + str(state.get("original_round", 0)), "task_readiness", value)
        save(self.work / "original-readiness.json", value)
        return {"original_readiness": value}

    def original_gate(self, state):
        if state["original_readiness"]["ready"]:
            return Command(goto="audit_route")
        reply = PreparationInput.model_validate(interrupt({"kind": "original_requirements",
            "readiness": state["original_readiness"], "schema": PreparationInput.model_json_schema(),
            "message": "원본 검수에 빠진 필수 조건만 알려 주세요. 합성 목표 선택은 필요하지 않습니다."})).model_dump()
        if set(reply["answers"]) - set(state["original_readiness"]["missing_information"]):
            raise ValueError("answer_only_requested_requirement_ids")
        count = state.get("original_round", 0) + 1
        if count > 3:
            raise Paused("runtime_error", "readiness_round_limit_requires_new_plan")
        self.journal.artifact("original-input:" + str(count), "user_requirement_response", reply)
        return Command(goto="prepare_originals", update={"original_round": count, "original_preparation_input": reply})

    def audit_route(self, state):
        return {}

    def batch(self, identity, inputs, context, style, selection, new=False, requeued=False):
        values = self.config.model_dump()
        values.update(execution_mode="pilot", selection=None, full_selection=None, synthesis_only=False,
                      # The child receives its candidates as inputs; the pilot 8-image bound is not a batch bound.
                      new_image_limit=min(values["new_image_limit"], 8),
                      required_tool_adapters=self.config.required_tool_adapters if new else [], audit_instruction=None,
                      recipe_attempt_cap=None)  # the parent fixes every candidate's recipe under the cap
        batch_config = Config.model_validate(values, context={"registry": model_registry.of(self.config)})
        journal = BatchJournal(self.journal, identity, requeued)
        journal.artifact("inputs", "batch_inputs", inputs)
        engine = CorpusBatch(batch_config, self.work / "batches" / identity, self.backend,
            self.label_checker, journal, inputs, context, style, selection, new)
        # Every call of this batch carries the operating memory as the batch first saw it.
        engine.memory = self.memory_snapshot(journal, "memory", "synthesis" if new else "audit")
        try:
            return engine.execute()
        finally:
            engine.close()

    def audit_chunk(self, state):
        choice = {"basis": "explicit_user_request", "user_instruction": self.config.audit_instruction,
                  "objective": "원본의 과제·언어·의미와 근거를 보존하는 검수·복구",
                  "approved_target": 0, "max_attempts": 0, "require_think": True, "source_roots": []}
        unfinished = self.corpus.unfinished_loops()
        if unfinished:
            return unfinished["update"]  # finish the committed batch's loops before choosing new work
        retry = self.corpus.retry_rows(self.config.batch_size)
        if retry:
            # Requeued holds run first; the main cursor does not move. A second request for the same rows is a new batch.
            identity = "retry-" + object_hash(sorted([r["row_id"], r.get("requeue_requested")] for r in retry))[:16]
            child = self.batch(identity, {"summary": state["inventory"]["summary"], "rows": retry},
                state["original_readiness"], state["cache"]["style_enabled"], choice, requeued=True)
            update = {"original_cursor": state["original_cursor"], "loop_batch": self.loop_record(identity, "audit", child)}
            self.corpus.commit_batch(identity, child, {"update": update})
            return update
        offset = state["original_cursor"]
        rows = self.corpus.rows(offset, self.config.batch_size, selected=True)
        if not rows:
            raise Paused("runtime_error", "full_inventory_cursor_gap")
        # all_rows_v1 batches get their own namespace, so they never meet the batches of an imported k=1 history.
        identity = ("rows-" if self.config.representative_policy == "all_rows_v1" else "original-") + str(offset)
        child = self.batch(identity, {"summary": state["inventory"]["summary"], "rows": rows},
            state["original_readiness"], state["cache"]["style_enabled"], choice)
        update = {"original_cursor": rows[-1]["queue_seq"], "loop_batch": self.loop_record(identity, "audit", child)}
        self.corpus.commit_batch(identity, child, {"update": update})
        return update

    def finish_audit(self, state):
        summary = self.corpus.audit_summary()
        if summary["rows_processed"] != state["inventory"]["summary"]["original_rows"]:
            raise Paused("runtime_error", "full_census_incomplete")
        inv = {"summary": {**state["inventory"]["summary"], "semantic_audit": summary},
               "rows": self.corpus.examples()}
        save(self.work / "audit.json", {"summary": summary, "judgment_storage": "inventory.sqlite"})
        return {"audit_summary": summary, "inventory": inv}

    def partial_audit(self, state):
        """synthesis_only: describe the audited part of the copied corpus without claiming a full census."""
        summary = {**self.corpus.audit_summary(),
                   "scope": "partial census copied from the audit run; synthesis started before the full audit finished"}
        inv = {"summary": {**state["inventory"]["summary"], "semantic_audit": summary}, "rows": self.corpus.examples()}
        save(self.work / "audit.json", {"summary": summary, "judgment_storage": "inventory.sqlite", "partial": True})
        return {"audit_summary": summary, "inventory": inv}

    def select(self, state):
        choice = self.config.full_selection
        if choice is None:
            choice = FullSelection.model_validate(interrupt({"status": "awaiting_user", "kind": "objective_selection",
                "recommendations": state["diagnosis"], "full_audit": state["audit_summary"],
                "schema": FullSelection.model_json_schema(),
                "message": "전체 원본 검수·복구가 끝났습니다. 추천에서 합성 목표를 선택하거나 직접 입력하세요. 수량은 추천합니다."}))
        # The cycle context is for the quantity call only (plan reads it from the config; run() refuses one given at
        # this prompt), so the selection stays as it was without it.
        selection = choice.model_dump(exclude={"cycle_context"})
        self.journal.artifact("selection", "user_selection", selection)
        save(self.work / "selection.json", selection)
        return {"selection": selection}

    def host_capabilities(self, state):
        catalog = super().host_capabilities(state)
        catalog["original_rows"] = state["inventory"]["summary"]["original_rows"]
        catalog["scope"].pop("new_image_limit", None)  # a pilot's run cap; here it is the batch size below
        catalog["scope"].update(execution_mode="full", original_limit=None,
            original_batch_size=self.config.batch_size, new_image_batch_size=self.config.new_image_limit)
        catalog["required_tool_adapters"] = self.config.required_tool_adapters
        return catalog

    def plan(self, state, config: RunnableConfig):
        available = self.corpus.collect_candidates(state["selection"]["source_roots"])
        examples = self.corpus.candidate_batch(0, self.config.new_image_limit)
        # Read from the config, not the selection, so that it reaches the quantity call only (the selection also goes
        # to the readiness and interpretation calls, and the readiness output on to every writer and reviewer).
        context = self.config.full_selection.cycle_context if self.config.full_selection else None
        recorded = status = None
        if context is not None:
            # The quantity call as the journal will resolve it (journal.invoke: object_hash([role, key]), retry_chain).
            row = self.journal.db.execute("SELECT request,status FROM calls WHERE id=?", (
                self.journal.retry_chain(object_hash(["quantity", "full-quantity"])[:32]),)).fetchone()
            if row is not None:
                recorded, status = json.loads(json.loads(row[0])["payload"]["text"]).get("cycle_context"), row[1]
        cycle = cycle_timing(context, self.clock(), recorded, status)
        quantity, _ = self.call("quantity", "full-quantity", {
            "objective": state["selection"]["objective"], "statistics": state["inventory"]["summary"],
            "diagnosis": state["diagnosis"],
            "verified_candidate_count": available, "task_readiness": state["readiness"],
            "candidate_breakdown": {"unused_images": available - (self.corpus.meta("reused_candidates", 0) or 0),
                "reused_training_images_with_ground_truth": self.corpus.meta("reused_candidates", 0) or 0,
                "order": ("about {:.0%} of the candidates taken in order are reused images, the rest unused ones".format(
                          self.config.full_selection.reused_share) if getattr(self.config.full_selection, "reused_share", None)
                          else "unused images are always scheduled before reused ones")},
            "first_batch_candidate_paths": [s["image"] for s in examples],
            "first_batch_source_aliases": [self.source_evidence({**s, "new": True}) for s in examples],
            "candidate_sample_note": ("first_batch_*는 후보를 차례대로 놓았을 때 앞쪽에서 최대 new_image_batch_size개를 보여 준 "
                                      "표본이다. 후보가 그보다 적으면 전체 후보다. 전체 후보 수는 verified_candidate_count다."),
            "execution_mode": "full", "new_image_batch_size": self.config.new_image_limit,
            "max_attempts_upper_bound": available,
            "end_conditions": {"recipe_attempt_cap": self.config.recipe_attempt_cap},
            **({"cycle_context": cycle} if cycle else {}),
            "scope": "전체 실행의 approved_target/max_attempts를 추천한다. " + batch_scope(self.config.new_image_limit)
                     + cycle_scope(cycle),
            "call_limit": self.config.max_calls, "model_seconds": self.config.model_seconds,
        }, FullQuantity, config)
        recommended = dict(quantity)
        quantity["max_attempts"] = min(quantity["max_attempts"], available)
        quantity["approved_target"] = min(quantity["approved_target"], quantity["max_attempts"])
        if quantity != recommended:
            quantity["assumptions"].append("가용 후보 수로 추천량을 제한했습니다. 원래 추천: " + encode(recommended))
        selection = dict(state["selection"])
        if selection["approved_target"] is None:
            selection["approved_target"] = quantity["approved_target"]
        if selection["max_attempts"] is None:
            selection["max_attempts"] = max(quantity["max_attempts"], selection["approved_target"])
        FullSelection.model_validate(selection)
        pool = available
        available = min(available, self.corpus.claim_candidates(min(available, selection["max_attempts"])))
        plan = {"execution_mode": "full", "original_rows": state["audit_summary"]["rows_judged"],
            "approved_new_target": selection["approved_target"], "max_new_attempts": selection["max_attempts"],
            "scheduled_attempts": min(available, selection["max_attempts"]), "verified_candidate_count": available,
            "verified_candidate_pool": pool,  # what the quantity model saw; the count above is what this run claimed
            "new_image_batch_size": self.config.new_image_limit, "concurrency": self.config.concurrency,
            "max_revisions": self.config.max_revisions, "max_calls": self.config.max_calls,
            "model_seconds": self.config.model_seconds, "quantity_recommendation": quantity}
        if self.efficiency_baseline is not None:
            plan["token_plan"] = token_plan(self.efficiency_baseline, plan["original_rows"], plan["scheduled_attempts"], self.config.planning_token_budget)
            plan["token_plan"]["scope_warning"] = "pilot extrapolation; image sharing and whole-corpus task mix require recalibration"
        self.journal.artifact("full-plan", "plan", plan)
        save(self.work / "plan.json", plan)
        save(self.work / "quantity-recommendation.json", quantity)
        save(self.work / "resolved-selection.json", selection)
        return {"selection": selection, "plan": plan, "verified_candidate_count": available}

    def synthesis_route(self, state):
        return {}

    def synthesize_chunk(self, state):
        unfinished = self.corpus.unfinished_loops()
        if unfinished:
            return unfinished["update"]  # finish the committed batch's loops before choosing new work
        offset = state["new_cursor"]
        size = min(self.config.new_image_limit, state["plan"]["scheduled_attempts"] - offset,
                   state["selection"]["approved_target"] - state["new_approved"])
        candidates = self.corpus.candidate_batch(offset, size)
        if len(candidates) != size or size <= 0:
            raise Paused("runtime_error", "full_candidate_cursor_gap")
        identity = "synthesis-" + str(offset)
        # The tuning in force when this batch was first prepared stays its tuning if the node runs again
        # (the batch's own retrospective may already have changed the current tuning).
        tuning = self.journal.get_artifact("tuning-in:" + identity, "batch_tuning")
        if tuning is None:
            tuning = self.corpus.meta("tuning") or {}
            self.journal.artifact("tuning-in:" + identity, "batch_tuning", tuning)
        candidates = self.prepare_candidates(candidates, tuning)
        if not candidates:  # every image in this slice was already used as a companion
            return {"new_cursor": offset + size, "new_approved": state["new_approved"], "loop_batch": None}
        selection = {**state["selection"], "approved_target": min(size,
            state["selection"]["approved_target"] - state["new_approved"]), "max_attempts": size}
        child = self.batch(identity, {"summary": state["inventory"]["summary"], "rows": [], "new_candidates": candidates},
            state["readiness"], state["cache"]["style_enabled"], selection, new=True)
        outcomes = {r["job"]["id"]: r for r in [*child["approved"], *child["held"]]}
        update = {"new_cursor": offset + size, "new_approved": state["new_approved"] + len(child["approved"]),
                  "loop_batch": self.loop_record(identity, "synthesis", child)}
        with self.corpus.db:
            self.corpus.commit_outcomes(identity, outcomes)
            self.corpus.db.execute("INSERT OR REPLACE INTO pending_loops VALUES(?,?)", (identity, encode({"update": update})))
        return update

    # ---- loops after each committed batch -------------------------------------------------------------
    # The chunk node commits the batch and moves the cursor; the loops run in the next node, so a pause or
    # crash there re-runs only the loops for the same batch. Model calls are journal-keyed, retrospective
    # inputs and per-batch tuning are frozen artifacts, and every write is insert-or-ignore or idempotent.

    @staticmethod
    def loop_record(identity, kind, child):
        return {"identity": identity, "kind": kind,
                "approved": sorted(r["job"]["id"] for r in child["approved"] if r.get("row") is not None)}

    def audit_loops(self, state, config: RunnableConfig):
        self.batch_loops(state, config)
        return {"loop_batch": None}

    def synthesis_loops(self, state, config: RunnableConfig):
        rejected = self.batch_loops(state, config)
        # new_approved still holds the chunk node's count, so a re-run subtracts the same rejections once.
        return {"loop_batch": None, "new_approved": state["new_approved"] - rejected}

    def batch_loops(self, state, config):
        """Supervisor sample, then the batch log (counts after supervisor holds), then the periodic retrospective."""
        batch = state.get("loop_batch")
        if not batch:
            return 0
        identity, kind = batch["identity"], batch["kind"]
        approved = []
        for job_id in batch["approved"]:
            row = self.corpus.db.execute("SELECT payload FROM results WHERE id=?", (identity + ":" + job_id,)).fetchone()
            if row is None:
                raise Paused("runtime_error", "loop_batch_result_missing:" + identity)
            approved.append(json.loads(row[0]))
        rejected = self.supervise(identity, kind, approved, state, config)
        if not self.corpus.db.execute("SELECT 1 FROM batch_log WHERE batch=?", (identity,)).fetchone():
            with self.corpus.db:
                self.corpus.db.execute("INSERT INTO batch_log VALUES(?,?,?,?)",
                                       (identity, kind, __import__("time").time(), encode(self.batch_stats(identity))))
        self.guard_memory(identity, kind)
        # The stop rule runs after the batch is logged: its holds are final, so a partial export may include it.
        self.check_supervision(identity)
        self.retrospect(identity, kind, state, config)
        return rejected

    def guard_memory(self, identity, kind):
        """The memory guard (memory.py): this batch's supervisor results count for the notes it carried; a note whose
        rate rose past its baseline is retired before the next batch. Once per batch, also after a resume."""
        snapshot = self.journal.get_artifact(identity + ":memory", "memory_snapshot") if self.memory_store else None
        if not snapshot:
            return
        ids = [note["id"] for group in memory.GUARDED for note in snapshot.get(group, [])]
        if not ids:
            return
        # A reject as the stop rule counts it (an unconfirmed screening rejection held its row). The writer's and reviewer's
        # notes act only on rows a draft changed; the auditor's on every judged row.
        rejected = "(decision='reject' OR (decision='unavailable' AND json_extract(payload,'$.unconfirmed_rejection')))"
        counts, baselines, db = {}, {}, self.corpus.db
        for group, rows in (("audit", "1"), ("draft", "operation!='unchanged'"), ("review", "operation!='unchanged'")):
            approve, reject = db.execute("SELECT COALESCE(SUM(decision='approve'),0),COALESCE(SUM(" + rejected + "),0) FROM supervision "
                                         "WHERE batch=? AND " + rows, (identity,)).fetchone()
            counts[group] = (approve, reject)
            recent = [r for (r,) in db.execute("SELECT " + rejected + " FROM supervision WHERE batch!=? AND " + rows +
                                               " AND (decision='approve' OR " + rejected + ") ORDER BY rowid DESC LIMIT ?",
                                               (identity, self.config.supervision_window))]
            baselines[group] = (len(recent), sum(1 for r in recent if r))
        cfg = self.config
        result = self.memory_store.guard(kind, self.work, identity, ids, counts, baselines, cfg.memory_guard_min_samples,
                                         cfg.memory_guard_alpha, cfg.memory_guard_margin, cfg.memory_guard_fallback_rate)
        if result["retired"]:
            self.journal.event("memory", "memory_guard_retired", {"batch": identity, **result})

    def source_key(self, job):
        """Configured source root of a synthesis job, or the manifest of an original row."""
        if not job.get("new"):
            sources = job.get("sources") or [{}]
            return "manifest:" + str(sources[0].get("manifest", "text"))
        path = str(job.get("source_alias") or job.get("image") or "")
        roots = self.config.full_selection.source_roots if self.config.full_selection else []
        return next((r for r in roots if path.startswith(r.rstrip("/") + "/")), "other")

    def batch_stats(self, identity):
        """Deterministic per-batch counts from committed results (inputs of the retrospective)."""
        from collections import Counter
        groups = {"recipe": {}, "source": {}, "operation": {}}
        bbox = {"values": 0, "on_hundredths": 0}
        for _, payload, status in self.corpus.batch_results(identity):
            result = json.loads(payload)
            job = result["job"]
            if status == "approved":
                # zoom_in coordinates are trained as 0-1000 integers: values on the 0.01 grid lose a digit
                # (about 10% expected when the third decimal is really used).
                for turn in (result.get("row") or {}).get("conversations", []):
                    for call in turn.get("tool_calls") or []:
                        args = call.get("function", call).get("arguments")
                        args = json.loads(args) if isinstance(args, str) else args
                        for v in (args or {}).get("bbox", []) if call.get("function", call).get("name") == "zoom_in" else []:
                            if type(v) in (int, float):
                                bbox["values"] += 1
                                bbox["on_hundredths"] += abs(v * 100 - round(v * 100)) < 1e-6
            reasons = [str(r)[:160] for r in result.get("reasons", [])[:2]]
            for name, key in (("recipe", (job.get("task_recipe") or {}).get("id", "none")),
                              ("source", self.source_key(job)), ("operation", job.get("operation", "unknown"))):
                entry = groups[name].setdefault(key, {"attempts": 0, "approved": 0, "held": 0, "held_reasons": Counter()})
                entry["attempts"] += 1
                entry["approved" if status == "approved" else "held"] += 1
                if status != "approved":
                    entry["held_reasons"].update(reasons)
        return {**{name: {key: {**v, "held_reasons": dict(v["held_reasons"].most_common(5))} for key, v in values.items()}
                   for name, values in groups.items()}, "bbox": bbox}

    def supervision_input(self, result, state):
        job = result["job"]
        candidate = {k: v for k, v in result["row"].items() if k != "tool_receipts"}
        context = state["readiness"] if job["new"] else state.get("original_readiness", {})
        data = {"candidate": candidate, "stage": result["stage"], "operation": job["operation"],
                "sources": [] if job["operation"] == "unchanged" else [model_source(r) for r in job["sources"]],
                "task_context": self.worker_context({"task_context": context}, job["new"]),
                "host_source_evidence": self.source_evidence(job),
                "objective": state["selection"]["objective"] if job["new"] else "원본의 의미·근거 보존 및 오류 복구",
                "require_think": job.get("require_think", False), **synthesis_guidance(job, self.config.max_len, self.config.vision_tokens)}
        receipts = result.get("draft", {}).get("tool_receipts", [])
        if receipts:
            data["actual_tool_observations"] = judged_observations(receipts)  # as in review (graph.Engine.review)
        return data, job_images(job) + observation_images(receipts)

    def supervise(self, identity, kind, approved, state, config):
        """Blind re-judgment of a deterministic sample of this batch's approved rows by the supervisor model.

        A rejected row is held (and its registry approval revoked); the run pauses when the recent rejection
        rate exceeds the limit, until the user acknowledges it (acknowledge-hold). Returns the rejected count.
        """
        cfg = self.config
        # Earlier batches of the same kind (this batch is logged only after its sample).
        done = self.corpus.db.execute("SELECT COUNT(*) FROM batch_log WHERE kind=? AND batch!=?", (kind, identity)).fetchone()[0]
        size = cfg.supervision_initial_sample if done < cfg.supervision_initial_batches else cfg.supervision_sample
        if not size:
            return 0
        sample = sorted(approved, key=lambda r: object_hash(["supervise", identity, r["job"]["id"]]))[:size]

        # The corpus connection belongs to this thread: read earlier records here, call the model in workers.
        saved = {}
        for result in sample:
            row = self.corpus.db.execute("SELECT payload FROM supervision WHERE result_id=?",
                                         (identity + ":" + result["job"]["id"],)).fetchone()
            if row:
                saved[result["job"]["id"]] = json.loads(row[0])

        def judge(result):
            result_id = identity + ":" + result["job"]["id"]
            if result["job"]["id"] in saved:
                return result_id, result, saved[result["job"]["id"]]
            data, images = self.supervision_input(result, state)
            first = {"operation": result["job"]["operation"], "decision": result.get("independent_review", {}).get("decision")}
            try:
                value, receipt = self.call("supervise", ["supervise", identity, result["job"]["id"]], data, Supervision,
                                           config, images, state["cache"]["style_enabled"])
                record = {**value, "call_id": receipt["call_id"], "model": receipt.get("model"), "effort": receipt.get("effort"),
                          "first_judgment": first}
            except ItemCallFailure as exc:
                record = {"decision": "unavailable", "severity": None, "reasons": [str(exc)[:300]], "call_id": exc.call_id}
            except ValidationError as exc:
                record = {"decision": "unavailable", "severity": None, "reasons": ["invalid_supervision_schema:" + str(exc)[:300]]}
            return result_id, result, record

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=max(1, min(len(sample), cfg.concurrency))) as pool:
            judged = list(pool.map(judge, sample))
        rejected = 0
        for result_id, result, record in judged:
            hold = record["decision"] == "reject"
            with self.corpus.db:
                self.corpus.db.execute("INSERT OR IGNORE INTO supervision VALUES(?,?,?,?,?,?)", (result_id, identity,
                    result["job"]["operation"], record["decision"], record.get("severity"), encode(record)))
                if hold:
                    rejected += 1
                    row = self.corpus.db.execute("SELECT payload,status FROM results WHERE id=?", (result_id,)).fetchone()
                    if row and row[1] == "approved":
                        payload = json.loads(row[0])
                        # The hold reason leads, followed by the supervisor's own reasons: statistics read the first
                        # reasons, and the approval's reasons would read as the cause of the hold.
                        payload.update(status="held", supervision=record, approved_reasons=payload.get("reasons", []),
                                       reasons=["supervisor_rejected", *(str(r) for r in record.get("reasons") or [])])
                        self.corpus.db.execute("UPDATE results SET status='held',payload=? WHERE id=?", (encode(payload), result_id))
            if hold:
                # Only synthesis approvals are keyed by the objective; an audit-only run has no selection.
                self.approvals.revoke(result, state.get("selection") or {"objective": None})
        return rejected

    def check_supervision(self, identity):
        cfg = self.config
        if not (cfg.supervision_sample or cfg.supervision_initial_sample):
            return
        stats = self.corpus.supervision_stats(cfg.supervision_window)
        save(self.work / "supervision.json", {**stats, "max_reject_rate": cfg.supervision_max_reject_rate,
                                              "min_samples": cfg.supervision_min_samples, "last_batch": identity})
        if (stats["window_samples"] >= cfg.supervision_min_samples
                and stats["window_reject_rate"] > cfg.supervision_max_reject_rate):
            raise Paused("awaiting_user", "supervisor_reject_rate_exceeded")

    def tuning_bounds(self, kind):
        """What a retrospective may change by itself: recipe weights and source keep rates, within bounds."""
        cfg = self.config
        if kind != "synthesis":
            return {"recipe_weight": {}, "source_keep_rate": {}}
        current = self.corpus.meta("tuning") or {}
        excluded = set(current.get("excluded_recipes") or [])
        return {"recipe_weight": {r.id: {"base_weight": r.weight, "current_multiplier": current.get("recipe_weight", {}).get(r.id, 1.0),
                                         "range": [cfg.retrospective_min_multiplier, cfg.retrospective_max_multiplier]}
                                  for r in cfg.synthesis_recipes if r.id not in excluded},
                "source_keep_rate": {root: {"current": current.get("source_keep_rate", {}).get(root, 1.0),
                                            "range": [cfg.retrospective_min_source_keep, 1.0]}
                                     for root in (cfg.full_selection.source_roots if cfg.full_selection else [])}}

    def retrospective_input(self, identity, kind, state):
        db = self.corpus.db
        logged = db.execute("SELECT rowid,batch,committed_at,stats FROM batch_log WHERE kind=? ORDER BY rowid", (kind,)).fetchall()
        position = next(i for i, row in enumerate(logged) if row[1] == identity)
        previous = next((i for i in range(position - 1, -1, -1)
                         if self.journal.get_artifact("retro:" + logged[i][1] + ":input", "retrospective_input")), -1)

        def total(rows):
            merged = {}
            for row in rows:
                for name, values in json.loads(row[3]).items():
                    if name == "bbox":
                        into = merged.setdefault("bbox", {"values": 0, "on_hundredths": 0})
                        for field in into:
                            into[field] += values.get(field, 0)
                        continue
                    for key, entry in values.items():
                        into = merged.setdefault(name, {}).setdefault(key, {"attempts": 0, "approved": 0, "held": 0, "held_reasons": {}})
                        for field in ("attempts", "approved", "held"):
                            into[field] += entry[field]
                        for reason, count in entry["held_reasons"].items():
                            into["held_reasons"][reason] = into["held_reasons"].get(reason, 0) + count
            for name, values in merged.items():
                for entry in values.values() if name != "bbox" else ():
                    entry["held_reasons"] = dict(sorted(entry["held_reasons"].items(), key=lambda kv: -kv[1])[:5])
            return merged

        start = logged[previous][2] if previous >= 0 else 0.0
        calls = {}
        for role, status, cost, tokens_in, tokens_out, elapsed in self.journal.read_rows(
                """SELECT json_extract(request,'$.role'),status,json_extract(response,'$.cost_usd'),
                          json_extract(response,'$.token_usage.input'),json_extract(response,'$.token_usage.output'),elapsed
                   FROM calls WHERE started>? AND started<=?""", (start, logged[position][2])):
            entry = calls.setdefault(role, {"calls": 0, "completed": 0, "cost_usd": 0.0, "input_tokens": 0,
                                            "output_tokens": 0, "seconds": 0.0})
            entry["calls"] += 1
            entry["completed"] += status == "completed"
            entry["cost_usd"] = round(entry["cost_usd"] + (cost or 0), 6)
            entry["input_tokens"] += tokens_in or 0
            entry["output_tokens"] += tokens_out or 0
            entry["seconds"] = round(entry["seconds"] + (elapsed or 0), 1)
        cumulative = total(logged[:position + 1])
        value = {"kind": kind, "batch": identity, "batches_in_window": [row[1] for row in logged[previous + 1:position + 1]],
                "window": total(logged[previous + 1:position + 1]), "cumulative": cumulative,
                "calls_in_window": calls, "supervision": self.corpus.supervision_stats(self.config.supervision_window),
                "selection": {"objective": state["selection"]["objective"]} if state.get("selection") else None,
                "allowed_adjustments": self.tuning_bounds(kind),
                "note": "No call is billed per token here (model calls report tokens only, cost_usd 0)."}
        if self.memory_store is not None:
            # The operating memory the retrospective keeps (memory.py): the notes in force, what earlier retrospectives of
            # this kind decided and left for the next one, and the batches since, with their supervisor results.
            series = []
            for batch, committed_at, stats in [(row[1], row[2], json.loads(row[3])) for row in logged[max(0, position - 19):position + 1]]:
                series.append({"batch": batch, "committed_at": committed_at,
                               "operation": {k: [v["attempts"], v["approved"], v["held"]] for k, v in stats.get("operation", {}).items()},
                               "source": {k: [v["attempts"], v["approved"], v["held"]] for k, v in stats.get("source", {}).items()},
                               "supervision": dict(db.execute("SELECT decision,COUNT(*) FROM supervision WHERE batch=? GROUP BY decision",
                                                              (batch,)).fetchall())})
            value["memory"] = {"active": self.memory_store.snapshot(kind), "previous": self.memory_store.history(kind),
                               "batch_series": series, "roles": {g: list(memory.GROUPS[g]) for g in memory.KINDS[kind]},
                               "limits": {"active_per_role": memory.MAX_ACTIVE, "characters": memory.MAX_CHARS}}
        if kind == "synthesis" and self.config.improvement_trials:
            # Trial verdicts are decided here, from the results committed so far, and frozen with the input.
            value["improvement"] = improvement.improvement_input(
                self.corpus.db, self.config, self.config.synthesis_recipes, self.corpus.meta("improvement") or improvement.empty(),
                position + 1, cumulative.get("recipe", {}), value["window"].get("recipe", {}))
        return value

    def retrospect(self, identity, kind, state, config):
        every = self.config.retrospective_every
        if not every:
            return
        position = self.corpus.db.execute("SELECT COUNT(*) FROM batch_log WHERE kind=? AND rowid<=(SELECT rowid FROM batch_log WHERE batch=?)",
                                          (kind, identity)).fetchone()[0]
        if position != 1 and position % every:
            return
        key = "retro:" + identity
        data = self.journal.get_artifact(key + ":input", "retrospective_input")
        if data is None:
            data = self.retrospective_input(identity, kind, state)
            self.journal.artifact(key + ":input", "retrospective_input", data)
        try:
            value, receipt = self.call("retrospect", ["retrospect", identity], data, Retrospective, config)
        except (ItemCallFailure, ValidationError, ValueError) as exc:
            self.journal.event("retrospect", "retrospective_unavailable", {"batch": identity, "reason": str(exc)[:300]})
            return
        bounds = data["allowed_adjustments"]
        stored = self.corpus.db.execute("SELECT payload FROM tuning WHERE batch=?", (identity,)).fetchone()
        if stored:
            record = json.loads(stored[0])
        else:
            tuning = self.corpus.meta("tuning") or {"recipe_weight": {}, "source_keep_rate": {}}
            improving = data.get("improvement")
            applied, refused = [], []
            for item in value["adjustments"]:
                allowed = bounds.get(item["kind"], {}).get(item["key"])
                if allowed is None:
                    refused.append({**item, "refused": "not_an_allowed_key"})
                    continue
                low, high = allowed["range"]
                clamped = min(high, max(low, float(item["value"])))
                if improving and item["kind"] == "recipe_weight" and clamped < 1 and item["key"] not in improving["exhausted"]:
                    # A low-approval recipe is improved first; its weight falls only after its notes kept failing.
                    refused.append({**item, "refused": "improve_before_reducing"})
                    continue
                tuning.setdefault(item["kind"], {})[item["key"]] = clamped
                applied.append({**item, "applied_value": clamped})
            record = {"batch": identity, "applied": applied, "refused": refused, "tuning_after": tuning,
                      "findings": value["findings"], "harness_issues": value["harness_issues"],
                      "escalations": value["escalations"], "pause": value["pause"],
                      "call_id": receipt["call_id"], "model": receipt.get("model"), "effort": receipt.get("effort")}
            if self.memory_store is not None and data.get("memory") is not None:
                # Applied once per (run, batch) in the shared store; a resumed retrospective gets the stored result.
                kept = self.memory_store.apply(kind, self.work, identity, value.get("memory_updates") or [], {
                    "findings": value["findings"], "harness_issues": value["harness_issues"],
                    "escalations": value["escalations"],
                    "notes_for_next_retrospective": value.get("notes_for_next_retrospective") or []})
                record["memory"] = kept["memory"]
                record["notes_for_next_retrospective"] = value.get("notes_for_next_retrospective") or []
            state = None
            if improving:
                state, started, refused_notes = improvement.apply(self.corpus.meta("improvement") or improvement.empty(),
                                                                  improving, value["notes"], identity, self.config)
                tuning["writing_notes"] = improvement.writing_notes(state)
                record["improvement"] = {"decisions": improving["decisions"], "started": started, "refused": refused_notes}
            with self.corpus.db:
                self.corpus.db.execute("INSERT OR IGNORE INTO tuning VALUES(?,?)", (identity, encode(record)))
                self.corpus.set_meta("tuning", tuning)
                if state is not None:
                    self.corpus.set_meta("improvement", state)
        self.journal.artifact(key, "retrospective", record)
        history = [json.loads(p) for (p,) in self.corpus.db.execute("SELECT payload FROM tuning ORDER BY rowid")]
        save(self.work / "retrospective.json", {"latest": record, "history": history})
        if self.config.improvement_trials and kind == "synthesis":
            save(self.work / "improvement.json", {"state": self.corpus.meta("improvement") or improvement.empty(),
                                                  "latest": record.get("improvement"), "harness_issues": record.get("harness_issues", [])})
        if record["pause"] and identity not in (self.corpus.meta("retrospective_acks") or []):
            raise Paused("awaiting_user", "retrospective_requests_user_decision")

    def web_budget(self):
        from .search_budget import remaining
        path = self.config.tavily_budget_path or str(Path.home() / ".local/state/klava-curation/tavily-credits.sqlite")
        return remaining(path, self.config.tavily_credit_limit)

    def prepare_candidates(self, candidates, tuning=None):
        """Fix each candidate's recipe (and companion image for two-image recipes) once, durably.

        Web-search recipes are offered only while the projected worst-case credit use of this batch
        (2 searches x every revision) leaves config web_credit_reserve credits, so exhausting Tavily never pauses the run.
        """
        from .annotations import annotation_for, exif_rotated
        from .data import pick_recipe, recipes_for
        stage = (self.config.full_selection.stage if self.config.full_selection else 2)
        per_job = 2 * (self.config.max_revisions + 1)
        credits = None
        prepared = []
        tuning = tuning or {}
        multipliers, keep = tuning.get("recipe_weight", {}), tuning.get("source_keep_rate", {})
        excluded = set(tuning.get("excluded_recipes") or [])
        notes = tuning.get("writing_notes") or {}
        if notes.get("active"):
            # A recipe under trial is drawn more often so both arms fill within a few retrospectives.
            boost = self.config.improvement_trial_multiplier
            multipliers = {**multipliers, **{r: max(boost, multipliers.get(r, 1.0)) for r in notes["active"]}}
        cap = self.config.recipe_attempt_cap
        # Counted from the recorded choices (committed one by one), so a re-run batch and a resumed run count the same.
        attempts = self.corpus.recipe_attempts() if cap else {}

        def choose(options, ident):
            # Retrospective multipliers change only which recipe is drawn; the recorded recipe keeps its configured weight.
            if not multipliers or not options:
                return pick_recipe(options, ident)
            chosen = pick_recipe([{**o, "weight": max(1, round(o["weight"] * multipliers.get(o["id"], 1.0) * 100))}
                                  for o in options], ident)
            return next(o for o in options if o["id"] == chosen["id"])
        for candidate in candidates:
            if self.corpus.used_as_companion(candidate["image_sha256"]):
                continue
            stored = self.corpus.synthesis_choice(candidate["source_id"])
            if stored:
                prepared.append(stored)
                continue
            rate = keep.get(self.source_key({**candidate, "new": True}), 1.0) if keep else 1.0
            if rate < 1 and int(object_hash(["keep", candidate["source_id"]])[:8], 16) / 0xFFFFFFFF >= rate:
                continue  # a retrospective lowered this source's keep rate; the candidate stays untried
            if exif_rotated(candidate["image"]):
                continue  # the teacher may see it upright while the student and zoom_in see raw pixels; leave it unused
            truth = annotation_for(candidate["image"], self.config.annotation_index_dir)
            if candidate.get("reused") and truth is None:
                continue  # a reused training image needs host ground truth to make a verifiably different task
            # e.g. no table recipe on a street sign
            recipes = recipes_for(self.config.synthesis_recipes, truth.get("kind") if truth else None, truth,
                                  candidate.get("reused", False), candidate.get("existing_tasks", ()))
            if excluded:  # left out by the diagnosis's recipe plan the user confirmed
                recipes = [r for r in recipes if r["id"] not in excluded]
            if cap:  # before the retrospective's weights, which only choose among the recipes left
                recipes = [r for r in recipes if attempts.get(r["id"], 0) < cap]
            if stage == 1:
                recipes = [r for r in recipes if r["images"] == 1]  # caption rows hold exactly one image
            if any("web_search" in r["required_tools"] for r in recipes):
                credits = self.web_budget() if credits is None else credits
                if credits - per_job < self.config.web_credit_reserve:
                    recipes = [r for r in recipes if "web_search" not in r["required_tools"]]
            identity = object_hash(["new", candidate["source_id"]])[:24]
            recipe = choose(recipes, identity)
            choice = dict(candidate)
            if recipe and recipe["images"] > 1:
                # Companions need not be related to the primary: any unused image the
                # recipe's kinds accept, so a kind-specific recipe still gets e.g. tables only.
                companions = []
                primary_kind = truth.get("kind") if truth else None
                def fits(other, recipe=recipe, companions=companions, primary_kind=primary_kind):
                    if other["image_sha256"] in {c["image_sha256"] for c in companions}:
                        return False
                    rate = keep.get(self.source_key({**other, "new": True}), 1.0) if keep else 1.0
                    if rate < 1 and int(object_hash(["keep", other["source_id"]])[:8], 16) / 0xFFFFFFFF >= rate:
                        return False  # the retrospective's source keep rate holds for companions too
                    # A kind-free recipe takes a companion of the primary's annotation kind (or none, like the primary):
                    # the number and scene-text checks then treat every image alike. Topics may still differ.
                    kind = (annotation_for(other["image"], self.config.annotation_index_dir) or {}).get("kind")
                    if (kind not in recipe["kinds"]) if recipe.get("kinds") else (kind != primary_kind):
                        return False
                    # A reused training image (always annotated) may be a companion unless the recipe excludes reused
                    # images: the different-task rule is about the primary's own existing tasks. A rotated photo is
                    # seen differently by teacher and student.
                    if other.get("reused") and not recipe.get("allow_reused", True):
                        return False
                    return not exif_rotated(other["image"])
                for k in range(recipe["images"] - 1):
                    companion = self.corpus.find_companion(candidate, fits, identity + ":" + str(k))
                    if companion is None:
                        break
                    companions.append(companion)
                if len(companions) < recipe["images"] - 1:
                    # No fitting unused image left: release the partial picks and use a single-image recipe.
                    self.corpus.unclaim(companions)
                    recipe = choose([r for r in recipes if r["images"] == 1], identity)
                else:
                    choice["companions"] = [{k: c[k] for k in ("source_id", "image", "image_sha256", "source_alias", "family")
                                             if k in c} for c in companions]
            if self.config.synthesis_recipes and recipe is None:
                continue  # nothing usable for this image now (e.g. web-only recipes and no credits); leave it unused
            if recipe and "web_search" in recipe["required_tools"]:
                credits -= per_job
            choice["task_recipe"] = recipe
            guide = improvement.guidance(notes, recipe["id"], candidate["source_id"]) if recipe else None
            if guide:
                choice["writer_guidance"] = guide
            self.corpus.record_choice(choice)
            if recipe:
                attempts[recipe["id"]] = attempts.get(recipe["id"], 0) + 1
            prepared.append(choice)
        return prepared

    def recipes_exhausted(self):
        """Every recipe has reached recipe_attempt_cap: synthesis ends as when the approved target is reached."""
        cap = self.config.recipe_attempt_cap
        attempts = self.corpus.recipe_attempts() if cap else {}
        excluded = set((self.corpus.meta("tuning") or {}).get("excluded_recipes") or [])
        return bool(cap) and all(attempts.get(r.id, 0) >= cap for r in self.config.synthesis_recipes if r.id not in excluded)

    def allocate(self, state):
        return {"output_summary": self.corpus.allocate()}

    def interpret(self, state, config: RunnableConfig):
        value, _ = self.call("interpret", "full-final", {
            "original_statistics": state["inventory"]["summary"], "audit": state["audit_summary"],
            "selection": state.get("selection"), "output_counts": state["output_summary"],
            "checks": {"all_original_rows_have_disposition": not self.config.synthesis_only,
                "synthesis_only_partial_census": self.config.synthesis_only,
                "unreviewed_rows": state["audit_summary"].get("unreviewed_rows", 0), "changed_rows_independently_reviewed": True,
                "labels_checked_in_batches": True, "global_allocation": True, "export_boundary_checks": "performed by export command"},
            "held_reasons": held_reason_summary(self.corpus.db.execute("SELECT reason,COUNT(*) FROM allocation WHERE approved=0 GROUP BY reason")),
        }, Interpretation, config)
        return {"interpretation": value}

    def finalize(self, state):
        if self.config.full_synthesis and state.get("plan"):
            self.corpus.release_claims()  # untried/held candidates become available to other runs
        target = state.get("selection", {}).get("approved_target", 0)
        # Ending at the recipe cap is the planned end, not a shortage.
        shortage = 0 if self.recipes_exhausted() else max(0, target - state["output_summary"]["approved_new"])
        # A synthesis-only run does not own the original audit; its open rows stay with the audit run.
        unresolved = 0 if self.config.synthesis_only else state["audit_summary"].get("unreviewed_rows", 0)
        held_candidates = self.corpus.db.execute("SELECT COUNT(*) FROM results WHERE status!='approved' AND json_extract(payload,'$.job.operation')!='exclude'").fetchone()[0]
        return {"status": "quality_hold" if shortage or unresolved or held_candidates else "completed"}

    def build(self):
        graph = StateGraph(FullState)
        names = ["index", "preflight", "diagnose", "select", "prepare", "readiness_gate", "plan",
                 "synthesis_route", "synthesize_chunk", "synthesis_loops", "allocate", "interpret", "finalize"]
        names += ["partial_audit"] if self.config.synthesis_only else [
            "prepare_originals", "original_gate", "audit_route", "audit_chunk", "audit_loops", "finish_audit"]
        for name in names:
            graph.add_node(name, getattr(self, name))
        chain = [START, "index", "preflight"]
        chain += ["partial_audit", "diagnose"] if self.config.synthesis_only else ["prepare_originals", "original_gate"]
        for left, right in zip(chain, chain[1:]):
            graph.add_edge(left, right)
        if self.config.synthesis_only:
            for left, right in (("diagnose", "select"), ("select", "prepare"), ("prepare", "readiness_gate"),
                                ("plan", "synthesis_route"), ("synthesize_chunk", "synthesis_loops"), ("synthesis_loops", "synthesis_route"),
                                ("allocate", "interpret"), ("interpret", "finalize"), ("finalize", END)):
                graph.add_edge(left, right)
            graph.add_conditional_edges("synthesis_route", lambda s: "synthesize_chunk" if
                s["new_cursor"] < s["plan"]["scheduled_attempts"] and s["new_approved"] < s["selection"]["approved_target"]
                and not self.recipes_exhausted() else "allocate")
            return graph.compile(checkpointer=self.saver)
        graph.add_conditional_edges("audit_route", lambda s: "audit_chunk" if
            self.corpus.retry_pending() or s["original_cursor"] < self.corpus.queue_size() else "finish_audit")
        graph.add_edge("audit_chunk", "audit_loops")
        graph.add_edge("audit_loops", "audit_route")
        graph.add_edge("finish_audit", "diagnose" if self.config.full_synthesis else "allocate")
        for left, right in (("diagnose", "select"), ("select", "prepare"), ("prepare", "readiness_gate"),
                            ("plan", "synthesis_route"), ("synthesize_chunk", "synthesis_loops"), ("synthesis_loops", "synthesis_route"),
                            ("allocate", "interpret"), ("interpret", "finalize"), ("finalize", END)):
            graph.add_edge(left, right)
        graph.add_conditional_edges("synthesis_route", lambda s: "synthesize_chunk" if
            s["new_cursor"] < s["plan"]["scheduled_attempts"] and s["new_approved"] < s["selection"]["approved_target"]
            and not self.recipes_exhausted() else "allocate")
        return graph.compile(checkpointer=self.saver)

    def run(self, resume=None, stop_after_plan=False, stop_after_batches=None):
        if stop_after_batches is not None and stop_after_batches < 1:
            raise ValueError("stop_after_batches_must_be_positive")
        if (self.work / "ABANDONED.json").exists():
            raise Paused("runtime_error", "run_abandoned")  # its claims were released; never draft on them again
        if not self.config.synthesis_only:
            # One active audit run per corpus: committed judgments are never judged again by a second line.
            from .lineage import claim
            try:
                if self.backend.live and not self.config.approval_registry:
                    raise Paused("runtime_error", "audit_lineage_requires_shared_approval_registry")
                claim(self.approvals.path, self.config.model_dump(), self.work)
            except Paused as exc:
                save(self.work / "runtime-status.json", {"status": exc.status, "reason": str(exc)})
                raise
        saved = self.graph.get_state(self.invoke_config)
        if self.journal.pending() and self.config.failure_policy == "stop":
            raise Paused("runtime_error", "ambiguous_external_call_requires_reconciliation")
        if saved.values:
            self.corpus.verify_manifests()
        if saved.values and not saved.next:
            if resume is not None:
                raise ValueError("finished_run_requires_new_explicit_plan_for_new_objective")
            return self.report()
        if resume is not None:
            if saved.next == ("select",):
                if FullSelection.model_validate(resume).cycle_context is not None:
                    # Refused here, not in the node: a node error on a resumed interrupt leaves the run looking finished.
                    raise ValueError("cycle_context_belongs_in_the_config")
            elif saved.next in (("readiness_gate",), ("original_gate",)):
                reply = PreparationInput.model_validate(resume)
                key = "readiness" if saved.next == ("readiness_gate",) else "original_readiness"
                if set(reply.answers) - set(saved.values[key]["missing_information"]):
                    raise ValueError("answer_only_requested_requirement_ids")
            else:
                raise ValueError("user_input_not_pending")
            value = Command(resume=resume)
        else:
            value = None if saved.values else {"audits": {}, "outcomes": {}}
        if stop_after_plan and saved.values.get("plan"):
            # A repeated `plan` must never run a synthesis batch; it only reports the existing plan.
            return self.report()
        stop_request = self.work / "stop-after-batch.json"
        if stop_request.exists():
            save(self.work / "runtime-status.json", {"status": "paused", "reason": "user_requested_batch_boundary"})
            return self.report("paused", "user_requested_batch_boundary")
        # A stale awaiting_user/paused status must never be read as the state of this new attempt.
        save(self.work / "runtime-status.json", {"status": "running"})
        boundaries = [n for n in ["audit_loops", "synthesis_loops"] + (["plan"] if stop_after_plan else [])
                      if n in self.graph.nodes]
        batches_finished = 0
        # A requeue batch keeps the main cursor; its consumption is a boundary too.
        last_cursors = (saved.values.get("original_cursor", 0), saved.values.get("new_cursor", 0), self.corpus.retry_pending())
        try:
            self.require_annotation_indexes()
            with tracing_context(enabled=False):
                while True:
                    self.graph.invoke(value, self.invoke_config, durability="sync", interrupt_after=boundaries)
                    value = None
                    saved = self.graph.get_state(self.invoke_config)
                    cursors = (saved.values.get("original_cursor", 0), saved.values.get("new_cursor", 0), self.corpus.retry_pending())
                    if cursors != last_cursors:
                        batches_finished += 1
                    last_cursors = cursors
                    if stop_request.exists() or (stop_after_batches is not None and batches_finished >= stop_after_batches and saved.next):
                        save(self.work / "runtime-status.json", {"status": "paused", "reason": "user_requested_batch_boundary"})
                        return self.report("paused", "user_requested_batch_boundary")
                    pending = any(task.interrupts for task in saved.tasks)
                    if pending or not saved.next or (stop_after_plan and saved.values.get("plan")):
                        break
        except Exception as exc:
            status = exc.status if isinstance(exc, Paused) else "runtime_error"
            save(self.work / "runtime-status.json", {"status": status, "reason": str(exc)})
            self.report(status, str(exc))
            raise
        save(self.work / "runtime-status.json", {"status": "settled"})
        return self.report()

    def report(self, status=None, error=None):
        snapshot = self.graph.get_state(self.invoke_config)
        state = dict(snapshot.values)
        pending = [i.value for task in snapshot.tasks for i in task.interrupts]
        actual = status or ("awaiting_user" if pending else "planned" if snapshot.next and state.get("plan") else state.get("status", "not_started"))
        report = {"status": actual, "execution_mode": "full", "live_model_run": self.backend.live,
            "error": error, "next_nodes": list(snapshot.next), "pending_input": pending,
            "state": state, "usage": self.journal.usage(include_calls=False),
            "storage": {"corpus": str(self.work / "inventory.sqlite"), "effects": str(self.work / "journal.sqlite"),
                        "checkpoints": str(self.work / "graph.sqlite"), "batches": str(self.work / "batches")},
            "approval_reuse": self.approval_summary(),
            "failures": self.journal.failure_summary(),
            "supervision": self.corpus.supervision_stats(self.config.supervision_window),
            "retrospective": self.latest_retrospective(),
            "limitations": ["모델 검수는 사람이 확정한 정답이나 학습 성능 평가가 아닙니다.",
                "평가 분리는 등록된 평가 경로·읽을 수 있는 이미지 해시·알려진 계열 범위입니다.",
                "진단 예시는 최대 40행이며 대표 표본이나 전수 이미지 내용이 아닙니다.",
                "도구 사용 행은 실제 호스트 실행 영수증으로 묶였고, 웹 검색은 검증된 서비스 프로필이 있을 때만 쓰입니다."]}
        save(self.work / "report.json", report)
        progress = state.get("original_cursor", 0)
        total = state.get("inventory", {}).get("summary", {}).get("original_rows", 0)
        queue_total = self.corpus.queue_size() if self.corpus.meta('selection_complete') else 0
        disposed = self.corpus.db.execute('SELECT COUNT(*) FROM dispositions').fetchone()[0] if self.corpus.meta('selection_complete') else 0
        (self.work / "report.md").write_text("# KLaVA 전수 큐레이션\n\n"
            f"상태: `{actual}`. 대표 처리: {progress:,}/{queue_total:,}행. 결정적 처리: {disposed:,}행. 원본: {total:,}행.\n\n"
            f"실제 모델 실행: `{self.backend.live}`. 호출: {report['usage']['total_calls']:,}회.\n\n"
            f"출력 집계: {json.dumps(state.get('output_summary', {}), ensure_ascii=False)}\n\n"
            f"감독 표본: {json.dumps(report['supervision'], ensure_ascii=False)}\n\n"
            f"최근 회고: {json.dumps((report['retrospective'] or {}).get('escalations', []), ensure_ascii=False)}\n\n"
            "전체 행별 판정·출처는 inventory.sqlite, 호출·초안·수정·독립 검수는 journal.sqlite에 보존합니다.\n")
        return report

    def latest_retrospective(self):
        row = self.corpus.db.execute("SELECT payload FROM tuning ORDER BY rowid DESC LIMIT 1").fetchone()
        return json.loads(row[0]) if row else None

    def export(self, destination, partial=False):
        saved = self.graph.get_state(self.invoke_config)
        finished = not saved.next and saved.values.get("status") in ("completed", "quality_hold")
        # A synthesis-only run stopped at a batch boundary may export the batches it has committed,
        # but only on explicit request; the allocation is recomputed from committed results.
        boundary = (partial and self.config.synthesis_only and bool(saved.next)
                    and set(saved.next) <= {"synthesis_route", "synthesize_chunk", "synthesis_loops", "allocate"})
        if boundary and self.corpus.unfinished_loops():
            boundary = False  # a committed batch has not had its supervisor sample yet
        if not finished and not boundary:
            raise ValueError("only_finished_approved_results_can_be_exported")
        if boundary:
            self.corpus.allocate()
        if not self.backend.live:
            raise ValueError("test_doubles_cannot_export_training_data")
        dest = Path(destination).resolve()
        if dest.is_relative_to(Path(self.config.repo_root).resolve()) or dest.is_relative_to(Path(self.config.data_root).resolve()):
            raise ValueError("export_must_be_separate_from_originals_and_repository")
        self.corpus.verify_manifests()
        dest.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=".curation-export-", dir=dest))
        try:
            counts, excluded = {1: 0, 2: 0}, Counter()
            handles = {s: (temporary / f"stage{s}.jsonl").open("w") for s in counts}
            provenance = (temporary / "provenance.jsonl").open("w")
            try:
                cursor = self.corpus.db.execute("SELECT r.id,r.payload FROM results r JOIN allocation a ON a.id=r.id WHERE a.approved=1 ORDER BY r.stage,r.id")
                while True:
                    block = cursor.fetchmany(self.config.batch_size)
                    if not block:
                        break
                    records = []
                    for identity, payload in block:
                        record = json.loads(payload)
                        # The exported row carries its box frame for the loader; a recovery that changed boxes is
                        # left out and counted (it is repaired again, never shipped with guessed boxes).
                        row, excluded_reason = mark_box_frame(record)
                        if excluded_reason:
                            excluded[excluded_reason] += 1
                            continue
                        records.append((identity, {**record, "row": row}))
                    checks = self.label_checker([{"row": r["row"], "stage": r["stage"],
                        "require_think": r["job"].get("require_think", False)} for _, r in records])
                    for (identity, record), check in zip(records, checks, strict=True):
                        job = record["job"]
                        if not check["passed"]:
                            raise ValueError("export_label_check_failed")
                        if job.get("image") and digest(job["image"]) != job["image_sha256"]:
                            raise ValueError("export_image_changed")
                        if any(digest(e["image"]) != e["image_sha256"] for e in job.get("extra_images", [])):
                            raise ValueError("export_image_changed")
                        if job["operation"] != "unchanged" and record["independent_review"].get("decision") != "approve":
                            raise ValueError("independent_approval_missing")
                        validate_row_receipts(self.config.repo_root, record["row"],
                            [str(self.work / "batches"), *self.receipt_roots(record)], receipt_image(job))
                        if record.get("draft", {}).get("thread_id") and record["draft"]["thread_id"] == record["independent_review"].get("thread_id"):
                            raise ValueError("review_is_not_independent")
                        row = relocate_observations(record["row"], temporary / "observations", dest.resolve() / "observations")
                        handles[record["stage"]].write(encode(row) + "\n")
                        counts[record["stage"]] += 1
                        provenance.write(encode({"record_id": identity, **record,
                            "export_row_sha256": object_hash(record["row"]), "final_label_check": check}) + "\n")
            finally:
                for handle in handles.values():
                    handle.close()
                provenance.close()
            files = ("stage1.jsonl", "stage2.jsonl", "provenance.jsonl")
            observations = sorted((temporary / "observations").glob("*.png")) if (temporary / "observations").exists() else []
            self.corpus.verify_manifests()
            manifest = {"stage_rows": counts, "excluded_rows": dict(excluded), "selection": saved.values.get("selection"),
                "partial_synthesis_export": boundary,
                "stage_priority": self.config.stage_priority, "sha256": {name: digest(temporary / name) for name in files},
                "usage": self.journal.usage(include_calls=False), "history": str(self.work)}
            save(temporary / "provenance.json", manifest)
            for name in (*files, "provenance.json"):
                if (dest / name).exists() and digest(dest / name) != digest(temporary / name):
                    raise ValueError("refusing_to_overwrite_different_export")
            for name in (*files, "provenance.json"):
                (temporary / name).replace(dest / name)
            if observations:
                (dest / "observations").mkdir(exist_ok=True)
                for path in observations:
                    target = dest / "observations" / path.name
                    if not target.exists():
                        path.replace(target)
            return {"destination": str(dest), "stage1_rows": counts[1], "stage2_rows": counts[2], "excluded_rows": dict(excluded)}
        finally:
            shutil.rmtree(temporary)

    def close(self):
        self.corpus.close()
        super().close()
