"""Host-owned effort routing and observational, count-based token planning.

Planning targets never truncate answers, lower approval criteria, or change the
graph's model-call/time limits. Predictions do not establish quality equivalence.
"""
from __future__ import annotations

from collections import Counter
import math

from . import model_registry


def draft_effort(policy, job, revision, default="high"):
    """`default` is the registry's draft effort; the guarded policy lowers only a simple first repair to "medium"."""
    if policy == "high":
        return {"effort": default, "reason": "baseline_policy"}
    if revision > 0:
        return {"effort": default, "reason": "revision_requires_high"}
    taxonomies = job.get("source_taxonomies", [])
    simple = (not job.get("new", True) and job.get("operation") == "repair"
              and not job.get("require_think", True)
              and len(job.get("sources", [])) == 1 and len(taxonomies) == 1
              and all(t.get("difficulty") == "basic" and t.get("visual_type") == "photo"
                      and t.get("dialogue") == "single" and t.get("reasoning_needed") is False
                      for t in taxonomies))
    return {"effort": "medium" if simple else default,
            "reason": "simple_first_repair_with_high_review" if simple else "complex_or_unclassified"}


def request_model(role, config, effort=None):
    """The model field of a journal request: the role's registry pair (with the effort this call uses)."""
    return model_spec(role, config, effort)


def model_spec(role, config, effort=None):
    model, default = model_registry.of(config).pair(role)
    selected = effort or default
    if selected != default and not (config.writer_effort_policy == "guarded" and role == "draft" and selected == "medium"):
        raise ValueError("effort_change_outside_guarded_draft_policy")
    return model, selected


def token_plan(report, original_rows, new_attempts, total_budget=None):
    """Extrapolate a comparable baseline, including observed repairs/retries.

new_attempts counts candidate images, not guaranteed approvals. Original audit
tokens include all selected rows, including rows subsequently held or excluded.
"""
    if type(original_rows) is not int or type(new_attempts) is not int or min(original_rows, new_attempts) < 0:
        raise ValueError("row_counts_must_be_nonnegative_integers")
    if total_budget is not None and (type(total_budget) is not int or total_budget <= 0):
        raise ValueError("planning_token_budget_must_be_positive")
    state = report["state"]
    n = len(state["inventory"]["rows"])
    jobs = state.get("jobs", [])
    if n == 0 or not jobs:
        raise ValueError("baseline_requires_audits_and_completed_candidate_jobs")
    if len(state.get("audits", {})) != n or not all(j["id"] in state.get("outcomes", {}) for j in jobs):
        raise ValueError("baseline_work_not_complete")
    costs, missing = Counter(), 0
    for call in report["usage"]["calls"]:
        usage = call.get("token_usage")
        if not usage or not isinstance(usage.get("input"), int) or not isinstance(usage.get("output"), int):
            missing += 1
            continue
        # Reasoning is already part of output; cached input is still input.
        costs[call["role"]] += usage["input"] + usage["output"]
    if any(costs[r] <= 0 for r in ("audit", "draft", "review")):
        raise ValueError("baseline_missing_worker_token_evidence")
    per_candidate = (costs["draft"] + costs["review"]) / len(jobs)
    edited_fraction = sum(not j["new"] for j in jobs) / n
    original_cost = costs["audit"] / n + edited_fraction * per_candidate
    fixed = sum(v for k, v in costs.items() if k not in ("audit", "draft", "review"))
    variable = original_rows * original_cost + new_attempts * per_candidate
    # Explicit planning assumption, not a measured confidence interval.
    reserve_fraction = 0.20
    recommended = math.ceil(fixed + variable / (1 - reserve_fraction))
    budget = total_budget if total_budget is not None else recommended
    pool = max(0, budget - fixed) * (1 - reserve_fraction)
    scale = pool / variable if variable else 0
    return {
        "kind": "planning_target_not_hard_token_cap", "model_inference": False,
        "counts": {"original_rows": original_rows, "new_candidate_attempts": new_attempts,
                   "total_work_items": original_rows + new_attempts},
        "basis": {"baseline_original_rows": n, "baseline_candidate_jobs": len(jobs),
                  "original_edit_fraction": edited_fraction, "observed_role_tokens": dict(costs),
                  "unknown_usage_calls": missing, "baseline_live": report.get("live_model_run", False),
                  "effort_savings_assumed": 0, "original_tokens_per_row": round(original_cost, 2),
                  "candidate_tokens_per_attempt": round(per_candidate, 2)},
        "known_fixed_tokens": fixed, "expected_worker_tokens": math.ceil(variable),
        "recommended_total_tokens": recommended, "selected_planning_budget": budget,
        "additional_reserve_fraction": reserve_fraction,
        "row_targets": {"original_pipeline": round(original_cost * scale, 2) if original_rows else None,
                        "new_candidate_pipeline": round(per_candidate * scale, 2) if new_attempts else None},
        "assessment": "below_observed_baseline_reduce_scope_or_recalibrate" if budget < recommended else "baseline_scenario_with_reserve",
        "limitations": ["동일한 난이도·이미지 구성·수정률을 가정한 시나리오이며 큰 데이터로의 외삽은 재보정이 필요합니다.",
                        "실측에는 기존 재수정 비용이 포함됩니다. 작업 예산의 20%를 추가 변동 여유로 남기며 통계적 신뢰구간이나 비용 상한이 아닙니다.",
                        "미확인 호출 사용량은 추정으로 채우지 않았습니다. 캐시 토큰을 빼거나 추론 토큰을 중복 합산하지 않습니다.",
                        "행당 목표는 첫 검수부터 필요한 수정·독립 재검수까지 포함합니다. 합성 수량은 승인 수가 아니라 시도 수입니다.",
                        "예산 부족 시 범위·예산·보정 실증을 조정합니다. 답변/think를 잘라내거나 검수 기준을 낮추지 않습니다."]}
