"""Improvement loop: writing notes for low-approval synthesis recipes, tried A/B and kept only when approval rises.

The run itself finds why a recipe's rows are held, tries a fix and checks in the next attempts whether it worked;
this is not left to the user. At each retrospective the model proposes one note per low-approval
recipe (aimed at one repeated hold cause). The host gives it to the writers of a share of that recipe's next attempts
(arm "trial") while the rest keep the notes in force (arm "control"), and decides from the committed outcomes:

- adopt: the trial arm's final approval rate is higher (one-sided Fisher exact test) and the supervisor did not reject
  more of its rows; the note joins the recipe's notes in force.
- drop: it did not help (or hurt); the recipe's failure count grows, and after `improvement_max_failures` the recipe
  may fall back to a lower weight.
- continue: too few attempts yet, or ahead at twice the minimum arm size but not clearly (EXTEND_P): kept up to
  EXTEND_FACTOR times it.
- stalled: the recipe stopped being drawn before a verdict; the slot is freed and no failure is counted.

Notes reach writers only (graph.writer_guidance): the reviewer and the supervisor judge against the recipe itself, so
a note can raise approval only by making rows that pass the same review. Every decision is deterministic from the
committed results, recorded in the retrospective input (frozen) and in the tuning record.
"""
from __future__ import annotations

import json
from math import comb
import re

from .data import object_hash

CODE = re.compile(r"^[a-z][a-z0-9_]*(?::|$)")  # a host check code ("stage2_cannot_contain_caption", "x:detail")
MAX_ADOPTED = 4
# A trial still ahead at twice the minimum arm size with p below EXTEND_P keeps running up to EXTEND_FACTOR times it:
# notes that were ahead were otherwise dropped at the batch limit. Simulated (23% vs 36%, p < 0.15): such a gain is
# found 45% of the time at 37 per arm and 65% at 64; over a whole trial adoption rises from 47-48% to 54-62%, and a
# useless note's from 10-12% to 13-14%.
EXTEND_P = 0.3
EXTEND_FACTOR = 4


def empty():
    return {"adopted": {}, "active": {}, "failures": {}, "history": []}


def p_value(approved_trial, trials, approved_control, controls):
    """One-sided Fisher exact test: the chance of at least this many trial approvals if both arms approve alike."""
    if not trials or not controls:
        return 1.0
    total, approved = trials + controls, approved_trial + approved_control
    return sum(comb(approved, k) * comb(total - approved, trials - k)
               for k in range(approved_trial, min(approved, trials) + 1)) / comb(total, trials)


def arm(trial, source_id):
    return "trial" if int(object_hash([trial["trial"], source_id])[:8], 16) / 0xFFFFFFFF < trial["share"] else "control"


def guidance(state, recipe_id, source_id):
    """The writer guidance a new job of this recipe gets under `state` (the batch's frozen writing notes), or None."""
    adopted = list((state.get("adopted") or {}).get(recipe_id, []))
    trial = (state.get("active") or {}).get(recipe_id)
    if not trial:
        return {"notes": adopted} if adopted else None
    side = arm(trial, source_id)
    return {"trial": trial["trial"], "arm": side, "notes": adopted + ([trial["note"]] if side == "trial" else [])}


def arm_counts(db, trial_id):
    """Committed outcomes (after supervisor holds) and supervisor decisions per arm of a trial."""
    counts = {a: {"attempts": 0, "approved": 0, "supervised": 0, "supervisor_rejected": 0} for a in ("trial", "control")}
    for status, side in db.execute("SELECT status, json_extract(payload,'$.job.writer_guidance.arm') FROM results "
                                   "WHERE json_extract(payload,'$.job.writer_guidance.trial')=?", (trial_id,)):
        if side in counts:
            counts[side]["attempts"] += 1
            counts[side]["approved"] += status == "approved"
    for decision, side in db.execute(
            "SELECT s.decision, json_extract(r.payload,'$.job.writer_guidance.arm') FROM supervision s JOIN results r "
            "ON r.id=s.result_id WHERE json_extract(r.payload,'$.job.writer_guidance.trial')=?", (trial_id,)):
        if side in counts and decision in ("approve", "reject"):
            counts[side]["supervised"] += 1
            counts[side]["supervisor_rejected"] += decision == "reject"
    return counts


def decide(trial, counts, position, cfg):
    """adopt, drop, stall or continue an active trial, with the numbers behind the verdict."""
    t, c = counts["trial"], counts["control"]
    m = cfg.improvement_min_attempts
    fewer = min(t["attempts"], c["attempts"])
    p = p_value(t["approved"], t["attempts"], c["approved"], c["attempts"])
    better = fewer > 0 and t["approved"] / t["attempts"] > c["approved"] / c["attempts"]
    harm = t["supervisor_rejected"] > c["supervisor_rejected"] + 1
    age = position - trial["started_position"]
    if harm:
        verdict = "drop"
    elif fewer >= m and better and p < (0.1 if fewer < 2 * m else 0.15):
        verdict = "adopt"
    elif fewer >= m and not better:
        verdict = "drop"
    elif fewer >= EXTEND_FACTOR * m or (fewer >= 2 * m and p >= EXTEND_P) or age >= cfg.improvement_max_trial_batches:
        verdict = "adopt" if better and fewer >= 8 and p < 0.1 else "drop"
    elif "seen" in trial and t["attempts"] + c["attempts"] == trial["seen"]:
        # No attempt since the last applied retrospective: the recipe is no longer drawn (the web recipes once the
        # search credits run low, or an attempt cap). What it has is judged as at the batch limit; a note left
        # undecided frees the slot without counting a failure.
        if better and fewer >= 8 and p < 0.1:
            verdict = "adopt"
        elif not better and fewer >= 8:
            verdict = "drop"
        else:
            verdict = "stalled"
    else:
        verdict = "continue"
    # The note and its cause travel with the verdict: a trial ended now is not yet in the candidates' history, and the
    # retrospective could not otherwise tell which notes had just failed.
    return {"trial": trial["trial"], "recipe": trial["recipe"], "note": trial.get("note"), "cause": trial.get("cause"),
            "verdict": verdict, "p_value": round(p, 4), "batches": age, "arms": counts, "supervisor_harm": harm}


def recipe_evidence(db, recipe_id, limit=60):
    """Recent held rows of a recipe: host check codes counted, reviewer and supervisor sentences sampled (two per row)."""
    codes, sentences, rows = {}, [], 0
    for (payload,) in db.execute("SELECT payload FROM results WHERE status='held' AND "
                                 "json_extract(payload,'$.job.task_recipe.id')=? ORDER BY rowid DESC LIMIT ?", (recipe_id, limit)):
        result, taken = json.loads(payload), 0
        rows += 1
        # A supervisor's hold already copies its sentences into reasons: each sentence once.
        reasons = dict.fromkeys(str(r) for r in [*result.get("reasons", []), *((result.get("supervision") or {}).get("reasons") or [])])
        for text in reasons:
            if CODE.match(text):
                code = text.split(":", 1)[0]
                codes[code] = codes.get(code, 0) + 1
            elif taken < 2 and len(sentences) < 12:
                sentences.append(text[:300])
                taken += 1
    return {"held_rows_read": rows, "host_check_codes": dict(sorted(codes.items(), key=lambda kv: -kv[1])[:8]),
            "review_and_supervisor_reasons": sentences}


def improvement_input(db, cfg, recipes, state, position, cumulative, recent=None):
    """Trial verdicts as of this batch and the recipes that may get a new note (lowest approval first).

    `recent` (attempts per recipe since the last retrospective) leaves out recipes no longer drawn: a trial of one
    would only hold a slot until it stalls."""
    decisions = [decide(trial, arm_counts(db, trial["trial"]), position, cfg) for trial in state["active"].values()]
    # A note adopted now is in force from this retrospective on: a new note for the recipe is written knowing it (not
    # with the notes in force still empty).
    adopting = {}
    for d in decisions:
        if d["verdict"] == "adopt" and d.get("note"):
            adopting.setdefault(d["recipe"], []).append(d["note"])
    ended = {d["recipe"] for d in decisions if d["verdict"] != "continue"}
    active = sorted(r for r in state["active"] if r not in ended)
    # Failures after this retrospective's verdicts: a recipe dropped now for the last allowed time gets no new note.
    failures = dict(state["failures"])
    for d in decisions:
        if d["verdict"] == "drop":
            failures[d["recipe"]] = failures.get(d["recipe"], 0) + 1
    exhausted = sorted(r for r, n in failures.items() if n >= cfg.improvement_max_failures)
    candidates, not_drawn = [], []
    for recipe in recipes:
        entry = cumulative.get(recipe.id) or {"attempts": 0, "approved": 0}
        if recipe.id in active or recipe.id in exhausted or entry["attempts"] < cfg.improvement_min_evidence:
            continue
        rate = entry["approved"] / entry["attempts"]
        if rate >= cfg.improvement_low_rate:
            continue
        if recent is not None and not (recent.get(recipe.id) or {}).get("attempts"):
            not_drawn.append(recipe.id)
        else:
            candidates.append({"recipe": recipe.id, "instruction": recipe.instruction, "required_tools": recipe.required_tools,
                               "attempts": entry["attempts"], "approved": entry["approved"], "approval_rate": round(rate, 3),
                               "adopted_notes": [*getattr(recipe, "writer_notes", []),
                                                 *[*state["adopted"].get(recipe.id, []), *adopting.get(recipe.id, [])][-MAX_ADOPTED:]],
                               "history": [h for h in state["history"] if h["recipe"] == recipe.id][-4:],
                               "evidence": recipe_evidence(db, recipe.id)})
    candidates.sort(key=lambda c: (c["approval_rate"], c["recipe"]))
    return {"position": position, "decisions": decisions, "active": active, "exhausted": exhausted,
            "free_slots": max(0, cfg.improvement_max_active - len(active)), "candidates": candidates, "not_drawn": not_drawn,
            "trial": {"share": cfg.improvement_trial_share, "min_attempts_per_arm": cfg.improvement_min_attempts,
                      "low_rate": cfg.improvement_low_rate}}


def apply(state, improving, notes, batch, cfg):
    """The new state after this retrospective's verdicts and notes; returns (state, started, refused)."""
    state = json.loads(json.dumps(state))
    for decision in improving["decisions"]:
        if decision["verdict"] == "continue":
            if decision["recipe"] in state["active"]:  # attempts so far, for the next retrospective's stall check
                state["active"][decision["recipe"]]["seen"] = sum(a["attempts"] for a in decision["arms"].values())
            continue
        trial = state["active"].pop(decision["recipe"], None)
        if trial is None:
            continue
        if decision["verdict"] == "adopt":
            state["adopted"][trial["recipe"]] = [*state["adopted"].get(trial["recipe"], []), trial["note"]][-MAX_ADOPTED:]
        elif decision["verdict"] == "drop":
            state["failures"][trial["recipe"]] = state["failures"].get(trial["recipe"], 0) + 1
        state["history"].append({**{k: trial[k] for k in ("trial", "recipe", "note", "cause", "started_batch")},
                                 "ended_batch": batch, **{k: decision[k] for k in ("verdict", "p_value", "arms")}})
    allowed = {c["recipe"] for c in improving["candidates"]}
    started, refused = [], []
    for note in notes:
        if note["recipe"] not in allowed or note["recipe"] in state["active"]:
            refused.append({**note, "refused": "not_a_candidate"})
        elif state["failures"].get(note["recipe"], 0) >= cfg.improvement_max_failures:
            refused.append({**note, "refused": "exhausted"})
        elif len(state["active"]) >= cfg.improvement_max_active:
            refused.append({**note, "refused": "no_free_slot"})
        else:
            trial = {"trial": object_hash(["trial", batch, note["recipe"], note["note"]])[:16], "recipe": note["recipe"],
                     "note": note["note"], "cause": note["cause"], "share": cfg.improvement_trial_share,
                     "started_batch": batch, "started_position": improving["position"]}
            state["active"][note["recipe"]] = trial
            started.append(trial)
    return state, started, refused


def writing_notes(state):
    """What batches read from the tuning: notes in force and active trials."""
    return {"adopted": state["adopted"], "active": state["active"]}
