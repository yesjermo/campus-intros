"""Training and offline evaluation. EVERYTHING REPORTED HERE IS SIMULATED.

Pipeline (all reproducible from a seed):
  1. history   weeks 1-10 under the rules baseline with exploration
  2. train     logistic models on weeks 1-8, chronological holdout on weeks 9-10;
               features come from the snapshot stored at recommendation time
  3. arms      weeks 11-14, same simulated students, common random numbers:
               adaptive vs fixed follow-up (same question budget), check-in only,
               profile-only vs plan-aware ranking, greedy vs global allocation
"""
from __future__ import annotations

import collections
import time
from typing import Iterable

from .questions import FOLLOWUPS
from ..core.events import chronological_split, guard_domain, per_100
from ..core.matching import benchmark
from ..core.models import LogisticModel, classification_metrics
from .scoring import (
    INTEREST_FEATURES, INTEREST_RULES, PLAN_FEATURES, PLAN_RULES, PROFILE_FEATURES, PROFILE_RULES, Scorer,
)
from .simulate import Policy, World, make_engine

HISTORY_WEEKS = 12
TRAIN_CUTOFF_WEEK = 10  # weeks < 10 train, 10-12 holdout
EVAL_WEEKS = range(13, 21)
DEFAULT_SCALE = 1.5


def run_history(world: World, weeks: int = HISTORY_WEEKS):
    engine = make_engine(world)
    past: set = set()
    results = []
    for w in range(1, weeks + 1):
        results.append(world.run_week(w, engine, Policy("history_rules_explore", explore=0.3), past))
    return results


def interest_rows(exposures: Iterable[dict]) -> list[dict]:
    # mutual-interest outcome is defined given that BOTH viewed the introduction
    return [{**r["x_interest"], **{"_y": int(r["mutual"]), "_week": r["week"], "domain": r["domain"]}}
            for r in exposures if r["both_viewed"]]


def profile_rows(exposures: Iterable[dict]) -> list[dict]:
    return [{**r["x_profile"], **{"_y": int(r["mutual"]), "_week": r["week"], "domain": r["domain"]}}
            for r in exposures if r["both_viewed"]]


def plan_rows(exposures: Iterable[dict]) -> list[dict]:
    # plan acceptance is defined given mutual interest and exposure to that plan
    out = []
    for r in exposures:
        if r["mutual"] and r["plan"] is not None:
            out.append({**r["x_plan"], "_y": int(bool(r["plan_accepted"])), "_week": r["week"], "domain": r["domain"]})
            if r.get("replan"):
                rp = r["replan"]
                out.append({**rp["x_plan"], "_y": int(rp["accepted"]), "_week": r["week"], "domain": r["domain"]})
    return out


def _fit_and_holdout(name, features, rows, rules, cutoff):
    rows = guard_domain(rows, "dating")
    train, test = chronological_split(rows, "_week", cutoff)
    model = LogisticModel.fit(name, features, train, [r["_y"] for r in train], C=1.0)
    y = [r["_y"] for r in test]
    model.metrics = {
        "train_n": len(train), "train_weeks": f"1-{cutoff - 1}", "holdout_weeks": f"{cutoff}+",
        "holdout_logistic": classification_metrics([model.predict(r) for r in test], y),
        "holdout_rules_baseline": classification_metrics([rules.predict(r) for r in test], y),
        "coefficients": {f: round(c, 3) for f, c in zip(features, model.coef)},
    }
    return model


def train_models(exposures: list[dict], cutoff: int = TRAIN_CUTOFF_WEEK) -> dict:
    return {
        "interest": _fit_and_holdout("mutual_interest_lr", INTEREST_FEATURES, interest_rows(exposures), INTEREST_RULES, cutoff),
        "profile": _fit_and_holdout("mutual_interest_profile_lr", PROFILE_FEATURES, profile_rows(exposures), PROFILE_RULES, cutoff),
        "plan": _fit_and_holdout("plan_acceptance_lr", PLAN_FEATURES, plan_rows(exposures), PLAN_RULES, cutoff),
    }


def arm_metrics(results) -> dict:
    ex = [e for r in results for e in r.exposures]
    n = len(ex)
    views = sum(e["viewed_a"] + e["viewed_b"] for e in ex)
    mutual = sum(e["mutual"] for e in ex)
    accepted = sum(bool(e["plan_accepted"]) for e in ex)
    replans = [e["replan"] for e in ex if e["replan"]]
    accepted_any = accepted + sum(r["accepted"] for r in replans)
    both = sum(e["both_viewed"] for e in ex)
    matched = sum(2 * len(r.exposures) for r in results)
    with_edge = sum(r.with_edge for r in results)
    participants = sum(r.participants for r in results)
    return {
        "assigned_introductions": n,
        "participant_weeks": participants,
        "view_rate": per_100(views, 2 * n),
        "both_viewed_rate": per_100(both, n),
        "mutual_yes_per_100": per_100(mutual, n),
        "mutual_yes_per_100_both_viewed": per_100(mutual, both),
        "accepted_plans_per_100": per_100(accepted, n),
        "accepted_plans_incl_replan_per_100": per_100(accepted_any, n),
        "interested_different_plan": len(replans),
        "eligible_user_coverage": per_100(matched, with_edge),
        "users_with_mutual_yes_per_100_eligible": per_100(2 * mutual, with_edge),
        "eligible_user_weeks": with_edge,
        "followups_asked_per_participant": round(sum(r.followups_asked for r in results) / max(1, participants), 3),
        "followups_skipped_low_value": sum(r.followups_skipped_low_value for r in results),
        "cross_campus_share": per_100(sum(e["cross_campus"] for e in ex), n),
        "plan_first_share": per_100(sum(e["mode"] == "plan_first" for e in ex), n),
        "optimization_score_total": round(sum(r.total_edge_score for r in results), 2),
    }


def run_arm(world: World, scorer: Scorer, policy: Policy, weeks=EVAL_WEEKS, history_pairs: set | None = None):
    engine = make_engine(world, scorer)
    past = set(history_pairs or set())
    return [world.run_week(w, engine, policy, past) for w in weeks]


def labeled_extraction(path: str = "tests/fixtures/extraction_labeled.json") -> dict:
    """Accuracy on hand-written texts. This set was used while developing the
    parser, so it is a development set, not a blind test."""
    import json
    import os
    from .extraction import extract
    if not os.path.exists(path):
        return {}
    items = json.load(open(path))["items"]
    per = collections.defaultdict(lambda: [0, 0])
    exact = 0
    for it in items:
        got = extract(it["text"]).fields
        ok_all = True
        for f in ("activity", "availability", "budget"):
            g, w = got.get(f), it[f]
            ok = (sorted(g) == sorted(w)) if f == "activity" and g and w else g == w
            per[f][0] += ok
            per[f][1] += 1
            ok_all &= ok
        exact += ok_all
    return {"label": "Hand-written texts with hand labels (development set, n=%d)" % len(items),
            "field_accuracy": {f: per_100(c, n) for f, (c, n) in per.items()},
            "all_fields_correct": per_100(exact, len(items))}


def extraction_report(results) -> dict:
    rows = [x for r in results for x in r.extraction]
    per = collections.defaultdict(lambda: [0, 0])
    for x in rows:
        for f, ok in x["correct"].items():
            per[f][0] += ok
            per[f][1] += 1
    amb = [x for x in rows if x["labels"].get("availability", "__") is None]
    return {
        "label": "Simulated free-text check-ins (template-generated), scored against the text's intended fields",
        "n_texts": len(rows),
        "field_accuracy": {f: per_100(c, n) for f, (c, n) in per.items()},
        "ambiguous_left_unset": per_100(sum("availability" not in x["proposed"] for x in amb), len(amb)),
        "examples": [{"text": x["text"], "proposed": x["proposed"], "correct": x["correct"]} for x in rows[:6]],
        "hand_labeled": labeled_extraction(),
    }


def full_report(seed: int = 7, models: dict | None = None, history=None, scale: float = DEFAULT_SCALE) -> dict:
    t0 = time.time()
    world = World(seed, scale)
    history = history or run_history(world)
    hist_ex = [e for r in history for e in r.exposures]
    models = models or train_models(hist_ex)
    learned = Scorer(models["interest"], models["plan"], models["profile"])
    pairs = {frozenset((e["a"], e["b"])) for e in hist_ex}

    picks = collections.Counter(a["question_id"] for r in history for a in r.answers if a["question_id"].startswith("q_"))
    fixed_qid = picks.most_common(1)[0][0]

    arms = {
        "adaptive_planaware_global": Policy("adaptive_planaware_global"),
        "fixed_followup": Policy("fixed_followup", followup="fixed", fixed_qid=fixed_qid),
        "checkin_only": Policy("checkin_only", followup="none"),
        "profile_only_ranking": Policy("profile_only_ranking", profile_only=True),
        "greedy_allocation": Policy("greedy_allocation", allocation="greedy"),
    }
    arm_results = {k: run_arm(world, learned, p, history_pairs=pairs) for k, p in arms.items()}
    metrics = {k: arm_metrics(v) for k, v in arm_results.items()}

    def compare(a, b, keys=("mutual_yes_per_100", "accepted_plans_per_100", "accepted_plans_incl_replan_per_100",
                            "view_rate", "eligible_user_coverage")):
        return {"arms": [a, b], "metrics": {k: {a: metrics[a][k], b: metrics[b][k]} for k in keys}}

    return {
        "label": "SIMULATED RESULTS: fictional students and simulated outcomes. Not evidence of real-world effects; "
                 "a real pilot is needed to measure whether these changes improve outcomes.",
        "seed": seed,
        "population": {"students": len(world.students), "institutions": len({s.institution_id for s in world.students.values()})},
        "design": {
            "history_weeks": f"1-{HISTORY_WEEKS} (rules baseline, 30% exploration)",
            "model_training": f"weeks 1-{TRAIN_CUTOFF_WEEK - 1}, chronological holdout weeks {TRAIN_CUTOFF_WEEK}-{HISTORY_WEEKS}",
            "evaluation_weeks": f"{EVAL_WEEKS.start}-{EVAL_WEEKS.stop - 1}, common random numbers across arms",
            "question_budget": "2 check-in questions + at most 1 follow-up",
            "fixed_followup_question": fixed_qid,
            "fixed_followup_text": next((q.text for q in FOLLOWUPS if q.id == fixed_qid), fixed_qid),
            "fixed_question_rule": "the follow-up the adaptive policy picked most often in history (strongest single fixed question)",
            "allocation_objective": "mutual-interest probability; one introduction per user per batch",
        },
        "models": {k: m.metrics for k, m in models.items()},
        "arms": metrics,
        "comparisons": {
            "fixed_vs_adaptive_questions": compare("fixed_followup", "adaptive_planaware_global"),
            "checkin_only_vs_adaptive": compare("checkin_only", "adaptive_planaware_global"),
            "profile_only_vs_plan_aware": compare("profile_only_ranking", "adaptive_planaware_global"),
            "greedy_vs_global_allocation": compare("greedy_allocation", "adaptive_planaware_global",
                                                   ("mutual_yes_per_100", "accepted_plans_per_100", "eligible_user_coverage")),
        },
        "optimization_totals": {k: metrics[k]["optimization_score_total"] for k in ("greedy_allocation", "adaptive_planaware_global")},
        "extraction": extraction_report(history),
        "matching_benchmark": benchmark(),
        "runtime_seconds": round(time.time() - t0, 1),
        "_models": models,
        "_history": history,
    }
