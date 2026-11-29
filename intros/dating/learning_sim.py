"""Learning over time, from a cold start. ALL RESULTS ARE SIMULATED.

Each arm replays the same weeks for the same fictional students (common random
numbers) and makes two introductions per student per week:

  slot 1  "best match": global matching on predicted mutual interest
  slot 2  either the next-best match, or "Something different": a novel
          introduction (new activity / school / stage) whose predicted
          interest still clears a floor, chosen by mean or by Thompson sampling

Arms
  static            v1 engine: rules models, population base rates, no learning
  learning          habits + taste vectors + periodic model refits; slot 2 = next best
  learning_novel    same learning; slot 2 = most likely novel pick (no exploration)
  learning_thompson same learning; slot 2 = Thompson-sampled novel pick

The simulator knows each student's true preferences, so it also reports what
no real deployment can: the oracle (best possible) matching and the regret
against it, and the accuracy ceiling of a perfect model.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

import networkx as nx

from ..config import settings
from ..core.embeddings import TasteModel
from ..core.events import per_100
from ..core.matching import allocate, blocking_pairs
from ..core.models import LogisticModel, classification_metrics
from .domain import ACTIVITIES, BUDGETS, WINDOWS, plan_from_key
from .learning import new_habits, observe_fields, observe_met, observe_plan, observe_prompt_like
from .profile import prompt_topics
from .questions import ALL_QUESTIONS, is_known
from .scoring import INTEREST_FEATURES, PLAN_FEATURES, Scorer
from .simulate import World, WeekResult, week_start

WEEKS = 16
BROWSE_CARDS = 4
FLOOR = 0.25


@dataclass
class LearningPolicy:
    name: str
    learn: bool = True
    second_slot: str = "next_best"  # next_best | novel_mean | novel_thompson
    refit_every: int = 4
    min_rows: int = 150
    live_taste: bool = True


@dataclass
class ArmState:
    policy: LearningPolicy
    engine: object
    past: set = field(default_factory=set)
    exposures: list = field(default_factory=list)
    signals: list = field(default_factory=list)  # (u, v, liked) one-sided
    browse: list = field(default_factory=list)  # (week, u, v, liked)
    checkins: list = field(default_factory=list)  # (week, {uid: confirmed fields})
    answers: list = field(default_factory=list)  # question answers, for answer-rate estimates
    weeks: list = field(default_factory=list)
    tracked: dict = field(default_factory=dict)


def _oracle_value(world: World, w: int, edges) -> tuple[float, dict]:
    """True P(mutual | both view, chat-first) for every eligible edge, and the
    best achievable matching total under the truth."""
    true = {}
    g = nx.Graph()
    for a, b, _ in edges:
        t = world.true_interest(a, b, w, None, False) * world.true_interest(b, a, w, None, False)
        true[frozenset((a, b))] = t
        g.add_edge(a, b, weight=t)
    m = nx.max_weight_matching(g, maxcardinality=False)
    return sum(g[u][v]["weight"] for u, v in m), true


def run_arm(world: World, policy: LearningPolicy, weeks: int = WEEKS, tracked_ids=()) -> ArmState:
    from .simulate import make_engine
    eng = make_engine(world, Scorer())
    eng.use_personal_probs = policy.learn
    st = ArmState(policy, eng)
    for uid in tracked_ids:
        st.tracked[uid] = []
    for w in range(1, weeks + 1):
        st.weeks.append(_week(world, st, w))
        if policy.learn:
            _refit(st, w)
    return st


def _refit(st: ArmState, w: int) -> None:
    sc = st.engine.scorer
    if st.signals:
        sc.taste = TasteModel().fit(st.signals)
    if w % st.policy.refit_every == 0:
        rows = [e for e in st.exposures if e["both_viewed"]]
        if len(rows) >= st.policy.min_rows:
            sc.interest_model = LogisticModel.fit("interest_online", INTEREST_FEATURES, [e["x_interest"] for e in rows],
                                                  [int(e["mutual"]) for e in rows])
        prow = [e for e in st.exposures if e["mutual"] and e["plan"]]
        if len(prow) >= 60 and len({bool(e["plan_accepted"]) for e in prow}) == 2:
            sc.plan_model = LogisticModel.fit("plan_online", PLAN_FEATURES, [e["x_plan"] for e in prow],
                                              [int(bool(e["plan_accepted"])) for e in prow])


def _week(world: World, st: ArmState, w: int) -> dict:
    from .simulate import Policy
    eng, pol = st.engine, st.policy
    now = week_start(w)
    eng.now = now
    eng.past_pairs = st.past
    eng.states = {}
    res = WeekResult()
    for uid in sorted(world.students):
        s = world.checkin(uid, w, now, res)
        if s is not None:
            eng.states[uid] = s
            if pol.learn:
                h = eng.habits.setdefault(uid, new_habits())
                c = s.confirmed()
                observe_fields(h, c, now, next((fv.source for fv in s.expiring.values()), "tap"))
    parts = sorted(eng.states)
    decisions = {}
    asked = 0
    for uid in parts:
        d = eng.next_question(uid, pool=parts)
        decisions[uid] = d
        if not d.ask:
            continue
        q = ALL_QUESTIONS[d.ask.question_id]
        if is_known(q, eng.confirmed(uid)):
            continue
        ans = world.followup_answer(uid, q.id, w)
        asked += 1
        res.answers.append({"question_id": q.id, "answer": ans, "week": w, "user": uid})
        upd = q.answer(ans).updates
        if upd:
            eng.states[uid] = eng.apply(eng.states[uid], upd)
            if pol.learn:
                observe_fields(eng.habits[uid], upd, now, "followup")

    # browse deck: quick one-sided likes that teach taste (learning arms and static alike log them)
    rngb = world.crn.rng("browse", w)
    for uid in parts:
        cands = eng.eligible_ids(uid, parts)
        if not cands:
            continue
        for v in rngb.sample(cands, min(BROWSE_CARDS, len(cands))):
            liked = world.crn.u("browse_like", w, uid, v) < world.true_interest(uid, v, w, None, False)
            st.signals.append((uid, v, int(liked)))
            # a like lands on ONE prompt: the one closest to what this person is drawn to
            vp = world.students[v].prompts
            pick = max(vp, key=lambda p: len(set(p["topics"]) & set(world.truths[uid].topics))) if vp else None
            st.browse.append((w, uid, v, int(liked), pick["prompt_id"] if (pick and liked) else None))
            if pol.learn:
                h = eng.habits.setdefault(uid, new_habits())
                observe_prompt_like(h, pick["topics"] if pick else [], prompt_topics(vp), now, bool(liked))
                if eng.scorer.taste is not None and pol.live_taste:
                    eng.scorer.taste.online_update(uid, v, int(liked))
    st.checkins.append((w, {uid: eng.states[uid].confirmed() for uid in parts}))
    st.answers.extend(res.answers)

    # slot 1: best match (global matching on predicted mutual interest)
    edges = eng.edges(parts)
    feats = {}
    alloc1 = allocate("global", edges, 1, settings.min_edge_score)
    oracle_total, true = _oracle_value(world, w, edges)
    chosen1 = [frozenset((a, b)) for a, b, _ in alloc1.pairs]
    regret = oracle_total - sum(true[k] for k in chosen1)
    unstable = blocking_pairs(edges, alloc1)

    # slot 2
    taken = set(chosen1)
    rest = [(a, b, s) for a, b, s in edges if frozenset((a, b)) not in taken]
    novelty = {}
    if pol.second_slot != "next_best":
        trng = world.crn.rng("thompson", pol.name, w)
        sampled = pol.second_slot == "novel_thompson"
        cand2 = []
        for a, b, mean in rest:
            if mean < FLOOR:
                continue
            na, ra = eng.novelty(a, b, None)
            nb, rb = eng.novelty(b, a, None)
            if (na + nb) / 2 < 0.5:
                continue
            novelty[frozenset((a, b))] = (ra, rb)
            score = mean
            if sampled:
                score = eng.scorer.interest_draw(world.students[a], world.students[b], eng.confirmed(a), eng.confirmed(b), trng)
            cand2.append((a, b, score))
        alloc2 = allocate("global", cand2, 1, settings.min_edge_score)
    else:
        alloc2 = allocate("global", rest, 1, settings.min_edge_score)

    mean_of = {frozenset((a, b)): s for a, b, s in edges}
    pseudo = Policy(pol.name)
    week_rows = []
    for slot, alloc in (("best", alloc1), ("second", alloc2)):
        for a, b, _ in alloc.pairs:
            a, b = min(a, b), max(a, b)
            k = frozenset((a, b))
            st.past.add(k)
            row = world.outcome(w, now, eng, a, b, mean_of[k], pseudo)
            row.update({"slot": slot, "p_mean": mean_of[k], "p_true": true[k], "novel": k in novelty})
            week_rows.append(row)
            eng.history.setdefault(a, []).append(b)
            eng.history.setdefault(b, []).append(a)
            _learn_from_outcome(st, row, now)
    st.exposures.extend(week_rows)

    # metrics for this week
    bv = [r for r in week_rows if r["both_viewed"]]
    out = {"week": w, "participants": len(parts), "questions_per_checkin": round(asked / max(1, len(parts)), 3),
           "intros": len(week_rows), "regret_best_slot": round(regret, 3),
           "regret_per_100_users": round(100 * regret / max(1, len(parts)), 2),
           "oracle_total": round(oracle_total, 3), "blocking_pairs": unstable,
           "met_per_100": per_100(sum(bool(r.get("met")) for r in week_rows), len(week_rows))["per_100"]}
    for slot in ("best", "second"):
        rs = [r for r in week_rows if r["slot"] == slot]
        out[f"{slot}_n"] = len(rs)
        out[f"{slot}_mutual_per_100"] = per_100(sum(r["mutual"] for r in rs), len(rs))["per_100"]
        out[f"{slot}_plans_per_100"] = per_100(sum(bool(r["plan_accepted"]) for r in rs), len(rs))["per_100"]
        out[f"{slot}_novel_share"] = per_100(sum(r["novel"] for r in rs), len(rs))["per_100"]
        out[f"{slot}_mutual"] = sum(r["mutual"] for r in rs)
    if len({r["mutual"] for r in bv}) == 2:
        out["auc_model"] = classification_metrics([r["p_mean"] for r in bv], [int(r["mutual"]) for r in bv]).get("auc")
        out["auc_ceiling"] = classification_metrics([r["p_true"] for r in bv], [int(r["mutual"]) for r in bv]).get("auc")
    out["habit_error"] = _habit_error(world, eng, parts) if pol.learn else _habit_error(world, None, parts)

    for uid in st.tracked:
        st.tracked[uid].append(_track(world, st, uid, w, decisions.get(uid), week_rows))
    return out


def _learn_from_outcome(st: ArmState, row: dict, now) -> None:
    eng = st.engine
    for u, v, side in ((row["a"], row["b"], "a"), (row["b"], row["a"], "b")):
        resp = row[f"response_{side}"]
        if resp in ("yes", "pass"):
            st.signals.append((u, v, int(resp == "yes")))
            if st.policy.learn and st.policy.live_taste and eng.scorer.taste is not None:
                eng.scorer.taste.online_update(u, v, int(resp == "yes"))
        again = row.get(f"again_{side}")
        if row.get("met") and again:
            # "We met" + "would see again" is the strongest taste signal: counted twice
            st.signals.extend([(u, v, int(again == "yes"))] * 2)
            if st.policy.learn:
                plan = plan_from_key((row.get("replan") or {}).get("plan") or row["plan"]) if row["plan"] else None
                observe_met(eng.habits.setdefault(u, new_habits()), plan, True, again, now)
    if not st.policy.learn or not row["mutual"] or not row["plan"]:
        return
    plan = plan_from_key(row["plan"])
    for u in (row["a"], row["b"]):
        h = eng.habits.setdefault(u, new_habits())
        if row["plan_accepted"]:
            observe_plan(h, plan, True, now)
        elif row.get("replan") and row["replan"]["by"] == u:
            observe_plan(h, plan, False, now, avoided_window=plan.window)
            if row["replan"]["accepted"]:
                observe_plan(h, plan_from_key(row["replan"]["plan"]), True, now)


def _habit_error(world: World, eng, parts) -> float:
    """Mean absolute error between believed and true P(free) per window."""
    from .scoring import WINDOW_BASE_RATE
    errs = []
    for uid in parts:
        truth = world.truths[uid].avail_p
        h = eng.habits.get(uid) if eng is not None else None
        for win, p in truth.items():
            errs.append(abs((h.p("window", win) if h else WINDOW_BASE_RATE[win]) - p))
    return round(sum(errs) / max(1, len(errs)), 4)


def _track(world: World, st: ArmState, uid: int, w: int, decision, rows) -> dict:
    eng = st.engine
    s, t = world.students[uid], world.truths[uid]
    h = eng.habits.get(uid)
    beliefs = {}
    for win in WINDOWS:
        if h:
            b = h.belief("window", win)
            lo, hi = b.interval()
            beliefs[win] = {"p": round(b.mean, 3), "lo": round(lo, 3), "hi": round(hi, 3), "truth": t.avail_p.get(win)}
        else:
            beliefs[win] = {"p": None, "truth": t.avail_p.get(win)}
    acts = {a: {"p": round(h.p("activity", a), 3) if h else None, "truth": a in t.acts} for a in ACTIVITIES}
    budget = {k: round(v, 3) for k, v in h.cat("budget").probs().items()} if h else None
    mine = []
    for r in rows:
        if uid not in (r["a"], r["b"]):
            continue
        other = r["b"] if r["a"] == uid else r["a"]
        side = "a" if r["a"] == uid else "b"
        o = world.students[other]
        reasons = eng.novelty(uid, other, plan_from_key(r["plan"]) if r["plan"] else None)[1] if r["novel"] else []
        mine.append({"slot": r["slot"], "with": f"{o.name} ({o.institution.short}, {o.stage})", "plan": r["plan"] and plan_from_key(r["plan"]).describe(),
                     "p_mean": round(r["p_mean"], 3), "p_true": round(r["p_true"], 3), "novel": r["novel"],
                     "novelty_reasons": reasons, "you": r[f"response_{side}"],
                     "them": r["response_b" if side == "a" else "response_a"], "mutual": r["mutual"],
                     "plan_accepted": r["plan_accepted"], "replan": bool(r["replan"])})
    log = [e for e in (h.log if h else []) if e["at"].startswith(week_start(w).date().isoformat()) or
           e["at"] >= week_start(w).isoformat()]
    q = None
    if decision is not None:
        q = {"asked": decision.ask.text if decision.ask else None, "reason": decision.reason,
             "top": [{"q": v.text, "value": round(v.value, 3), "source": v.probability_source} for v in decision.breakdown[:3]]}
    return {"week": w, "checked_in": uid in eng.states, "confirmed": {k: v for k, v in eng.state(uid).confirmed().items()},
            "beliefs": {"windows": beliefs, "activities": acts, "budget": budget, "budget_truth": t.budget},
            "question": q, "introductions": mine, "log": log[-12:]}


def pick_tracked(world: World, n: int = 4) -> list[int]:
    """Students with very regular routines and frequent check-ins make the learning easy to see."""
    def regularity(uid):
        ps = world.truths[uid].avail_p.values()
        return sum(abs(p - 0.5) for p in ps) + 2 * world.truths[uid].checkin_rate
    ids = sorted(world.students, key=lambda u: -regularity(u))
    out, schools = [], set()
    for u in ids:
        if world.students[u].institution_id not in schools:
            out.append(u)
            schools.add(world.students[u].institution_id)
        if len(out) == n:
            break
    return out


ARMS = (
    LearningPolicy("static", learn=False),
    LearningPolicy("learning_nightly_taste", live_taste=False),
    LearningPolicy("learning"),
    LearningPolicy("learning_novel", second_slot="novel_mean"),
    LearningPolicy("learning_thompson", second_slot="novel_thompson"),
)


def learning_report(seed: int = 7, scale: float = 1.0, weeks: int = WEEKS) -> dict:
    t0 = time.time()
    world = World(seed, scale)
    tracked = pick_tracked(world)
    arms = {p.name: run_arm(world, p, weeks, tracked if p.name == "learning_thompson" else ()) for p in ARMS}

    def total(name, key):
        return sum(wk[key] for wk in arms[name].weeks)

    summary = {}
    for name, a in arms.items():
        ex = a.exposures
        n2 = [e for e in ex if e["slot"] == "second"]
        late = [wk for wk in a.weeks if wk["week"] > weeks // 2]
        summary[name] = {
            "introductions": len(ex),
            "mutual_per_100": per_100(sum(e["mutual"] for e in ex), len(ex)),
            "accepted_plans_per_100": per_100(sum(bool(e["plan_accepted"]) for e in ex), len(ex)),
            "met_per_100": per_100(sum(bool(e.get("met")) for e in ex), len(ex)),
            "met_would_again_per_100": per_100(sum(bool(e.get("met")) and "yes" in (e.get("again_a"), e.get("again_b")) and e.get("again_a") == e.get("again_b") for e in ex), len(ex)),
            "blocking_pairs_per_week": round(sum(wk["blocking_pairs"] for wk in a.weeks) / len(a.weeks), 1),
            "second_slot_mutual_per_100": per_100(sum(e["mutual"] for e in n2), len(n2)),
            "second_slot_novel_share": per_100(sum(e["novel"] for e in n2), len(n2)),
            "novel_mutual_matches": sum(e["mutual"] and e["novel"] for e in ex),
            "total_regret_best_slot": round(total(name, "regret_best_slot"), 2),
            "questions_per_checkin_first4": round(sum(wk["questions_per_checkin"] for wk in a.weeks[:4]) / 4, 3),
            "questions_per_checkin_last4": round(sum(wk["questions_per_checkin"] for wk in a.weeks[-4:]) / 4, 3),
            "auc_second_half": round(sum(wk.get("auc_model") or 0 for wk in late) / max(1, len(late)), 3),
            "auc_ceiling_second_half": round(sum(wk.get("auc_ceiling") or 0 for wk in late) / max(1, len(late)), 3),
            "habit_error_last_week": a.weeks[-1]["habit_error"],
        }
    # ablation on the learning arm's own data: what do the learned features add?
    rows = [e for e in arms["learning"].exposures if e["both_viewed"]]
    cut = weeks * 2 // 3
    tr, te = [e for e in rows if e["week"] <= cut], [e for e in rows if e["week"] > cut]
    yte = [int(e["mutual"]) for e in te]
    ablation = {"train_weeks": f"1-{cut}", "test_weeks": f"{cut + 1}-{weeks}", "train_n": len(tr), "test_n": len(te)}
    base = [f for f in INTEREST_FEATURES if f not in ("taste", "taste_known", "act_affinity", "values_fit",
                                                      "values_known", "topic_affinity", "topic_known")]
    for label, feats in (("profile + check-in only", base),
                         ("+ habit activity affinity", base + ["act_affinity"]),
                         ("+ stated values", base + ["act_affinity", "values_fit", "values_known"]),
                         ("+ prompt-topic likes", base + ["act_affinity", "values_fit", "values_known", "topic_affinity", "topic_known"]),
                         ("+ taste vectors (all)", INTEREST_FEATURES)):
        m = LogisticModel.fit(label, feats, [e["x_interest"] for e in tr], [int(e["mutual"]) for e in tr])
        ablation[label] = classification_metrics([m.predict(e["x_interest"]) for e in te], yte)
    ablation["ceiling (true probabilities)"] = classification_metrics([e["p_true"] for e in te], yte)
    tracked_out = {}
    th = arms["learning_thompson"]
    for uid in tracked:
        s = world.students[uid]
        tracked_out[str(uid)] = {"name": s.name, "school": s.institution.short, "stage": s.stage, "age": s.age,
                                 "interests": sorted(s.interests), "weeks": th.tracked[uid]}
    return {
        "label": "SIMULATED: fictional students with hidden 'true' preferences known only to the simulator. "
                 "Shows the learning machinery works as designed; a real pilot is needed to measure real effects.",
        "seed": seed, "students": len(world.students), "weeks": weeks,
        "design": {
            "start": "cold start: every arm begins week 1 with rules models and no history",
            "slots": "2 introductions per student per week: best match + second slot",
            "browse": f"{BROWSE_CARDS} quick like/skip cards per student per week (teach taste vectors)",
            "refits": "taste vectors weekly; logistic models every 4 weeks on the arm's own data",
            "floor": f"'Something different' needs predicted interest >= {FLOOR} and novelty for both people",
            "oracle": "regret = best possible matching under the true preferences minus the chosen matching (slot 1)",
        },
        "arms": summary,
        "ablation": ablation,
        "weekly": {name: a.weeks for name, a in arms.items()},
        "tracked": tracked_out,
        "runtime_seconds": round(time.time() - t0, 1),
    }
