"""A per-student weekly Markov decision process. ALL RESULTS ARE SIMULATED.

Decision (once a week, for each student who checked in):
    ask   a follow-up question or not (when asking, it asks the question with
          the highest expected value of information)
    slot  the second introduction: none, the next-best match, or
          "Something different"
The best-match introduction is always made by global matching; the policy only
decides the TYPE of extra help each student gets, so every hard filter and the
exact optimizer stay in charge of WHO meets whom.

State (what the engine knows about the student, nothing hidden):
    habit_evidence    how much the engine knows about their schedule
    taste_signals     how many likes/skips/yes/pass it has seen from them
    weeks_since_mutual
    pass_streak       consecutive weeks with introductions but no mutual yes
    fatigue           follow-up questions asked in the last 3 weeks

Reward per student-week:
    +1.0 per date that happened ("We met"), +0.3 per mutual yes, -0.05 per question
Time in the app is deliberately NOT rewarded.

Dynamics that make the decision sequential (simulator assumptions, labelled):
    * questions cause fatigue: each recent question lowers next week's check-in
      chance by 15 percentage points
    * students can give up: weekly churn = 1% + 5% per pass-streak week (cap 3)
      + 4% per recent question beyond the first
    * learning carries over: answers and likes improve later weeks' matches

Pipeline: (1) log transitions under a uniformly random policy with known
propensities, the way a pilot would; (2) learn tabular Q and neural fitted Q
offline from that log; (3) estimate their value off-policy (weighted
importance sampling) BEFORE trying them; (4) run every policy on fresh
simulated students and compare.
"""
from __future__ import annotations

import random
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Callable

from ..config import settings
from ..core.events import per_100
from ..core.matching import allocate
from ..core.rl import AdvantageWeightedActorCritic, FittedQ, OffPolicyReinforce, PessimisticModelBased, TabularQ, wis_value
from .domain import WINDOWS
from .learning import new_habits, observe_fields, observe_prompt_like
from .learning_sim import BROWSE_CARDS, FLOOR, ArmState, LearningPolicy, _learn_from_outcome, _refit
from .profile import prompt_topics
from .questions import ALL_QUESTIONS, is_known
from .scoring import Scorer
from .simulate import Policy, World, WeekResult, make_engine, week_start

ACTIONS = [(ask, slot) for ask in (False, True) for slot in ("none", "best", "different")]
LABELS = [("ask + " if a else "") + {"none": "no 2nd intro", "best": "next-best 2nd intro",
                                    "different": "something different"}[s] for a, s in ACTIONS]
GAMMA = 0.9
WEEKS = 12
SCALE = 0.6
Q_COST = 0.05


def _bucket(v, cuts):
    return sum(v >= c for c in cuts)


@dataclass
class StudentDyn:
    recent_q: deque = field(default_factory=lambda: deque([0, 0, 0], maxlen=3))
    pass_streak: int = 0
    weeks_since_mutual: int = 6
    active: bool = True


def features_for(eng, dyn: StudentDyn, uid: int) -> tuple[tuple, list]:
    h = eng.habits.get(uid)
    ev = sum(h.belief("window", w).n for w in WINDOWS) / len(WINDOWS) if h else 0.0
    taste = eng.scorer.taste.counts.get(uid, 0) if eng.scorer.taste is not None else 0
    fat = sum(dyn.recent_q)
    x = [min(ev, 4) / 4, min(taste, 40) / 40, min(dyn.weeks_since_mutual, 6) / 6, min(dyn.pass_streak, 3) / 3, fat / 3]
    s = (_bucket(ev, (0.5, 1.5)), _bucket(taste, (6, 20)), _bucket(dyn.weeks_since_mutual, (1, 3)),
         min(dyn.pass_streak, 2), min(fat, 2))
    return s, x


class Episode:
    def __init__(self, world: World, tag: str):
        self.world, self.tag = world, tag
        self.st = ArmState(LearningPolicy("mdp_" + tag), make_engine(world, Scorer()))
        self.st.engine.use_personal_probs = True
        self.dyn = {u: StudentDyn() for u in world.students}

    def features(self, uid: int):
        return features_for(self.st.engine, self.dyn[uid], uid)


def state_name(s) -> str:
    return " · ".join([
        ["schedule unknown", "schedule partly known", "schedule known"][s[0]],
        ["little taste data", "some taste data", "lots of taste data"][s[1]],
        ["mutual last week", "mutual 1–2 weeks ago", "no mutual for 3+ weeks"][s[2]],
        ["no pass streak", "1 week of passes", "2+ weeks of passes"][s[3]],
        ["no recent questions", "1 recent question", "2+ recent questions"][s[4]],
    ])


def run_episode(world: World, tag: str, decide: Callable, weeks: int = WEEKS) -> dict:
    """decide(ep, uid, s, x, w) -> (action index, probability the policy took it)."""
    ep = Episode(world, tag)
    st, eng, crn = ep.st, ep.st.engine, world.crn
    transitions, weekly = [], []
    actions_count = defaultdict(int)
    for w in range(1, weeks + 1):
        now = week_start(w)
        eng.now, eng.past_pairs, eng.states = now, st.past, {}
        res = WeekResult()
        for uid in sorted(world.students):
            d = ep.dyn[uid]
            if not d.active or crn.u("fatigue_skip", uid, w) < 0.15 * sum(d.recent_q):
                continue  # gave up, or too many questions lately to bother checking in
            s_ = world.checkin(uid, w, now, res)
            if s_ is not None:
                eng.states[uid] = s_
                observe_fields(eng.habits.setdefault(uid, new_habits()), s_.confirmed(), now, "tap")
        parts = sorted(eng.states)

        dec = {}
        for uid in parts:  # decide from the state BEFORE this week's actions
            s, x = ep.features(uid)
            a, p = decide(ep, uid, s, x, w)
            dec[uid] = (s, x, a, p)
            actions_count[a] += 1

        asked = defaultdict(int)
        for uid in parts:
            if not ACTIONS[dec[uid][2]][0]:
                continue
            dq = eng.next_question(uid, pool=parts)
            q = dq.ask or (dq.breakdown[0] if dq.breakdown else None)
            if q is None:
                continue
            qq = ALL_QUESTIONS[q.question_id]
            if is_known(qq, eng.confirmed(uid)):
                continue
            ans = world.followup_answer(uid, qq.id, w)
            asked[uid] += 1
            upd = qq.answer(ans).updates
            if upd:
                eng.states[uid] = eng.apply(eng.states[uid], upd)
                observe_fields(eng.habits[uid], upd, now, "followup")

        rngb = crn.rng("browse", w)
        for uid in parts:
            cands = eng.eligible_ids(uid, parts)
            for v in (rngb.sample(cands, min(BROWSE_CARDS, len(cands))) if cands else []):
                liked = crn.u("browse_like", w, uid, v) < world.true_interest(uid, v, w, None, False)
                st.signals.append((uid, v, int(liked)))
                vp = world.students[v].prompts
                pick = max(vp, key=lambda p: len(set(p["topics"]) & set(world.truths[uid].topics))) if vp else None
                observe_prompt_like(eng.habits.setdefault(uid, new_habits()), pick["topics"] if pick else [],
                                    prompt_topics(vp), now, bool(liked))
                if eng.scorer.taste is not None:
                    eng.scorer.taste.online_update(uid, v, int(liked))

        edges = eng.edges(parts)
        alloc1 = allocate("global", edges, 1, settings.min_edge_score)
        taken = {frozenset((a, b)) for a, b, _ in alloc1.pairs}
        want = {u: ACTIONS[dec[u][2]][1] for u in parts}
        trng = crn.rng("thompson", tag, w)
        cand2 = []
        for a, b, mean in edges:
            if frozenset((a, b)) in taken or want.get(a) == "none" or want.get(b) == "none":
                continue
            diff = [u for u in (a, b) if want[u] == "different"]
            if diff:
                if mean < FLOOR or any(eng.novelty(u, b if u == a else a, None)[0] < 0.5 for u in diff):
                    continue
                mean = eng.scorer.interest_draw(world.students[a], world.students[b], eng.confirmed(a),
                                                eng.confirmed(b), trng)
            cand2.append((a, b, mean))
        alloc2 = allocate("global", cand2, 1, settings.min_edge_score)

        mean_of = {frozenset((a, b)): s for a, b, s in edges}
        rew, got, mutual_u = defaultdict(float), defaultdict(int), defaultdict(int)
        met_n = mutual_n = intro_n = 0
        for slot, alloc in (("best", alloc1), ("second", alloc2)):
            for a, b, _ in alloc.pairs:
                a, b = min(a, b), max(a, b)
                k = frozenset((a, b))
                st.past.add(k)
                row = world.outcome(w, now, eng, a, b, mean_of[k], Policy(tag))
                row.update({"slot": slot, "p_mean": mean_of[k], "p_true": 0.0, "novel": False})
                eng.history.setdefault(a, []).append(b)
                eng.history.setdefault(b, []).append(a)
                _learn_from_outcome(st, row, now)
                intro_n += 1
                for u in (a, b):
                    got[u] += 1
                    if row["mutual"]:
                        rew[u] += 0.3
                        mutual_u[u] += 1
                    if row.get("met"):
                        rew[u] += 1.0
                mutual_n += row["mutual"]
                met_n += bool(row.get("met"))

        churned = 0
        for uid in parts:
            d = ep.dyn[uid]
            d.recent_q.append(asked[uid])
            if mutual_u[uid]:
                d.pass_streak, d.weeks_since_mutual = 0, 0
            else:
                d.weeks_since_mutual += 1
                if got[uid]:
                    d.pass_streak += 1
            if crn.u("churn", uid, w) < 0.01 + 0.05 * min(d.pass_streak, 3) + 0.04 * max(0, sum(d.recent_q) - 1):
                d.active = False
                churned += 1
            s, x, a, p = dec[uid]
            s2, x2 = ep.features(uid)
            transitions.append({"s": s, "x": x, "a": a, "r": rew[uid] - Q_COST * asked[uid], "s2": s2, "x2": x2,
                                "done": not d.active, "p": p, "ep": f"{tag}:{uid}", "week": w})
        _refit(st, w)
        weekly.append({"week": w, "participants": len(parts), "intros": intro_n, "mutual": mutual_n, "met": met_n,
                       "questions": sum(asked.values()), "churned": churned,
                       "active": sum(d.active for d in ep.dyn.values())})
    n = len(world.students)
    sw = sum(wk["participants"] for wk in weekly)
    return {
        "tag": tag, "transitions": transitions, "weekly": weekly, "student_weeks": sw, "students": n,
        "met": sum(wk["met"] for wk in weekly), "mutual_sides": 2 * sum(wk["mutual"] for wk in weekly),
        "questions": sum(wk["questions"] for wk in weekly), "active_end": weekly[-1]["active"],
        "return_per_student": round(sum(t["r"] for t in transitions) / n, 3),
        "actions": dict(actions_count),
    }


# ---------------------------------------------------------------- policies
def random_policy(seed: str):
    def decide(ep, uid, s, x, w):
        return random.Random(f"{seed}:{uid}:{w}").randrange(len(ACTIONS)), 1 / len(ACTIONS)
    return decide


def current_rules(slot: str = "best"):
    """Today's engine: ask only when one-step EVOI clears its threshold; fixed second-slot type."""
    def decide(ep, uid, s, x, w):
        eng = ep.st.engine
        ask = eng.next_question(uid, pool=sorted(eng.states)).ask is not None
        return ACTIONS.index((ask, slot)), 1.0
    return decide


def tabular_policy(model: TabularQ):
    return lambda ep, uid, s, x, w: (model.act(s), 1.0)


def fitted_policy(model):
    return lambda ep, uid, s, x, w: (model.act(x), 1.0)


def state_policy(model):
    return lambda ep, uid, s, x, w: (model.act(s), 1.0)


FAMILIES = {
    # name: (family, trainer(logs) -> model, policy builder, uses discrete state?)
    "tabular Q-learning": ("value-based", lambda L, d: TabularQ(len(ACTIONS), GAMMA, default_action=d).fit_batch(L), state_policy),
    "neural fitted Q (DQN-style)": ("value-based (deep)", lambda L, d: FittedQ(len(ACTIONS), GAMMA).fit(L), fitted_policy),
    "off-policy REINFORCE": ("policy-based", lambda L, d: OffPolicyReinforce(len(ACTIONS), GAMMA).fit(L), fitted_policy),
    "advantage-weighted actor-critic": ("actor-critic", lambda L, d: AdvantageWeightedActorCritic(len(ACTIONS), GAMMA).fit(L), fitted_policy),
    "pessimistic model-based planning": ("model-based", lambda L, d: PessimisticModelBased(len(ACTIONS), GAMMA, default_action=d).fit(L), state_policy),
}


# ---------------------------------------------------------------- the experiment
def _summarize(runs: list[dict]) -> dict:
    sw = sum(r["student_weeks"] for r in runs)
    n = sum(r["students"] for r in runs)
    total_actions = defaultdict(int)
    for r in runs:
        for a, c in r["actions"].items():
            total_actions[a] += c
    tot = max(1, sum(total_actions.values()))
    weeks = len(runs[0]["weekly"])
    return {
        "student_weeks": sw,
        "dates_per_100_student_weeks": per_100(sum(r["met"] for r in runs), sw),
        "mutual_yes_per_100_student_weeks": per_100(sum(r["mutual_sides"] for r in runs), sw),
        "questions_per_checkin": round(sum(r["questions"] for r in runs) / max(1, sw), 3),
        "still_active_at_end": per_100(sum(r["active_end"] for r in runs), n),
        "return_per_student": round(sum(r["return_per_student"] * r["students"] for r in runs) / n, 3),
        "per_population_return": [r["return_per_student"] for r in runs],
        "action_mix": {LABELS[a]: round(c / tot, 3) for a, c in sorted(total_actions.items(), key=lambda kv: -kv[1])},
        "weekly_active_pct": [round(100 * sum(r["weekly"][i]["active"] for r in runs) / n, 1) for i in range(weeks)],
    }


def policy_report(seed: int = 7, train_episodes: int = 6, eval_seeds=(101, 102, 103), weeks: int = WEEKS) -> dict:
    t0 = time.time()
    # 1. log under a uniformly random policy (known propensities) across several simulated populations
    logs = []
    for k in range(train_episodes):
        logs.extend(run_episode(World(seed + k, SCALE), f"log{k}", random_policy(f"log{k}"), weeks)["transitions"])
    # 2. learn offline from the log, every family on the same data
    default = ACTIONS.index((False, "best"))
    models, train_s = {}, {}
    for name, (fam, train, _b) in FAMILIES.items():
        t1 = time.perf_counter()
        models[name] = train(logs, default)
        train_s[name] = round(time.perf_counter() - t1, 2)
    tab = models["tabular Q-learning"]

    # 3. off-policy estimates, from the log alone, before running the new policies
    def det(policy_fn):
        return lambda t: 1.0 if policy_fn(None, None, t["s"], t["x"], None)[0] == t["a"] else 0.0

    ope = {"random (the logging policy)": wis_value(logs, lambda t: 1 / len(ACTIONS), GAMMA),
           "fixed: never ask, next-best 2nd": wis_value(logs, lambda t: 1.0 if t["a"] == default else 0.0, GAMMA)}
    for name, (fam, _t, build) in FAMILIES.items():
        ope[name] = wis_value(logs, det(build(models[name])), GAMMA)

    # 4. run each policy on unseen simulated populations (the same ones for every policy)
    policies = {
        "random": lambda tag: random_policy(tag),
        "current rules": lambda tag: current_rules("best"),
        "current rules + something different": lambda tag: current_rules("different"),
        "fixed: never ask, next-best 2nd": lambda tag: (lambda ep, uid, s, x, w: (default, 1.0)),
    }
    for name, (fam, _t, build) in FAMILIES.items():
        policies[name] = (lambda b, m: (lambda tag: b(m)))(build, models[name])
    evals = {name: _summarize([run_episode(World(es, SCALE), f"eval{es}", mk(f"eval{es}"), weeks) for es in eval_seeds])
             for name, mk in policies.items()}
    for name, (fam, _t, _b) in FAMILIES.items():
        evals[name]["family"] = fam
        evals[name]["train_seconds"] = train_s[name]

    # 5. data efficiency: retrain on a quarter and half of the logged students, test on one unseen population
    by_ep = {}
    for t in logs:
        by_ep.setdefault(t["ep"], []).append(t)
    eps = sorted(by_ep)
    random.Random(seed).shuffle(eps)
    efficiency = {}
    for name, (fam, train, build) in FAMILIES.items():
        curve = {}
        for frac in (0.25, 0.5):
            sub = [t for e in eps[: int(len(eps) * frac)] for t in by_ep[e]]
            m = train(sub, default)
            r = run_episode(World(eval_seeds[0], SCALE), f"eval{eval_seeds[0]}", build(m), weeks)
            curve[f"{int(frac * 100)}%"] = r["return_per_student"]
        curve["100%"] = evals[name]["per_population_return"][0]
        efficiency[name] = curve
    return {
        "label": "SIMULATED: a per-student weekly MDP on fictional students. Fatigue and churn are simulator "
                 "assumptions. Shows the method works as designed, not that it helps real students.",
        "design": {
            "actions": LABELS,
            "state": ["schedule evidence", "taste signals", "weeks since a mutual yes", "pass streak",
                      "questions in the last 3 weeks"],
            "reward": "+1 per date that happened, +0.3 per mutual yes, -0.05 per question; time in the app is not rewarded",
            "dynamics": "questions lower next week's check-in chance; churn grows with pass streaks and extra questions",
            "gamma": GAMMA, "weeks": weeks, "students_per_population": len(World(seed, SCALE).students),
            "logging": f"uniformly random actions over {train_episodes} simulated populations ({len(logs)} transitions)",
            "evaluation": f"{len(eval_seeds)} unseen simulated populations x {weeks} weeks, the same ones for every policy",
            "current_rules": "ask only when one-step expected value of information clears its threshold",
        },
        "tabular": {"states_visited": len(tab.Q), "table": tab.table(LABELS, state_name, top=14)},
        "families": {name: fam for name, (fam, _t, _b) in FAMILIES.items()},
        "data_efficiency": {"population": eval_seeds[0], "returns": efficiency,
                            "baseline_current_rules": evals["current rules"]["per_population_return"][0]},
        "fitted_q": {"iterations": models["neural fitted Q (DQN-style)"].history, "hidden_layers": [32, 32]},
        "off_policy_estimates": ope,
        "evaluation": evals,
        "runtime_seconds": round(time.time() - t0, 1),
        "_tabular": tab,
        "_models": models,
    }
