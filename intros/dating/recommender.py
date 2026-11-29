"""The dating recommender: eligibility -> scores -> question choice -> introductions.

Works on in-memory domain objects so the API, the simulator and the tests all
run exactly the same code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Iterable, Mapping

from ..config import settings
from ..core import evoi, matching
from ..core.preferences import PreferenceState
from .domain import ACTIVITIES, BUDGETS, STAGES, WINDOWS, Blocks, Plan, Student, plan_from_key
from .eligibility import check_pair
from .questions import FOLLOWUPS, is_known
from .scoring import Scorer, act_prob, feasible, show_plan


@dataclass
class Engine:
    students: dict[int, Student]
    states: dict[int, PreferenceState]
    blocks: Blocks = field(default_factory=Blocks)
    scorer: Scorer = field(default_factory=Scorer)
    past_pairs: set[frozenset[int]] = field(default_factory=set)
    answer_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    now: datetime = field(default_factory=datetime.now)
    question_cost: float = settings.question_cost
    min_gain: float = settings.min_gain
    top_k: int = 15
    questions: tuple = FOLLOWUPS
    habits: dict = field(default_factory=dict)  # uid -> core.habits.HabitModel (learned, editable)
    history: dict = field(default_factory=dict)  # uid -> list of past partner ids (for novelty)
    use_personal_probs: bool = True

    # ---- state ------------------------------------------------------------
    def state(self, uid: int) -> PreferenceState:
        return self.states.get(uid) or PreferenceState(self.now)

    def confirmed(self, uid: int) -> dict:
        return self._with_habits(uid, self.state(uid).confirmed())

    def _with_habits(self, uid: int, conf: dict) -> dict:
        h = self.habits.get(uid)
        return {**conf, "_habits": h} if h is not None else conf

    def answer_probabilities(self, uid: int, q) -> tuple[dict, str]:
        """Population priors / logged rates, personalised by this person's habits
        when we have any. A confident habit makes its question nearly worthless."""
        probs, source = evoi.answer_probabilities(q, self.answer_counts.get(q.id), settings.min_logged_answers)
        h = self.habits.get(uid)
        if h is None or not self.use_personal_probs:
            return probs, source
        skip = probs.get("skip", 0.0)
        if q.field.startswith("availability."):
            b = h.belief("window", q.field.split(".", 1)[1])
            if b.n < 0.5:
                return probs, source
            return {"yes": (1 - skip) * b.mean, "no": (1 - skip) * (1 - b.mean), "skip": skip}, \
                f"your habits ({b.n:.1f} signals)"
        if q.field == "budget":
            d = h.cat("budget")
            if d.n < 0.5:
                return probs, source
            return {**{k: (1 - skip) * v for k, v in d.probs().items()}, "skip": skip}, f"your habits ({d.n:.1f} signals)"
        if q.id == "q_vibe":
            pc = h.p("activity", "coffee")
            pa = max(h.p("activity", "outdoors"), h.p("activity", "workout"))
            if h.belief("activity", "coffee").n < 0.5:
                return probs, source
            return {"coffee": (1 - skip) * pc / (pc + pa), "active": (1 - skip) * pa / (pc + pa), "skip": skip}, "your habits"
        return probs, source

    def apply(self, st: PreferenceState, updates: Mapping[str, Any], source: str = "followup") -> PreferenceState:
        return st.with_updates(updates, source, self.now + timedelta(days=settings.checkin_ttl_days))

    # ---- eligibility and scores ---------------------------------------------
    def eligible_ids(self, uid: int, pool: Iterable[int] | None = None) -> list[int]:
        a = self.students[uid]
        ids = pool if pool is not None else self.students.keys()
        return [
            j for j in ids
            if j != uid and frozenset((uid, j)) not in self.past_pairs
            and check_pair(a, self.students[j], self.blocks)[0]
        ]

    def edge_score(self, a: int, b: int, ca: Mapping | None = None, profile_only: bool = False) -> float:
        ca = self.confirmed(a) if ca is None else ca
        return self.scorer.interest(self.students[a], self.students[b], ca, self.confirmed(b), profile_only)

    def rank(self, uid: int, ca: Mapping | None = None, profile_only: bool = False, pool=None) -> list[tuple[int, float]]:
        out = [(j, self.edge_score(uid, j, ca, profile_only)) for j in self.eligible_ids(uid, pool)]
        return sorted(out, key=lambda t: (-t[1], t[0]))

    # ---- question selection -------------------------------------------------
    def next_question(self, uid: int, pool=None, exclude: Iterable[str] = ()) -> evoi.Decision:
        st = self.state(uid)
        conf = self.confirmed(uid)
        ranked = self.rank(uid, conf, pool=pool)[: self.top_k]
        if not ranked:
            return evoi.Decision(None, [], self.min_gain, "no eligible candidates, nothing to learn")
        cand_ids = [j for j, _ in ranked]
        top = cand_ids[0]
        a, b = self.students[uid], self.students[top]
        cb = self.confirmed(top)
        plan_items = {p.key: p for p in self._plan_space(a, b, conf, cb)}

        def person_score(j, s: PreferenceState):
            return self.scorer.interest(a, self.students[j], self._with_habits(uid, s.confirmed()), self.confirmed(j))

        def plan_score(key, s: PreferenceState):
            p = plan_items[key]
            c = self._with_habits(uid, s.confirmed())
            return self.scorer.plan_accept(a, b, c, cb, p) if feasible(a, b, c, cb, p) else 0.0

        values = []
        for q in self.questions:
            if q.id in exclude or is_known(q, conf):
                continue
            probs, source = self.answer_probabilities(uid, q)
            cost = q.cost if q.cost is not None else self.question_cost
            if q.target == "person":
                v = evoi.question_value(q, st, cand_ids, person_score, self.apply, probs, cost, source)
            else:
                if not plan_items:
                    continue
                v = evoi.question_value(q, st, list(plan_items), plan_score, self.apply, probs, cost, source)
            values.append(v)
        return evoi.select_question(values, self.min_gain)

    def _plan_space(self, a, b, ca, cb) -> list[Plan]:
        # plans feasible before the answer; answers can only remove options
        from .scoring import candidate_plans
        return candidate_plans(a, b, ca, cb)

    # ---- introductions ------------------------------------------------------
    def explanation(self, a: Student, b: Student, plan: Plan | None) -> list[str]:
        """Only uses fields BOTH people chose to share, plus public profile facts."""
        ca, cb = self.confirmed(a.id), self.confirmed(b.id)
        shared = a.share_fields & b.share_fields
        lines = []
        common = sorted(a.interests & b.interests)
        if common:
            lines.append("You both list " + " and ".join(common[:2]) + " on your profiles.")
        if "activity" in shared:
            both = sorted(set(ca.get("activity") or []) & set(cb.get("activity") or []))
            if both:
                lines.append(f"You both said {ACTIVITIES[both[0]]['label'].lower()} sounds fun this week.")
        if plan and "availability" in shared:
            if (ca.get("availability") or {}).get(plan.window) and (cb.get("availability") or {}).get(plan.window):
                lines.append(f"You're both free {WINDOWS[plan.window]}.")
        if a.institution_id != b.institution_id:
            lines.append(f"Cross-campus: {a.institution.short} and {b.institution.short}. Both of you opened discovery beyond your own campus.")
        if not lines:
            lines.append("Suggested from your profiles; add a check-in for a more specific reason.")
        return lines

    def introduction(self, a_id: int, b_id: int, exclude_plans: set[str] | None = None) -> dict:
        a, b = self.students[a_id], self.students[b_id]
        ca, cb = self.confirmed(a_id), self.confirmed(b_id)
        interest = self.scorer.interest(a, b, ca, cb)
        plan = None
        if a.plans_opt_in and b.plans_opt_in:
            best = self.scorer.best_plan(a, b, ca, cb, exclude_plans)
            if best:
                plan = {**best[0].as_dict(), "p_accept": round(best[1], 4)}
                if a.about.get("group_ok") and b.about.get("group_ok"):
                    plan["group"] = True  # both opted in: offered as a low-pressure group hangout
                    plan["text"] += " · as a group hangout, bring a friend each"
        return {
            "user_id": a_id,
            "candidate_id": b_id,
            "candidate": {"id": b.id, "name": b.name, "age": b.age, "school": b.institution.short,
                          "stage": b.stage, "interests": sorted(b.interests)},
            "mode": "plan_first" if (plan and show_plan(a, b, ca, cb)) else "chat_first",
            "p_mutual": round(interest, 4),
            "plan": plan,
            "p_plan_and_mutual": round(interest * plan["p_accept"], 4) if plan else None,
            "explanation": self.explanation(a, b, plan_from_key(plan["key"]) if plan else None),
        }

    def recommend(self, uid: int, pool=None) -> dict | None:
        ranked = self.rank(uid, pool=pool)
        return self.introduction(uid, ranked[0][0]) if ranked else None

    # ---- "Something different": novel but still likely to interest you --------
    def usual(self, uid: int) -> dict:
        """What this person usually gets: top habit activities, past partners' schools and stages."""
        s = self.students[uid]
        c = self.confirmed(uid)
        top_acts = sorted(ACTIVITIES, key=lambda k: -act_prob(s, c, k))[:2]
        partners = [self.students[j] for j in self.history.get(uid, []) if j in self.students]
        return {"activities": top_acts,
                "schools": {s.institution_id} | {p.institution_id for p in partners},
                "stages": {p.stage for p in partners},
                "interests": set().union(*[p.interests for p in partners]) if partners else set()}

    def novelty(self, uid: int, other: int, plan: Plan | None) -> tuple[float, list[str]]:
        u = self.usual(uid)
        o = self.students[other]
        reasons = []
        if plan is not None and plan.activity not in u["activities"]:
            reasons.append(f"a {ACTIVITIES[plan.activity]['label'].lower()} plan instead of your usual "
                           f"{' or '.join(ACTIVITIES[a]['label'].lower() for a in u['activities'])}")
        if o.institution_id not in u["schools"]:
            reasons.append(f"someone from {o.institution.short}, a school you haven't been introduced to")
        if u["stages"] and o.stage not in u["stages"]:
            reasons.append(f"a {STAGES[o.stage].lower()} student, a stage you haven't met here yet")
        if u["interests"] and len(o.interests & u["interests"]) == 0:
            reasons.append("interests unlike your past introductions")
        return min(1.0, len(reasons) / 2), reasons

    def something_different(self, uid: int, exclude: set[int] = frozenset(), rng=None, floor: float = 0.25,
                            min_novelty: float = 0.5, pool=None) -> dict | None:
        """Thompson sampling over the novel candidates whose predicted interest
        clears a floor. Hard filters (blocks, dealbreakers, discovery) already
        applied by eligible_ids; exploration never bends them."""
        import random as _r
        rng = rng or _r.Random()
        a = self.students[uid]
        ca = self.confirmed(uid)
        best = None
        for j in self.eligible_ids(uid, pool):
            if j in exclude:
                continue
            b = self.students[j]
            cb = self.confirmed(j)
            x = self.scorer.features(a, b, ca, cb)
            mean = self.scorer.interest_model.predict(x)
            if mean < floor:
                continue
            bp = self.scorer.best_plan(a, b, ca, cb) if (a.plans_opt_in and b.plans_opt_in) else None
            nov, reasons = self.novelty(uid, j, bp[0] if bp else None)
            if nov < min_novelty:
                continue
            draw = self.scorer.interest_draw(a, b, ca, cb, rng)
            if best is None or draw > best[0]:
                best = (draw, j, mean, reasons)
        if best is None:
            return None
        intro = self.introduction(uid, best[1])
        intro.update({"slot": "something_different", "novelty_reasons": best[3], "p_sampled": round(best[0], 4),
                      "why_different": "Something different: " + "; ".join(best[3][:2]) +
                      f". We still think there's a fair chance you'll be interested ({best[2]:.0%}), and we're less sure, so your answer teaches us the most."})
        return intro

    def replan(self, a_id: int, b_id: int, rejected: list[str], avoid_window: str | None = None) -> dict | None:
        """'Interested, different plan': interest in the person is kept; only
        the plan changes. Rejected plans are excluded; a rejected time window
        is avoided entirely."""
        excl = set(rejected)
        a, b = self.students[a_id], self.students[b_id]
        ca, cb = self.confirmed(a_id), self.confirmed(b_id)
        windows_out = {avoid_window} if avoid_window else {plan_from_key(k).window for k in rejected}
        options = [(p, s) for p, s in self.scorer.ranked_plans(a, b, ca, cb, excl) if p.window not in windows_out]
        if not options:
            return None
        p, s = options[0]
        return {**p.as_dict(), "p_accept": round(s, 4)}

    # ---- batch allocation ---------------------------------------------------
    def edges(self, user_ids: Iterable[int], profile_only: bool = False) -> list[matching.Edge]:
        ids = sorted(set(user_ids))
        idset = set(ids)
        out = []
        for i, a in enumerate(ids):
            for b in self.eligible_ids(a, [j for j in ids[i + 1:] if j in idset]):
                out.append((a, b, self.edge_score(a, b, profile_only=profile_only)))
        return out

    def allocate(self, user_ids, method: str = "global", slots: int = 1, profile_only: bool = False):
        es = self.edges(user_ids, profile_only)
        return matching.allocate(method, es, slots, settings.min_edge_score), es


def _most_compatible_doc() -> str:
    return """Daily 'Most Compatible' pick: one global maximum-weight matching over the
    whole pool on predicted MUTUAL interest (both people's preferences), so each
    student's pick is someone who is also likely to pick them back."""


def most_compatible_picks(engine: "Engine", pool) -> dict[int, tuple[int, float]]:
    from ..core import matching as _m
    edges = engine.edges(pool)
    alloc = _m.max_weight_matching(edges, settings.min_edge_score)
    out = {}
    for a, b, w in alloc.pairs:
        out[a] = (b, w)
        out[b] = (a, w)
    return out
