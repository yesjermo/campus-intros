"""Features and outcome scores for introductions and plans.

Every feature is built from (a) permanent profile fields, (b) CONFIRMED,
unexpired check-in fields, and (c) learned beliefs: per-person habit
probabilities and taste vectors from past in-app behaviour. Confirmed fields
always override habits. Where neither exists, population base rates are used.
Habit beliefs travel in the confirmed-fields mapping under the private key
"_habits" (never shown as a confirmed answer).

Outcome definitions (the window is one batch, 72 hours):
  mutual interest  P(both say yes | both viewed the introduction)
  plan acceptance  P(both accept plan p | mutual interest, both saw plan p)
A planning introduction is scored with the product of the two conditionals.
Plan display is kept fixed by policy in the first experiment (shown when both
people opted in to plans), so the interest model conditions only on whether a
plan is shown, not on which one.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from ..config import settings
from ..core.models import RulesModel
from .domain import ACTIVITIES, AREAS, WINDOWS, Plan, Student, budget_rank, travel_minutes
from .eligibility import stage_fit

PROFILE_FEATURES = ["interest_jaccard", "stage_fit", "same_campus", "age_gap", "home_travel"]
CHECKIN_FEATURES = ["activity_match", "activity_mismatch", "pace_match", "avail_overlap", "plan_shown"]
LEARNED_FEATURES = ["act_affinity", "taste", "taste_known"]
PROFILE_PLUS_FEATURES = ["values_fit", "values_known", "topic_affinity", "topic_known"]
INTEREST_FEATURES = PROFILE_FEATURES + CHECKIN_FEATURES + LEARNED_FEATURES + PROFILE_PLUS_FEATURES

_PER_PERSON = ["avail_p", "avail_known", "act_p", "budget_p", "travel", "area_pref", "alcohol_fit"]
BUDGET_SHARE = {"free": 0.3, "low": 0.45, "medium": 0.25}

# P(free) for a window when the person has not said; derived from the follow-up
# answer priors (yes / (yes + no)) and replaceable with logged rates.
WINDOW_BASE_RATE = {"sun_aft": 0.56, "sat_aft": 0.52, "sat_eve": 0.50, "weekday_eve": 0.50,
                    "sun_eve": 0.45, "fri_eve": 0.44}
PLAN_FEATURES = [f"{n}_{agg}" for n in _PER_PERSON for agg in ("min", "max")]

INTEREST_RULES = RulesModel("interest_rules_v1", -1.7, {
    "interest_jaccard": 1.6, "stage_fit": 0.7, "same_campus": 0.15, "age_gap": -0.25, "home_travel": -0.3,
    "activity_match": 0.8, "activity_mismatch": -0.3, "pace_match": 0.3, "avail_overlap": 0.35,
    "plan_shown": 0.1, "act_affinity": 0.4, "taste": 0.8, "values_fit": 0.8, "topic_affinity": 1.2,
})
PROFILE_RULES = RulesModel("profile_rules_v1", -1.5, {
    "interest_jaccard": 1.6, "stage_fit": 0.7, "same_campus": 0.15, "age_gap": -0.25, "home_travel": -0.3,
})
PLAN_RULES = RulesModel("plan_rules_v1", -1.6, {
    "avail_p_min": 2.2, "avail_p_max": 0.6, "avail_known_min": 0.2, "act_p_min": 1.0,
    "act_p_max": 0.5, "budget_p_min": 0.6, "travel_max": -0.9, "area_pref_max": 0.3, "alcohol_fit_min": 1.2,
})


def _acts(c: Mapping[str, Any]) -> set[str]:
    return set(c.get("activity") or [])


def _avail(c: Mapping[str, Any]) -> dict[str, bool]:
    return dict(c.get("availability") or {})


def show_plan(a: Student, b: Student, ca: Mapping, cb: Mapping) -> bool:
    """Fixed display policy: a plan is shown up front when both opted in to plans
    and neither asked to chat first this week."""
    return a.plans_opt_in and b.plans_opt_in and "chat_first" not in (ca.get("pace"), cb.get("pace"))


def act_prob(s: Student, c: Mapping, act: str) -> float:
    """P(person enjoys this activity this week): confirmed > habit > profile interests."""
    acts = _acts(c)
    if acts:
        return 1.0 if act in acts else 0.05
    h = c.get("_habits")
    if h is not None:
        return h.p("activity", act)
    return 0.6 if act in _interest_acts(s) else 0.2


def avail_prob(c: Mapping, window: str) -> float:
    av = _avail(c)
    if window in av:
        return float(av[window])
    h = c.get("_habits")
    return h.p("window", window) if h is not None else WINDOW_BASE_RATE[window]


def budget_prob(c: Mapping, cost: str) -> float:
    """P(this price is within the person's budget)."""
    if c.get("budget") is not None:
        return float(budget_rank(cost) <= budget_rank(c["budget"]))
    h = c.get("_habits")
    shares = h.cat("budget").probs() if h is not None else BUDGET_SHARE
    return sum(p for k, p in shares.items() if budget_rank(k) >= budget_rank(cost))


def topic_prob(s: Student, c: Mapping, topic: str) -> float:
    """P(person enjoys this prompt topic): learned from prompt likes, seeded by their own prompts."""
    h = c.get("_habits")
    if h is not None and ("topic", topic) in h.beta:
        return h.p("topic", topic)
    from .profile import prompt_topics
    return 0.6 if topic in prompt_topics(s.prompts) else 0.3


def topic_affinity(a: Student, b: Student, ca: Mapping, cb: Mapping) -> tuple[float, float]:
    from .profile import prompt_topics
    vals = []
    for x, cx, y in ((a, ca, b), (b, cb, a)):
        ts = prompt_topics(y.prompts)
        if ts:
            vals.append(sum(topic_prob(x, cx, t) for t in ts) / len(ts))
    return (sum(vals) / len(vals), len(vals) / 2) if vals else (0.3, 0.0)


def interest_features(a: Student, b: Student, ca: Mapping, cb: Mapping, profile_only: bool = False,
                      taste=None) -> dict[str, float]:
    ia, ib = a.interests, b.interests
    x = {
        "interest_jaccard": len(ia & ib) / len(ia | ib) if (ia | ib) else 0.0,
        "stage_fit": (stage_fit(a, b) + stage_fit(b, a)) / 2,
        "same_campus": float(a.institution_id == b.institution_id),
        "age_gap": abs(a.age - b.age) / 5,
        "home_travel": min(travel_minutes(a.home_area, b.home_area), 90) / 30,
    }
    if profile_only:
        return x
    aa, ab = _acts(ca), _acts(cb)
    va, vb = _avail(ca), _avail(cb)
    x.update({
        "activity_match": float(bool(aa and ab and aa & ab)),
        "activity_mismatch": float(bool(aa and ab and not aa & ab)),
        "pace_match": float(ca.get("pace") is not None and ca.get("pace") == cb.get("pace")),
        "avail_overlap": float(any(va.get(w) and vb.get(w) for w in WINDOWS)),
        "plan_shown": float(show_plan(a, b, ca, cb)),
        "act_affinity": sum(act_prob(a, ca, k) * act_prob(b, cb, k) for k in ACTIVITIES),
        "taste": taste.affinity(a.id, b.id) if taste is not None else 0.0,
        "taste_known": float(taste is not None and taste.has(a.id) and taste.has(b.id)),
    })
    from .profile import values_fit
    vf, vk = values_fit(a, b)
    ta, tk = topic_affinity(a, b, ca, cb)
    x.update({"values_fit": vf, "values_known": vk, "topic_affinity": ta, "topic_known": tk})
    return x


def _area_pref(s: Student, c: Mapping, area: str) -> float:
    pref = c.get("area")
    if pref == "near_campus":
        return float(area == s.home_area)
    if pref and pref != "anywhere":
        return float(area == pref)
    return 0.0


def plan_features(a: Student, b: Student, ca: Mapping, cb: Mapping, plan: Plan) -> dict[str, float]:
    per = []
    for s, c in ((a, ca), (b, cb)):
        per.append({
            "avail_p": avail_prob(c, plan.window),
            "avail_known": float(plan.window in _avail(c)),
            "act_p": act_prob(s, c, plan.activity),
            "budget_p": budget_prob(c, plan.cost),
            "travel": travel_minutes(s.home_area, plan.area) / 30,
            "area_pref": _area_pref(s, c, plan.area),
            "alcohol_fit": alcohol_fit(s, plan),
        })
    x = {}
    for n in _PER_PERSON:
        x[f"{n}_min"] = min(per[0][n], per[1][n])
        x[f"{n}_max"] = max(per[0][n], per[1][n])
    return x


INTEREST_TO_ACT = {
    "climbing": "workout", "running": "workout", "hiking": "outdoors", "museums": "arts", "photography": "arts",
    "board games": "games", "indie music": "music", "jazz": "music", "cooking": "food", "baking": "coffee",
    "film": "arts", "poetry": "coffee", "thrifting": "outdoors", "anime": "games", "coding": "coffee",
    "basketball": "workout", "boba runs": "coffee", "badminton": "workout", "k-pop dance": "music",
    "night markets": "food", "hot pot": "food", "k-dramas": "arts", "volleyball": "workout", "karaoke": "music",
}


def _interest_acts(s: Student) -> set[str]:
    return {INTEREST_TO_ACT[i] for i in s.interests if i in INTEREST_TO_ACT}


def alcohol_fit(s: Student, plan: Plan) -> float:
    """Alcohol-free plans fit everyone. A bar fits people who said they drink,
    is uncertain when unstated, and is never offered to someone who said no."""
    if not plan.alcohol:
        return 1.0
    return {"no": 0.0, "sometimes": 0.8, "yes": 1.0}.get(s.about.get("drinking"), 0.4)


def feasible(a: Student, b: Student, ca: Mapping, cb: Mapping, plan: Plan, max_travel: float | None = None) -> bool:
    max_travel = max_travel or settings.max_travel_minutes
    if plan.alcohol and "no" in (a.about.get("drinking"), b.about.get("drinking")):
        return False  # someone said they don't drink: never suggest a bar
    for s, c in ((a, ca), (b, cb)):
        if _avail(c).get(plan.window) is False:
            return False  # someone said this time does not work
        if c.get("budget") is not None and budget_rank(plan.cost) > budget_rank(c["budget"]):
            return False
        if travel_minutes(s.home_area, plan.area) > max_travel:
            return False
    return True


def candidate_plans(a: Student, b: Student, ca: Mapping, cb: Mapping, max_areas: int = 2, max_acts: int = 3) -> list[Plan]:
    acts = sorted(_acts(ca) | _acts(cb))
    if not acts:
        # no confirmed activity: rank by joint learned preference (habits, then profile)
        acts = sorted(ACTIVITIES, key=lambda k: -act_prob(a, ca, k) * act_prob(b, cb, k))
    acts = set(acts[:max_acts]) | {"coffee"}  # always keep a simple default
    city_areas = [x.id for x in AREAS.values() if x.city == a.city]
    preferred = {c.get("area") for c in (ca, cb)} & set(city_areas)
    areas = sorted(city_areas, key=lambda ar: max(travel_minutes(a.home_area, ar), travel_minutes(b.home_area, ar)))
    areas = list(dict.fromkeys(list(preferred) + areas[:max_areas]))
    plans = [Plan(act, ar, w) for act in sorted(acts) for ar in areas for w in WINDOWS]
    return [p for p in plans if feasible(a, b, ca, cb, p)]


@dataclass
class Scorer:
    interest_model: Any = field(default_factory=lambda: INTEREST_RULES)
    plan_model: Any = field(default_factory=lambda: PLAN_RULES)
    profile_model: Any = field(default_factory=lambda: PROFILE_RULES)
    taste: Any = None  # core.embeddings.TasteModel, or None before any history

    def features(self, a: Student, b: Student, ca: Mapping, cb: Mapping) -> dict[str, float]:
        return interest_features(a, b, ca, cb, taste=self.taste)

    def interest_draw(self, a: Student, b: Student, ca: Mapping, cb: Mapping, rng) -> float:
        """Thompson draw: model-weight uncertainty plus taste uncertainty for
        people with little history (so newcomers get explored, not ignored)."""
        extra = 0.6 if self.taste is None else self.taste.uncertainty(a.id) + self.taste.uncertainty(b.id)
        return self.interest_model.predict_sample(self.features(a, b, ca, cb), rng, extra)

    def interest(self, a: Student, b: Student, ca: Mapping, cb: Mapping, profile_only: bool = False) -> float:
        if profile_only:
            return self.profile_model.predict(interest_features(a, b, ca, cb, profile_only=True))
        return self.interest_model.predict(self.features(a, b, ca, cb))

    def plan_accept(self, a: Student, b: Student, ca: Mapping, cb: Mapping, plan: Plan) -> float:
        return self.plan_model.predict(plan_features(a, b, ca, cb, plan))

    def ranked_plans(self, a, b, ca, cb, exclude: set[str] | None = None) -> list[tuple[Plan, float]]:
        exclude = exclude or set()
        scored = [(p, self.plan_accept(a, b, ca, cb, p)) for p in candidate_plans(a, b, ca, cb) if p.key not in exclude]
        return sorted(scored, key=lambda t: (-t[1], t[0].key))

    def best_plan(self, a, b, ca, cb, exclude: set[str] | None = None) -> tuple[Plan, float] | None:
        r = self.ranked_plans(a, b, ca, cb, exclude)
        return r[0] if r else None
