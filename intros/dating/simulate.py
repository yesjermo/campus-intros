"""A reproducible simulated world: fictional students, latent "true" preferences,
check-ins, batches and outcomes. ALL RESULTS FROM THIS MODULE ARE SIMULATED.

The engine never sees the latent truth. It only sees what simulated users
confirm in check-ins and follow-ups, exactly like the live API.

Common random numbers: every random draw is keyed by (seed, week, user/pair,
purpose), so two policy arms that make the same introduction see the same
user behaviour, and differences come from the policy rather than noise.
"""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable

from ..core.models import sigmoid
from ..core.preferences import PreferenceState
from .domain import (
    ACTIVITIES, AREAS, BUDGETS, INSTITUTIONS, INTERESTS, STAGES, WINDOWS, Blocks, Plan, Student,
    budget_rank, travel_minutes,
)
from .eligibility import stage_fit
from .extraction import extract
from .profile import FAMILY, POLITICS, PROMPTS, RELIGION, TOPICS, make_prompt, prompt_topics
from .questions import CHECKIN_FUN, FOLLOWUPS
from .recommender import Engine
from .scoring import INTEREST_TO_ACT, interest_features, plan_features, show_plan

BASE = datetime(2026, 9, 7, 9, 0)  # Monday of simulated week 1
RESPONSE_WINDOW_H = 72


def week_start(w: int) -> datetime:
    return BASE + timedelta(days=7 * (w - 1))


class CRN:
    def __init__(self, seed: int):
        self.seed = seed

    def rng(self, *keys) -> random.Random:
        h = hashlib.blake2b(repr((self.seed,) + keys).encode(), digest_size=8).digest()
        return random.Random(int.from_bytes(h, "big"))

    def u(self, *keys) -> float:
        return self.rng(*keys).random()


@dataclass
class Truth:
    acts: tuple[str, ...]
    budget: str
    pace: str
    area_pref: str  # near_campus | anywhere
    z: tuple[float, float, float]
    pickiness: float
    view_rate: float
    checkin_rate: float
    avail_p: dict = field(default_factory=dict)  # stable weekly routine: P(free) per window
    topics: tuple = ()  # prompt topics this person is drawn to
    sober: bool = False  # would rather not drink on a first date

    def week_acts(self, crn: CRN, uid: int, w: int) -> list[str]:
        r = crn.rng("acts", uid, w)
        k = 1 if r.random() < 0.6 else 2
        return sorted(r.sample(list(self.acts), k))

    def week_avail(self, crn: CRN, uid: int, w: int) -> set[str]:
        r = crn.rng("avail", uid, w)
        if self.avail_p:  # habits: each window is free with the person's own stable probability
            out = {win for win, p in self.avail_p.items() if r.random() < p}
            return out or {max(self.avail_p, key=self.avail_p.get)}
        k = r.choice([2, 2, 3])
        pool, out = dict(AVAIL_WEIGHT), set()
        while len(out) < k:  # weighted sample without replacement
            win = r.choices(list(pool), list(pool.values()))[0]
            out.add(win)
            pool.pop(win)
        return out


AVAIL_WEIGHT = {"sun_aft": 1.4, "sat_aft": 1.2, "sat_eve": 1.2, "weekday_eve": 1.0, "sun_eve": 0.8, "fri_eve": 0.9}

# Mostly Asian-American first names (about 3 in 4), as on many Bay Area and SoCal campuses.
ASIAN_FIRST = ("Kevin Jenny Ethan Michelle Brandon Vivian Justin Tiffany Ryan Jasmine Daniel Grace Andrew Angela "
               "Kenny Christine Minh Thao Bao Anh Ji-woo Seo-yeon Min-jun Haruto Yuki Kenji Mei Wei Lin Hao Priya "
               "Arjun Ananya Rohan Isha Kai Hana Joy Nathan Jason Mia Erica Derek Amy Tina").split()
OTHER_FIRST = "Marco Sofia Diego Maya Noah Zara Omar Lena Luis Camila Jayden Chloe Leilani Malia".split()
FIRST = ASIAN_FIRST + OTHER_FIRST
SURNAME_INITIALS = "NKCWPTLHSYDRMG"
AGES = {"undergrad_first_year": (18, 19), "undergrad": (19, 23), "associate": (18, 29), "masters": (22, 30),
        "doctoral": (24, 33), "professional": (23, 31)}
SIZE_N = {"large": 70, "medium": 40, "small": 25}


def _interested_in(r: random.Random, gender: str) -> frozenset[str]:
    x = r.random()
    if gender == "nonbinary":
        return frozenset({"woman", "man", "nonbinary"}) if x < 0.6 else frozenset({"woman", "nonbinary"})
    other = "man" if gender == "woman" else "woman"
    if x < 0.68:
        return frozenset({other})
    if x < 0.80:
        return frozenset({gender})
    return frozenset({"woman", "man", "nonbinary"})


TOPIC_NOUNS = {
    "outdoors": ("hiking up to the overlook", "a sunrise hike before class", "trail runs with no plan", "beach walks at golden hour"),
    "food": ("hot pot with the whole group chat", "the new boba place", "late-night tacos", "dim sum on Sunday", "trying every ramen spot nearby"),
    "music": ("karaoke until they close", "small shows at tiny venues", "making playlists for strangers", "vinyl digging"),
    "arts": ("film photography and sketching", "gallery nights", "thrifting for weird art", "pottery class"),
    "games": ("board games with friends", "arcade nights", "Mario Kart tournaments", "a long chess game"),
    "fitness": ("badminton at the rec gym", "bouldering after class", "pickup volleyball", "a long bike ride"),
    "study": ("the quiet library floor", "a café with good outlets", "late study sessions with snacks", "the reading room"),
    "travel": ("planning a cheap road trip", "weekend trips up the coast", "finding cheap flights", "train rides with no plan"),
    "pets": ("walking my dog", "volunteering at the shelter", "cat cafés", "petting every dog I meet"),
    "service": ("the community garden", "tutoring on weekends", "beach cleanups", "the food bank shift"),
}
PROMPT_TEMPLATES = {
    "p_sunday": "Sleeping in, then {x}", "p_spot": "Wherever I can find {x}",
    "p_learning": "Making more time for {x}", "p_debate": "Why {x} beats everything else",
    "p_green": "Someone who's into {x} too", "p_weekend": "A whole day of {x}",
}


def _sim_prompts(r: random.Random, liked: tuple) -> tuple:
    """Three prompts with three different topics, mostly ones this person is drawn to."""
    pool = list(liked) + [t for t in TOPICS if t not in liked]
    topics = []
    while len(topics) < 3:
        t = r.choice(liked) if r.random() < 0.75 else r.choice(pool)
        if t not in topics:
            topics.append(t)
    return tuple(make_prompt(pid, PROMPT_TEMPLATES[pid].format(x=r.choice(TOPIC_NOUNS[t])))
                 for pid, t in zip(r.sample(list(PROMPTS), 3), topics))


def _sim_values(r: random.Random) -> tuple[dict, dict]:
    about = {}
    if r.random() < 0.7:
        about["religion"] = r.choices(list(RELIGION), [18, 10, 6, 5, 6, 4, 2, 12, 16, 16, 5])[0]
    if r.random() < 0.6:
        about["politics"] = r.choices(list(POLITICS), [45, 25, 12, 15, 3])[0]
    if r.random() < 0.55:
        about["family"] = r.choices(list(FAMILY), [30, 35, 15, 20])[0]
    prefs = {}
    if about.get("religion") and r.random() < 0.3:
        prefs["religion"] = {"values": [about["religion"]], "dealbreaker": r.random() < 0.25}
    if about.get("politics") and r.random() < 0.35:
        near = {"liberal": ["liberal", "moderate"], "moderate": ["liberal", "moderate", "conservative"],
                "conservative": ["moderate", "conservative"]}.get(about["politics"], [about["politics"]])
        prefs["politics"] = {"values": near, "dealbreaker": r.random() < 0.2}
    if about.get("family") and r.random() < 0.3:
        ok = {"wants_kids": ["wants_kids", "open"], "doesnt_want": ["doesnt_want", "unsure"]}.get(
            about["family"], ["wants_kids", "open", "unsure"])
        prefs["family"] = {"values": ok, "dealbreaker": r.random() < 0.3}
    return about, prefs


def _routine(r: random.Random) -> dict[str, float]:
    """A stable weekly routine: some slots almost always free, some almost never."""
    p = {w: r.choices([0.88, 0.08, 0.45 * AVAIL_WEIGHT[w]], [0.3, 0.4, 0.3])[0] for w in WINDOWS}
    if max(p.values()) < 0.5:
        p[r.choice(sorted(WINDOWS))] = 0.88  # everyone has at least one reliably free slot
    return p


def make_population(seed: int = 7, scale: float = 1.0):
    crn = CRN(seed)
    students: dict[int, Student] = {}
    truths: dict[int, Truth] = {}
    uid = 1000
    for inst in INSTITUTIONS:
        for k in range(int(SIZE_N[inst.size] * scale)):
            uid += 1
            r = crn.rng("person", uid)
            stage = r.choice(inst.stages)
            lo, hi = AGES[stage]
            age = r.randint(lo, hi)
            g = r.choices(["woman", "man", "nonbinary"], [0.47, 0.45, 0.08])[0]
            acts = tuple(sorted(r.sample(list(ACTIVITIES), 3)))
            # interests correlate with true activities
            pool = [i for i, a in INTEREST_TO_ACT.items() if a in acts]
            interests = set(r.sample(pool, min(2, len(pool)))) | set(r.sample(INTERESTS, 2))
            liked_topics = tuple(sorted(r.sample(list(TOPICS), 3)))
            prompts = _sim_prompts(r, liked_topics)
            about, prefs = _sim_values(r)
            # Gen Z: most would rather meet without alcohol (Hinge 2025 Gen Z report: 67%)
            sober = r.random() < 0.67
            if r.random() < 0.6:
                about["drinking"] = "no" if (sober and r.random() < 0.7) else r.choice(["sometimes", "yes"]) if not sober else "sometimes"
            pref, deal = frozenset(), False
            if stage in ("masters", "doctoral", "professional") and r.random() < 0.45:
                pref = frozenset({"masters", "doctoral", "professional"})
                deal = r.random() < 0.3
            elif r.random() < 0.15:
                pref = frozenset({stage})
            students[uid] = Student(
                id=uid, name=f"{r.choice(ASIAN_FIRST if r.random() < 0.75 else OTHER_FIRST)} {r.choice(SURNAME_INITIALS)}.", age=age, institution_id=inst.id,
                stage=stage, gender=g, interested_in=_interested_in(r, g),
                age_min=max(18, age - r.randint(3, 6)), age_max=age + r.randint(3, 7),
                discovery_scope=r.choices(["own_campus", "nearby", "citywide"], [0.45, 0.35, 0.20])[0],
                preferred_stages=pref, stage_dealbreaker=deal, interests=frozenset(interests),
                plans_opt_in=r.random() < 0.8, prompts=prompts, about=about, prefs=prefs,
            )
            truths[uid] = Truth(
                acts=acts, budget=r.choices(BUDGETS, [0.3, 0.45, 0.25])[0],
                pace=r.choice(["chat_first", "plan_first"]),
                area_pref=r.choice(["near_campus", "near_campus", "anywhere"]),
                z=tuple(r.gauss(0, 0.75) for _ in range(3)), pickiness=r.gauss(0, 0.4),
                view_rate=r.uniform(0.55, 0.97), checkin_rate=r.uniform(0.7, 0.98),
                avail_p=_routine(r), topics=liked_topics, sober=sober,
            )
    blocks = Blocks()
    ids = sorted(students)
    rb = crn.rng("blocks")
    for _ in range(len(ids) // 20):
        blocks.add(*rb.sample(ids, 2))
    return students, truths, blocks


# ---- simulated text answers ---------------------------------------------

ACT_PHRASES = {
    "coffee": ["grab coffee", "a cafe hang", "a boba run"], "food": ["hot pot", "a night market", "dim sum", "tacos"],
    "outdoors": ["a walk in the park", "a short hike", "a beach walk"], "arts": ["a museum", "a gallery"],
    "games": ["board games", "the arcade", "trivia night"], "music": ["a concert", "live music", "karaoke"],
    "workout": ["bouldering", "a run", "climbing"],
    "drinks": ["drinks somewhere", "a cocktail bar", "happy hour"],
}
WIN_PHRASES = {"sun_aft": "sunday afternoon", "sat_eve": "saturday night", "fri_eve": "friday evening",
               "weekday_eve": "a weeknight", "sat_aft": "saturday afternoon", "sun_eve": "sunday evening"}
BUDGET_PHRASES = {"free": "nothing that costs money", "low": "something cheap", "medium": "happy to spend up to $40"}


def render_text(r: random.Random, acts: list[str], avail: set[str], budget: str) -> tuple[str, dict]:
    """Returns (text, labels). labels holds what the text actually conveys;
    `None` means the text was ambiguous and the field should stay unset."""
    labels: dict = {"activity": acts[:1]}
    parts = [r.choice(["", "idk maybe ", "honestly ", "", "ooh "]) + r.choice(ACT_PHRASES[acts[0]])]
    if r.random() < 0.12 and "coffee" not in acts:
        parts[0] = "not coffee, " + parts[0]
    x = r.random()
    if x < 0.45:
        w = r.choice(sorted(avail))
        parts.append(WIN_PHRASES[w])
        labels["availability"] = {w: True}
    elif x < 0.6:
        parts.append("sometime this weekend")
        labels["availability"] = None
    if r.random() < 0.35:
        parts.append(BUDGET_PHRASES[budget])
        labels["budget"] = budget
    return ", ".join(parts) + r.choice(["", " lol", "!"]), labels


def score_extraction(proposed: dict, labels: dict) -> dict[str, bool]:
    out = {}
    for f in ("activity", "availability", "budget"):
        want = labels.get(f, "__absent__")
        got = proposed.get(f)
        if want == "__absent__" or want is None:
            out[f] = got is None  # nothing (or nothing unambiguous) to extract
        elif f == "activity":
            out[f] = bool(got) and set(want) <= set(got) and len(got) <= 2
        else:
            out[f] = got == want
    return out


# ---- one simulated week ------------------------------------------------------

@dataclass
class Policy:
    name: str
    followup: str = "adaptive"  # adaptive | fixed | none | random
    fixed_qid: str = "q_sun_aft"
    profile_only: bool = False
    allocation: str = "global"
    explore: float = 0.0  # history only: random edge weights / plan choice


@dataclass
class WeekResult:
    exposures: list[dict] = field(default_factory=list)
    answers: list[dict] = field(default_factory=list)
    extraction: list[dict] = field(default_factory=list)
    participants: int = 0
    with_edge: int = 0
    followups_asked: int = 0
    followups_skipped_low_value: int = 0
    total_edge_score: float = 0.0


class World:
    def __init__(self, seed: int = 7, scale: float = 1.0):
        self.seed = seed
        self.crn = CRN(seed)
        self.students, self.truths, self.blocks = make_population(seed, scale)

    # simulated answer to a follow-up, from the latent truth
    def followup_answer(self, uid: int, qid: str, w: int) -> str:
        if self.crn.u("fu_skip", uid, w, qid) < 0.15:
            return "skip"
        t = self.truths[uid]
        if qid.startswith("q_") and qid[2:] in WINDOWS:
            return "yes" if qid[2:] in t.week_avail(self.crn, uid, w) else "no"
        if qid == "q_budget":
            return t.budget
        if qid == "q_area":
            return t.area_pref
        if qid == "q_vibe":
            wa = t.week_acts(self.crn, uid, w)
            return "active" if {"outdoors", "workout"} & set(wa) else "coffee"
        return "skip"

    def true_interest(self, u: int, v: int, w: int, plan: Plan | None, shown: bool) -> float:
        su, sv, tu, tv = self.students[u], self.students[v], self.truths[u], self.truths[v]
        chem = sum(a * b for a, b in zip(tu.z, tv.z))
        acts_overlap = bool(set(tu.week_acts(self.crn, u, w)) & set(tv.week_acts(self.crn, v, w)))
        jac = len(su.interests & sv.interests) / max(1, len(su.interests | sv.interests))
        both_free = bool(tu.week_avail(self.crn, u, w) & tv.week_avail(self.crn, v, w))
        z = (-1.0 + 0.9 * chem + 1.1 * acts_overlap + 1.2 * jac + 0.8 * stage_fit(su, sv)
             + 0.35 * (tu.pace == tv.pace) + 0.4 * both_free - 0.08 * abs(su.age - sv.age)
             - 0.012 * min(travel_minutes(su.home_area, sv.home_area), 90) - tu.pickiness
             + 0.9 * self.topic_match(u, v) + self.values_effect(su, sv))
        if shown and plan is not None:
            z += 0.8 * (self.true_plan_accept(u, plan, w) - 0.5)
        return sigmoid(z)

    def topic_match(self, u: int, v: int) -> float:
        ts = prompt_topics(self.students[v].prompts)
        return len(ts & set(self.truths[u].topics)) / len(ts) if ts else 0.0

    @staticmethod
    def values_effect(su: Student, sv: Student) -> float:
        z = 0.0
        for f, pref in su.prefs.items():
            val = sv.about.get(f)
            if val:
                z += 0.6 if val in pref["values"] else -0.8
        return z

    def true_plan_accept(self, u: int, plan: Plan, w: int) -> float:
        s, t = self.students[u], self.truths[u]
        free = plan.window in t.week_avail(self.crn, u, w)
        likes = plan.activity in t.acts
        ok_budget = budget_rank(plan.cost) <= budget_rank(t.budget)
        near = plan.area == s.home_area
        z = (-1.3 + 2.8 * free + 1.0 * likes + 0.7 * ok_budget - 1.4 * (not ok_budget)
             - (1.5 if (plan.alcohol and t.sober) else 0.0)
             - 0.03 * travel_minutes(s.home_area, plan.area) + (0.6 * near if t.area_pref == "near_campus" else 0.0))
        return sigmoid(z)

    # ---- check-ins ------------------------------------------------------
    def checkin(self, uid: int, w: int, now: datetime, res: WeekResult) -> PreferenceState | None:
        t, s = self.truths[uid], self.students[uid]
        if self.crn.u("checkin", uid, w) > t.checkin_rate:
            return None
        ttl = now + timedelta(days=7)
        st = PreferenceState(now)
        acts = t.week_acts(self.crn, uid, w)
        avail = t.week_avail(self.crn, uid, w)
        m = self.crn.u("q1mode", uid, w)
        if m < 0.12:
            res.answers.append({"question_id": "checkin_fun", "answer": "skip", "week": w, "user": uid})
        elif m < 0.6:
            upd = {"activity": acts[:1]}
            if self.crn.u("tapfree", uid, w) < 0.35:  # taps a "free" chip on the review card
                pick = self.crn.rng("tapfree_pick", uid, w).sample(sorted(avail), min(2, len(avail)))
                upd["availability"] = {x: True for x in pick}
            st = st.with_updates(upd, "tap", ttl)
            res.answers.append({"question_id": "checkin_fun", "answer": acts[0], "week": w, "user": uid})
        else:
            r = self.crn.rng("text", uid, w)
            text, labels = render_text(r, acts, avail, t.budget)
            ex = extract(text, s.city)
            correct = score_extraction(ex.fields, labels)
            res.extraction.append({"text": text, "labels": labels, "proposed": ex.fields, "correct": correct,
                                   "mode": "voice" if m > 0.9 else "text"})
            # user reviews the card: fixes a wrong field 60% of the time
            fields = dict(ex.fields)
            for f, ok in correct.items():
                if not ok and r.random() < 0.6:
                    if labels.get(f) is None:
                        fields.pop(f, None)
                    else:
                        fields[f] = labels[f]
            if fields:
                st = st.with_updates(fields, "voice" if m > 0.9 else "text", ttl)
            res.answers.append({"question_id": "checkin_fun", "answer": "free_text", "week": w, "user": uid})
        if self.crn.u("q2", uid, w) < 0.88:
            st = st.with_updates({"pace": t.pace}, "tap", ttl)
        return st

    # ---- a full week ------------------------------------------------------
    def run_week(self, w: int, engine: Engine, policy: Policy, past_pairs: set) -> WeekResult:
        res = WeekResult()
        now = week_start(w)
        engine.now = now
        engine.past_pairs = past_pairs
        engine.states = {}
        for uid in sorted(self.students):
            st = self.checkin(uid, w, now, res)
            if st is not None:
                engine.states[uid] = st
        participants = sorted(engine.states)
        res.participants = len(participants)

        # follow-ups (at most one per user per check-in)
        for uid in participants:
            qid = None
            if policy.followup == "adaptive":
                d = engine.next_question(uid, pool=participants)
                if d.ask:
                    qid = d.ask.question_id
                elif d.breakdown:
                    res.followups_skipped_low_value += 1
            elif policy.followup == "fixed":
                qid = policy.fixed_qid
            elif policy.followup == "random":
                qid = self.crn.rng("rq", uid, w).choice(FOLLOWUPS).id
            if qid:
                from .questions import ALL_QUESTIONS, is_known
                q = ALL_QUESTIONS[qid]
                if is_known(q, engine.confirmed(uid)):
                    continue
                ans = self.followup_answer(uid, qid, w)
                res.followups_asked += 1
                res.answers.append({"question_id": qid, "answer": ans, "week": w, "user": uid})
                upd = q.answer(ans).updates
                if upd:
                    engine.states[uid] = engine.apply(engine.states[uid], upd)

        # allocation
        edges = engine.edges(participants, profile_only=policy.profile_only)
        res.with_edge = len({n for a, b, _ in edges for n in (a, b)})
        if policy.explore:
            r = self.crn.rng("explore", w)
            edges = [(a, b, s if r.random() > policy.explore else r.uniform(0.05, 0.6)) for a, b, s in edges]
        from ..core.matching import allocate
        from ..config import settings
        alloc = allocate(policy.allocation, edges, 1, settings.min_edge_score)
        res.total_edge_score = alloc.total

        for a, b, score in alloc.pairs:
            a, b = min(a, b), max(a, b)
            past_pairs.add(frozenset((a, b)))
            res.exposures.append(self.outcome(w, now, engine, a, b, score, policy))
        return res

    def outcome(self, w, now, engine: Engine, a, b, score, policy: Policy) -> dict:
        sa, sb = self.students[a], self.students[b]
        ca, cb = engine.confirmed(a), engine.confirmed(b)
        plan, p_plan = None, None
        ranked = engine.scorer.ranked_plans(sa, sb, ca, cb) if (sa.plans_opt_in and sb.plans_opt_in) else []
        if ranked:
            pick = 0
            if policy.explore and self.crn.u("plan_explore", w, a, b) < policy.explore:
                pick = self.crn.rng("plan_pick", w, a, b).randrange(min(10, len(ranked)))
            plan, p_plan = ranked[pick]
        shown = plan is not None and show_plan(sa, sb, ca, cb)
        row = {
            "domain": "dating", "week": w, "at": now.isoformat(), "a": a, "b": b, "policy": policy.name,
            "mode": "plan_first" if shown else "chat_first",
            "edge_score": round(score, 4),
            "x_interest": engine.scorer.features(sa, sb, ca, cb),
            "x_profile": interest_features(sa, sb, ca, cb, profile_only=True),
            "plan": plan.key if plan else None, "p_plan": round(p_plan, 4) if p_plan else None,
            "x_plan": plan_features(sa, sb, ca, cb, plan) if plan else None,
            "cross_campus": sa.institution_id != sb.institution_id,
        }
        resp = {}
        for u, v in ((a, b), (b, a)):
            t = self.truths[u]
            viewed = self.crn.u("view", w, u, v) < t.view_rate
            if not viewed:
                resp[u] = "timeout"
                continue
            yes = self.crn.u("yes", w, u, v) < self.true_interest(u, v, w, plan, shown)
            resp[u] = "yes" if yes else ("pass" if self.crn.u("pass", w, u, v) < 0.8 else "timeout_after_view")
        row["response_a"], row["response_b"] = resp[a], resp[b]
        row["viewed_a"] = resp[a] != "timeout"
        row["viewed_b"] = resp[b] != "timeout"
        row["both_viewed"] = row["viewed_a"] and row["viewed_b"]
        row["mutual"] = resp[a] == "yes" and resp[b] == "yes"
        row["plan_accepted"] = None
        row["replan"] = None
        if row["mutual"] and plan is not None:
            acc = {u: self.crn.u("accept", w, u, plan.key) < self.true_plan_accept(u, plan, w) for u in (a, b)}
            row["plan_accepted"] = all(acc.values())
            if not row["plan_accepted"]:
                rejecter = a if not acc[a] else b
                if self.crn.u("diffplan", w, rejecter) < 0.7:
                    # "Interested, different plan": interest kept, plan changes
                    avoid = plan.window if plan.window not in self.truths[rejecter].week_avail(self.crn, rejecter, w) else None
                    new = engine.replan(a, b, [plan.key], avoid)
                    if new:
                        from .domain import plan_from_key
                        np_ = plan_from_key(new["key"])
                        acc2 = all(self.crn.u("accept2", w, u, np_.key) < self.true_plan_accept(u, np_, w) for u in (a, b))
                        row["replan"] = {"by": rejecter, "plan": np_.key, "accepted": acc2,
                                         "x_plan": plan_features(sa, sb, ca, cb, np_)}
        # "We met": did the accepted plan actually happen, and would each see the other again?
        row["met"], row["again_a"], row["again_b"] = None, None, None
        happened = row["plan_accepted"] or (row["replan"] or {}).get("accepted")
        if happened:
            row["met"] = self.crn.u("met", w, a, b) < 0.8
            if row["met"]:
                for u, v, k in ((a, b, "again_a"), (b, a, "again_b")):
                    t = self.true_interest(u, v, w, None, False)
                    x = self.crn.u("again", w, u, v)
                    row[k] = "yes" if x < t else ("maybe" if x < t + 0.2 else "no")
        return row


def make_engine(world: World, scorer=None) -> Engine:
    from .scoring import Scorer
    return Engine(students=world.students, states={}, blocks=world.blocks, scorer=scorer or Scorer())
