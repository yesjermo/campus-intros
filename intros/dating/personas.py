"""Named demo personas (fictional) and the scripted scenario checks.

The same personas are seeded into PostgreSQL for the mobile demo and used
in-memory by `scenario_checks()` (dashboard + tests), so the demonstrations are
deterministic regardless of the simulated population around them.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from ..core.preferences import FieldValue, PreferenceState
from .domain import Blocks, Student
from .eligibility import check_pair
from .extraction import extract
from .recommender import Engine

ALL = frozenset({"woman", "man", "nonbinary"})


def personas() -> list[Student]:
    S = Student
    return [
        S(1, "Mia", 21, 1, "undergrad", "woman", frozenset({"man"}), 19, 26, "nearby",
          interests=frozenset({"climbing", "hiking", "film"})),
        S(2, "Ethan", 22, 4, "undergrad", "man", frozenset({"woman"}), 19, 26, "nearby",
          interests=frozenset({"hiking", "climbing", "photography"})),
        S(3, "Jason", 21, 1, "undergrad", "man", frozenset({"woman"}), 19, 25, "own_campus",
          interests=frozenset({"climbing", "hiking", "film"})),
        S(4, "Arjun", 26, 3, "professional", "man", frozenset({"woman"}), 21, 32, "citywide",
          preferred_stages=frozenset({"masters", "doctoral", "professional"}), stage_dealbreaker=True,
          interests=frozenset({"hiking", "film", "jazz"})),
        S(5, "Leo", 20, 2, "associate", "man", frozenset({"woman"}), 18, 26, "own_campus",
          interests=frozenset({"climbing", "hiking"})),
        S(6, "Nathan", 25, 1, "doctoral", "man", frozenset({"woman"}), 20, 31, "own_campus",
          preferred_stages=frozenset({"masters", "doctoral"}), stage_dealbreaker=False,
          interests=frozenset({"film", "museums"})),
        S(7, "Ryan", 23, 1, "masters", "man", frozenset({"woman"}), 19, 27, "own_campus",
          interests=frozenset({"board games", "film"})),
        S(8, "Sam", 20, 1, "undergrad_first_year", "nonbinary", ALL, 18, 24, "own_campus",
          interests=frozenset({"anime", "board games"})),
        S(9, "Joy", 24, 5, "masters", "woman", frozenset({"man"}), 21, 29, "own_campus",
          interests=frozenset({"coding", "running", "jazz"})),
        S(10, "Kai", 25, 5, "doctoral", "man", frozenset({"woman"}), 21, 29, "own_campus",
          interests=frozenset({"coding", "running", "jazz"})),
        S(11, "Hana", 19, 6, "undergrad_first_year", "woman", frozenset({"man"}), 18, 23, "own_campus",
          interests=frozenset({"thrifting", "poetry"})),
        S(12, "Rowan", 19, 1, "undergrad_first_year", "nonbinary", ALL, 18, 24, "own_campus",
          interests=frozenset({"anime", "baking"})),
    ]


PERSONA_PROFILE = {
    1: ([("p_sunday", "A hike up the fire trails, then hot pot"), ("p_learning", "Bouldering, slowly"),
         ("p_green", "Someone who volunteers without making it a personality")],
        {"religion": "agnostic", "politics": "liberal", "family": "unsure"},
        {"politics": {"values": ["liberal", "moderate"], "dealbreaker": False}}),
    2: ([("p_spot", "The trail above Lake Merritt at sunset"), ("p_weekend", "Go climbing, then find good dumplings"),
         ("p_debate", "Which photography film stock is best")],
        {"religion": "christian", "politics": "moderate", "family": "open"}, {}),
    3: ([("p_sunday", "Hiking and a podcast"), ("p_spot", "The climbing gym")], {"politics": "liberal"}, {}),
    4: ([("p_learning", "Jazz piano"), ("p_spot", "The law library, sadly")],
        {"religion": "hindu", "family": "wants_kids"}, {"family": {"values": ["wants_kids", "open"], "dealbreaker": True}}),
    6: ([("p_spot", "The film museum on Thursdays"), ("p_debate", "Whether a museum gift shop counts as art")],
        {"religion": "jewish", "politics": "liberal"}, {}),
    7: ([("p_weekend", "Board games and takeout"), ("p_learning", "Chess openings")], {"family": "doesnt_want"}, {}),
    8: ([("p_weekend", "Anime marathon and board games")], {}, {}),
    9: ([("p_sunday", "A run by the river, then coding at a cafe"), ("p_spot", "The noraebang in Koreatown")],
        {"politics": "moderate"}, {}),
    10: ([("p_sunday", "Running club, then the library for my research"), ("p_debate", "Tabs versus spaces in code")],
         {"politics": "moderate"}, {}),
    12: ([("p_learning", "Baking milk bread"), ("p_weekend", "Anime and a night market crawl")], {}, {}),
}


def _with_profile(s: Student) -> Student:
    from .profile import make_prompt
    prompts, about, prefs = PERSONA_PROFILE.get(s.id, ((), {}, {}))
    s.prompts = tuple(make_prompt(pid, text) for pid, text in prompts)
    s.about, s.prefs = dict(about), dict(prefs)
    return s


def persona_blocks() -> Blocks:
    b = Blocks()
    b.add(1, 3)  # Mia blocked Jason
    return b


def persona_checkins(now: datetime) -> dict[int, dict[str, FieldValue]]:
    ttl = now + timedelta(days=7)

    def fv(v, src="tap", exp=ttl):
        return FieldValue(v, True, src, now - timedelta(hours=2), exp)

    return {
        2: {"activity": fv(["outdoors"]), "availability": fv({"sun_aft": True, "sat_eve": True}), "pace": fv("plan_first")},
        3: {"activity": fv(["outdoors"]), "availability": fv({"sun_aft": True})},
        6: {"activity": fv(["arts"])},
        # Ryan's Saturday-evening availability expired yesterday; it must not count
        7: {"activity": fv(["games"]), "availability": fv({"sat_eve": True}, exp=now - timedelta(days=1))},
        9: {"activity": fv(["workout"]), "availability": fv({"sun_aft": True, "sat_aft": True, "sat_eve": False,
                                                              "fri_eve": False, "weekday_eve": True, "sun_eve": False}),
            "pace": fv("plan_first")},
        10: {"activity": fv(["workout"]), "availability": fv({"sun_aft": True, "sat_aft": False, "sat_eve": False,
                                                               "fri_eve": False, "weekday_eve": False, "sun_eve": False}),
             "budget": fv("free"), "area": fv("near_campus"), "pace": fv("plan_first")},
    }


def persona_engine(now: datetime | None = None, scorer=None) -> Engine:
    now = now or datetime.now(timezone.utc)
    studs = {s.id: _with_profile(s) for s in personas()}
    states = {uid: PreferenceState(now, fields) for uid, fields in persona_checkins(now).items()}
    e = Engine(students=studs, states=states, blocks=persona_blocks(), now=now)
    if scorer is not None:
        e.scorer = scorer
    return e


def scenario_checks(scorer=None) -> list[dict]:
    """Each check returns what happened plus a pass/fail flag."""
    now = datetime.now(timezone.utc)
    out = []

    def check(name, ok, detail):
        out.append({"scenario": name, "passed": bool(ok), "detail": detail})

    # 1. Text check-in, corrected before saving -------------------------------
    e = persona_engine(now, scorer)
    text = "idk maybe a hike or bouldering this weekend, nothing too pricey"
    ex = extract(text, "Bay Area")
    before = dict(e.confirmed(1))
    edited = {**ex.fields, "activity": ["outdoors"]}  # user removes 'workout' on the review card
    e.states[1] = e.apply(e.state(1), edited, "text")
    check("Text check-in is editable before saving", not before and e.confirmed(1)["activity"] == ["outdoors"]
          and "availability" not in e.confirmed(1),
          {"text": text, "proposed": ex.fields, "ambiguous": ex.ambiguous, "confirmed_after_edit": e.confirmed(1),
           "note": "nothing was used for ranking until confirmed; 'this weekend' left availability unset"})

    # 2. Adaptive follow-up that changes the plan --------------------------------
    d = e.next_question(1)
    intro_before = e.recommend(1)
    changed, after, scenarios = False, None, {}
    if d.ask:
        scenarios = {s.answer: {"best_plan": s.best_item, "p_accept": round(s.best_score, 3),
                                "current_plan_scored": round(s.current_item_score, 3)} for s in d.ask.scenarios}
        # Mia answers "No": the Sunday plan is no longer feasible, so the plan moves
        answer = next((s.answer for s in d.ask.scenarios if s.best_item != d.ask.current_item), "yes")
        e.states[1] = e.apply(e.state(1), _answer_updates(d.ask.question_id, answer))
        after = e.recommend(1)
        changed = (intro_before["candidate_id"], (intro_before.get("plan") or {}).get("key")) != \
                  (after["candidate_id"], (after.get("plan") or {}).get("key"))
        scenarios["applied_answer"] = answer
    check("Adaptive follow-up changes the plan", d.ask is not None and changed,
          {"asked": d.ask.text if d.ask else None, "reason": d.reason,
           "top_values": [(v.question_id, round(v.value, 3)) for v in d.breakdown[:4]],
           "answer_scenarios": scenarios, "before": _brief(intro_before), "after": _brief(after)})

    # 3. Low-value question is skipped ----------------------------------------------
    d2 = e.next_question(9)
    check("Low-value follow-up is skipped", d2.ask is None and d2.breakdown,
          {"user": "Joy (activity, availability and pace confirmed; budget and area open)", "reason": d2.reason,
           "best_remaining": [(v.question_id, round(v.value, 4)) for v in d2.breakdown[:3]]})

    # 4. Cross-campus introduction allowed by both ------------------------------------
    ok_mt, why_mt = check_pair(e.students[1], e.students[2], e.blocks)
    ok_ml, why_ml = check_pair(e.students[1], e.students[5], e.blocks)
    rec = e.recommend(1)
    check("Cross-campus introduction allowed by both settings", ok_mt and not ok_ml and rec["candidate_id"] == 2,
          {"maya_theo": why_mt, "maya_leo": why_ml, "recommended": _brief(rec)})

    # 5. Interested, different plan --------------------------------------------------
    plan = rec["plan"]
    new = e.replan(1, 2, [plan["key"]], avoid_window=plan["window"]) if plan else None
    check("'Interested, different plan' keeps the introduction", plan and new and new["window"] != plan["window"],
          {"interest": "kept (yes recorded for Mia)", "original_plan": plan and plan["text"],
           "new_plan": new and new["text"], "plan_feedback": {"avoid_window": plan and plan["window"]}})

    # 6. Blocks, dealbreakers, expired availability, skipped questions -----------------
    blocked = check_pair(e.students[1], e.students[3], e.blocks)
    deal = check_pair(e.students[1], e.students[4], e.blocks)
    soft_ok, _ = check_pair(e.students[6], e.students[1], e.blocks)
    remy = e.confirmed(7)
    sam = e.recommend(8)
    check("Blocks, dealbreakers, expiry and skips handled", not blocked[0] and not deal[0] and soft_ok
          and "availability" not in remy and e.confirmed(8) == {},
          {"block": blocked[1], "dealbreaker": deal[1],
           "stage_preference_only": "Nathan prefers grad students but did not make it a dealbreaker, so Mia stays eligible",
           "expired": {"remy_confirmed_fields": remy, "note": "Saturday-evening availability expired yesterday"},
           "skipped": {"sam_confirmed_fields": e.confirmed(8),
                       "recommendation": _brief(sam) if sam else "no eligible candidates in the persona pool"}})
    return out


def _answer_updates(qid: str, key: str):
    from .questions import ALL_QUESTIONS
    return ALL_QUESTIONS[qid].answer(key).updates


def _brief(intro: dict | None) -> dict | None:
    if not intro:
        return None
    return {"with": intro["candidate"]["name"] + f" ({intro['candidate']['school']})",
            "p_mutual": intro["p_mutual"], "plan": (intro.get("plan") or {}).get("text"),
            "p_accept": (intro.get("plan") or {}).get("p_accept")}
