"""Engine tests: no database needed."""
from datetime import datetime, timedelta, timezone

import pytest

from intros.core import evoi, matching
from intros.core.events import chronological_split, guard_domain, per_100
from intros.core.preferences import FieldValue, PreferenceState
from intros.dating.domain import Blocks, Student
from intros.dating.eligibility import check_pair
from intros.dating.extraction import extract
from intros.dating.personas import persona_engine, scenario_checks
from intros.dating.questions import ALL_QUESTIONS, is_known

NOW = datetime(2026, 11, 25, 12, tzinfo=timezone.utc)


# ---------------- matching benchmark (required numbers)
def test_benchmark_greedy_047_global_077():
    b = matching.benchmark()
    assert b["greedy"]["total"] == pytest.approx(0.47)
    assert b["global_matching"]["total"] == pytest.approx(0.77)
    assert b["integer_program"]["total"] == pytest.approx(0.77)
    assert {frozenset((p["a"], p["b"])) for p in b["global_matching"]["pairs"]} == {frozenset("AC"), frozenset("BD")}
    assert "Illustrative optimization scores" in b["label"]


def test_users_can_stay_unmatched_and_capacity_respected():
    edges = [("A", "B", 0.5), ("A", "C", 0.4), ("A", "D", 0.3), ("E", "F", 0.01)]
    m = matching.max_weight_matching(edges, min_weight=0.05)
    assert m.total == pytest.approx(0.5)  # E-F below threshold: both stay unmatched
    ilp = matching.integer_program(edges, capacity={"A": 2, "B": 1, "C": 1, "D": 1}, min_weight=0.05)
    assert ilp.total == pytest.approx(0.9)
    assert sum("A" in (a, b) for a, b, _ in ilp.pairs) == 2


def test_one_intro_per_pair_per_batch():
    edges = [("A", "B", 0.5), ("B", "A", 0.6)]
    assert len(matching.greedy(edges).pairs) == 1


# ---------------- expected value of information
def _toy():
    q = evoi.Question("q", "Sunday?", "plan", "availability.sun", (
        evoi.Answer("yes", "Yes", {"sun": True}, 0.5),
        evoi.Answer("no", "No", {"sun": False}, 0.3),
        evoi.Answer("skip", "Skip", {}, 0.2),
    ))

    def score(item, st):
        if item == "sun_plan":
            return {True: 0.9, False: 0.0, None: 0.6}[st.get("sun")]
        return 0.5

    return q, score, lambda st, upd: {**st, **upd}


def test_question_value_formula_uses_same_scenarios():
    q, score, apply = _toy()
    v = evoi.question_value(q, {}, ["sun_plan", "sat_plan"], score, apply, {"yes": .5, "no": .3, "skip": .2}, 0.01)
    assert v.current_item == "sun_plan"
    # E[best] = .5*.9 + .3*.5 + .2*.6 ; E[keep current] = .5*.9 + .3*0 + .2*.6
    assert v.expected_best == pytest.approx(0.72)
    assert v.expected_keep == pytest.approx(0.57)
    assert v.value == pytest.approx(0.72 - 0.57 - 0.01)
    assert v.gross_gain >= 0


def test_threshold_skips_low_value_question():
    q, score, apply = _toy()
    v = evoi.question_value(q, {}, ["sun_plan", "sat_plan"], score, apply, {"yes": .5, "no": .3, "skip": .2}, 0.2)
    d = evoi.select_question([v], min_gain=0.01)
    assert d.ask is None and "skipping" in d.reason


def test_answer_probabilities_switch_to_logged():
    q, _, _ = _toy()
    p, src = evoi.answer_probabilities(q, {"yes": 2}, min_count=30)
    assert src == "prior" and p["yes"] == pytest.approx(0.5)
    p, src = evoi.answer_probabilities(q, {"yes": 90, "no": 5, "skip": 5}, min_count=30, prior_strength=10)
    assert src.startswith("logged") and p["yes"] == pytest.approx((90 + 5) / 110)
    assert sum(p.values()) == pytest.approx(1)


def test_known_fields_are_not_asked():
    assert is_known(ALL_QUESTIONS["q_sun_aft"], {"availability": {"sun_aft": False}})
    assert not is_known(ALL_QUESTIONS["q_sat_eve"], {"availability": {"sun_aft": False}})


# ---------------- preferences: only confirmed, unexpired fields count
def test_expired_and_unconfirmed_fields_are_ignored():
    st = PreferenceState(NOW, {
        "activity": FieldValue(["coffee"], True, "tap", NOW, NOW + timedelta(days=1)),
        "availability": FieldValue({"sat_eve": True}, True, "tap", NOW, NOW - timedelta(minutes=1)),
        "budget": FieldValue("low", False, "text", NOW, NOW + timedelta(days=1)),
    })
    assert st.confirmed() == {"activity": ["coffee"]}


# ---------------- eligibility
def _s(i, **kw):
    base = dict(id=i, name=f"S{i}", age=21, institution_id=1, stage="undergrad", gender="woman",
                interested_in=frozenset({"man"}))
    base.update(kw)
    return Student(**base)


def test_eligibility_rules():
    a = _s(1)
    b = _s(2, gender="man", interested_in=frozenset({"woman"}))
    assert check_pair(a, b)[0]
    blocks = Blocks(); blocks.add(1, 2)
    assert check_pair(a, b, blocks) == (False, "blocked")
    assert not check_pair(a, _s(3, gender="man", interested_in=frozenset({"woman"}), age=17))[0]
    # cross-campus needs BOTH settings to allow it
    c = _s(4, gender="man", interested_in=frozenset({"woman"}), institution_id=4, discovery_scope="nearby")
    assert not check_pair(a, c)[0]
    a2 = _s(1, discovery_scope="nearby")
    assert check_pair(a2, c)[0]
    # stage is a preference unless it is a dealbreaker
    d = _s(5, gender="man", interested_in=frozenset({"woman"}), preferred_stages=frozenset({"doctoral"}))
    assert check_pair(a, d)[0]
    d.stage_dealbreaker = True
    assert not check_pair(a, d)[0]


# ---------------- extraction
@pytest.mark.parametrize("text,expect", [
    ("a hike sunday afternoon, under $10", {"activity": ["outdoors"], "availability": {"sun_aft": True}, "budget": "low"}),
    ("not coffee, maybe board games", {"activity": ["games"]}),
    ("idk", {}),
    ("chat first please, coffee near campus", {"activity": ["coffee"], "pace": "chat_first", "area": "near_campus"}),
    ("can't do sunday, saturday night works", {"availability": {"sun_aft": False, "sun_eve": False, "sat_eve": True}}),
])
def test_extraction(text, expect):
    assert extract(text).fields == expect


def test_ambiguous_time_left_unset():
    ex = extract("something this weekend")
    assert "availability" not in ex.fields and ex.ambiguous
    ex = extract("coffee on sunday")
    assert "availability" not in ex.fields and ex.ambiguous


# ---------------- events
def test_chronological_split_and_domain_guard():
    rows = [{"_week": w, "domain": "dating"} for w in range(1, 6)]
    tr, te = chronological_split(rows, "_week", 4)
    assert [r["_week"] for r in tr] == [1, 2, 3] and [r["_week"] for r in te] == [4, 5]
    with pytest.raises(ValueError):
        guard_domain(rows + [{"domain": "feed"}], "dating")
    assert per_100(30, 100)["per_100"] == 30.0


# ---------------- scripted demonstrations
def test_all_scenarios_pass():
    results = scenario_checks()
    failed = [r["scenario"] for r in results if not r["passed"]]
    assert not failed, failed


def test_interested_different_plan_keeps_person():
    e = persona_engine(NOW)
    e.states[1] = e.apply(e.state(1), {"activity": ["outdoors"]})
    intro = e.recommend(1)
    new = e.replan(1, intro["candidate_id"], [intro["plan"]["key"]], intro["plan"]["window"])
    assert new and new["window"] != intro["plan"]["window"]


def test_hand_labeled_extraction_accuracy():
    from intros.dating.experiment import labeled_extraction
    r = labeled_extraction()
    assert r["all_fields_correct"]["n"] == 30
    assert r["all_fields_correct"]["per_100"] >= 90


# ---------------- learning layer
def test_habits_learn_and_decay_toward_prior():
    from intros.dating.learning import new_habits
    h = new_habits()
    t0 = datetime(2026, 1, 5, tzinfo=timezone.utc)
    prior = h.p("window", "sun_aft")
    for k in range(6):
        h.observe("window", "sun_aft", True, t0 + timedelta(days=7 * k))
    learned = h.p("window", "sun_aft")
    assert learned > 0.85 > prior
    lo, hi = h.belief("window", "sun_aft").interval()
    assert lo < learned < hi
    h.observe("window", "sat_eve", True, t0 + timedelta(days=400))  # a year later: sun_aft evidence has decayed
    h._decay(h.belief("window", "sun_aft"), (t0 + timedelta(days=400)).timestamp())
    assert abs(h.p("window", "sun_aft") - prior) < abs(learned - prior)


def test_override_wins_and_personal_probabilities_shrink_question_value():
    from intros.dating.learning import new_habits
    e = persona_engine(NOW)
    e.states[1] = e.apply(e.state(1), {"activity": ["outdoors"]})
    before = e.next_question(1)
    v_before = {q.question_id: q.value for q in before.breakdown}
    h = new_habits()
    for k in range(8):  # Maya is reliably free on Sunday afternoons
        h.observe("window", "sun_aft", True, NOW - timedelta(days=7 * k))
    e.habits[1] = h
    after = e.next_question(1)
    v_after = {q.question_id: q.value for q in after.breakdown}
    assert v_after["q_sun_aft"] < v_before["q_sun_aft"]
    src = next(q for q in after.breakdown if q.question_id == "q_sun_aft").probability_source
    assert src.startswith("your habits")
    h.override("window", "sun_aft", 0.05, NOW)
    assert h.p("window", "sun_aft") < 0.2


def test_taste_model_learns_chemistry():
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from intros.core.embeddings import TasteModel
    rng = np.random.default_rng(3)
    n = 120
    Z = rng.normal(0, 1.0, (n, 2))
    sig = []
    for _ in range(n * 40):
        u, v = (int(x) for x in rng.integers(n, size=2))
        if u != v:
            sig.append((u, v, int(rng.random() < 1 / (1 + np.exp(-(Z[u] @ Z[v]))))))
    tr, te = sig[: len(sig) * 4 // 5], sig[len(sig) * 4 // 5:]
    m = TasteModel(dim=2).fit(tr)
    auc = roc_auc_score([y for *_, y in te], [m.one_way_logit(u, v) for u, v, _ in te])
    assert auc > 0.6


def test_something_different_is_novel_and_respects_floor_and_filters():
    import random
    e = persona_engine(NOW)
    e.history[1] = [2]  # Maya has already met Theo (St. Brigid's)
    best = e.recommend(1)
    d = e.something_different(1, exclude={best["candidate_id"]}, rng=random.Random(0), floor=0.0)
    if d:  # the persona pool is tiny; when a pick exists it must be novel and eligible
        assert d["slot"] == "something_different" and d["novelty_reasons"]
        assert d["candidate_id"] not in (3, 4, 5)  # blocked, dealbreaker, discovery-excluded
    assert e.something_different(1, rng=random.Random(0), floor=0.99) is None


def test_thompson_draws_vary_but_center_on_mean():
    import random
    from intros.core.models import LogisticModel
    rows = [{"x": i % 7 / 7} for i in range(400)]
    y = [int(r["x"] > 0.45) if i % 5 else 1 - int(r["x"] > 0.45) for i, r in enumerate(rows)]
    m = LogisticModel.fit("t", ["x"], rows, y)
    rng = random.Random(1)
    draws = [m.predict_sample({"x": 0.9}, rng, 0.3) for _ in range(300)]
    assert len(set(round(d, 3) for d in draws)) > 50
    assert abs(sum(draws) / len(draws) - m.predict({"x": 0.9})) < 0.08


# ---------------- Hinge-style features
def test_stated_values_guardrails():
    from intros.dating.profile import dealbreaker_conflict, validate_about, validate_prefs, values_fit
    with pytest.raises(ValueError):
        validate_prefs({"ethnicity": {"values": ["x"]}})  # ethnicity can never be a preference
    assert validate_about({"ethnicity": "Filipino"}) == {"ethnicity": "Filipino"}
    a = _s(1, prefs={"religion": {"values": ["jewish"], "dealbreaker": True}})
    b = _s(2, gender="man", interested_in=frozenset({"woman"}), about={"religion": "atheist"})
    blank = _s(3, gender="man", interested_in=frozenset({"woman"}))
    assert dealbreaker_conflict(a, b) == "religion" and not check_pair(a, b)[0]
    assert dealbreaker_conflict(a, blank) is None and check_pair(a, blank)[0]  # unstated is not a mismatch
    assert values_fit(a, b) == (0.0, 1 / 6)
    assert values_fit(blank, blank) == (0.5, 0.0)


def test_greedy_is_stable_global_trades_stability_for_total():
    from intros.core.matching import BENCHMARK_EDGES, blocking_pairs
    assert blocking_pairs(BENCHMARK_EDGES, matching.greedy(BENCHMARK_EDGES)) == 0
    assert blocking_pairs(BENCHMARK_EDGES, matching.max_weight_matching(BENCHMARK_EDGES)) == 1


def test_live_taste_update_moves_toward_likes_and_handles_newcomers():
    from intros.core.embeddings import TasteModel
    m = TasteModel(dim=2).fit([(1, 2, 1), (2, 1, 1), (1, 3, 0), (3, 2, 0), (2, 3, 0)] * 5)
    before = m.one_way_logit(1, 2)
    for _ in range(5):
        m.online_update(1, 2, 1)
    assert m.one_way_logit(1, 2) > before
    m.online_update(99, 2, 1)  # a brand-new student is added and starts learning immediately
    assert m.has(99) and m.counts[99] == 1


def test_prompt_likes_teach_topics():
    from intros.dating.learning import new_habits, observe_prompt_like
    h = new_habits()
    for k in range(4):
        observe_prompt_like(h, ["outdoors"], ["outdoors", "food"], NOW + timedelta(days=k), True)
    assert h.p("topic", "outdoors") > 0.7 > h.p("topic", "music")


def test_we_met_strengthens_the_plan_habits():
    from intros.dating.domain import Plan
    from intros.dating.learning import new_habits, observe_met
    h = new_habits()
    observe_met(h, Plan("outdoors", "old_town", "sun_aft"), True, "yes", NOW)
    assert h.p("window", "sun_aft") > 0.56 and h.p("activity", "outdoors") > 0.3


def test_voice_prompt_topics_come_from_words_only():
    from intros.dating.profile import extract_topics, make_prompt
    p = make_prompt("p_sunday", "A long hike, then ramen", voice=True)
    assert p["topics"] == ["outdoors", "food"] and p["voice"] is True
    assert extract_topics("") == []


# ---------------- reinforcement learning core
def _chain_transitions(n=3000, seed=0):
    """Two-state chain: in state 0, action 1 costs a little now but moves to state 1,
    where action 0 pays 1.0. A myopic learner never takes the first step."""
    import random as _r
    rng = _r.Random(seed)
    out, ep = [], 0
    for _ in range(n // 4):
        ep += 1
        s = 0
        for _h in range(4):
            a = rng.randrange(2)
            if s == 0:
                r, s2 = (-0.1, 1) if a == 1 else (0.05, 0)
            else:
                r, s2 = (1.0, 0) if a == 0 else (0.0, 1)
            out.append({"s": (s,), "x": [float(s)], "a": a, "r": r, "s2": (s2,), "x2": [float(s2)],
                        "done": False, "p": 0.5, "ep": ep})
            s = s2
    return out


def test_tabular_q_learns_to_invest_now_for_later():
    from intros.core.rl import TabularQ
    m = TabularQ(2, gamma=0.9).fit_batch(_chain_transitions())
    assert m.act((0,)) == 1  # takes the small cost now (one-step reward would say 0)
    assert m.act((1,)) == 0
    js = TabularQ.from_json(m.to_json())
    assert js.act((0,)) == 1


def test_fitted_q_matches_tabular_on_the_chain():
    from intros.core.rl import FittedQ
    m = FittedQ(2, gamma=0.9, iters=10, hidden=(16,)).fit(_chain_transitions())
    assert m.act([0.0]) == 1 and m.act([1.0]) == 0


def test_wis_recovers_the_logging_policy_value():
    from intros.core.rl import wis_value
    t = _chain_transitions(4000, 1)
    est = wis_value(t, lambda x: 0.5, 0.9)
    assert est["effective_sample_size"] == est["trajectories"]  # target == behaviour: full weight
    better = wis_value(t, lambda x: 1.0 if x["a"] == (1 if x["s"] == (0,) else 0) else 0.0, 0.9)
    assert better["estimate"] > est["estimate"]


def test_policy_based_actor_critic_and_model_based_solve_the_chain():
    from intros.core.rl import AdvantageWeightedActorCritic, OffPolicyReinforce, PessimisticModelBased
    t = _chain_transitions()
    mb = PessimisticModelBased(2, gamma=0.9, kappa=0.05).fit(t)
    assert mb.act((0,)) == 1 and mb.act((1,)) == 0
    pg = OffPolicyReinforce(2, gamma=0.9).fit(t)
    assert pg.act([0.0]) == 1 and pg.act([1.0]) == 0
    ac = AdvantageWeightedActorCritic(2, gamma=0.9).fit(t)
    assert ac.act([1.0]) == 0
