"""Which method wins where. ALL RESULTS ARE SIMULATED.

Three questions, each answered on the same footing:

1. Accuracy: which model best predicts mutual interest and plan acceptance?
   Rules vs logistic regression vs gradient-boosted trees vs a small neural
   network, on a chronological holdout, judged by log loss (calibrated
   probabilities matter because every downstream decision multiplies them),
   AUC, Brier, calibration error, and training/prediction cost.
2. Matchmaking: which allocation is best? Greedy vs global maximum-weight
   matching, judged on the simulator's TRUE expected mutual matches, coverage,
   stability (blocking pairs) and run time.
3. Sequential decisions: which reinforcement-learning family? (see policy_sim)

`recommend()` turns the numbers into one choice per outcome, with a reason.
"""
from __future__ import annotations

import time

import numpy as np

from ..config import settings
from ..core.matching import allocate, blocking_pairs
from ..core.models import LogisticModel, SklearnModel, classification_metrics


def ece(p, y, bins: int = 10) -> float:
    """Expected calibration error: average |predicted - observed| over probability bins."""
    p, y = np.asarray(p, float), np.asarray(y, int)
    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            tot += m.sum() / len(p) * abs(p[m].mean() - y[m].mean())
    return round(float(tot), 4)


def _fit_sklearn(kind: str, X, y):
    if kind == "gradient_boosting":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                              l2_regularization=1.0, random_state=0).fit(X, y)
    if kind == "neural_net":
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, max_iter=500,
                                                             early_stopping=True, random_state=0)).fit(X, y)
    raise ValueError(kind)


def compare_predictors(name: str, features: list[str], rules, train: list[dict], test: list[dict]) -> dict:
    ytr = [int(r["_y"]) for r in train]
    yte = [int(r["_y"]) for r in test]
    Xtr = np.array([[float(r.get(f, 0.0)) for f in features] for r in train])
    out, models = {}, {}
    cands = {
        "rules (hand-set)": lambda: rules,
        "logistic regression": lambda: LogisticModel.fit(name + "_lr", features, train, ytr),
        "gradient boosting": lambda: SklearnModel(name + "_gbm", features, _fit_sklearn("gradient_boosting", Xtr, ytr)),
        "neural network": lambda: SklearnModel(name + "_mlp", features, _fit_sklearn("neural_net", Xtr, ytr)),
    }
    for label, make in cands.items():
        t0 = time.perf_counter()
        m = make()
        fit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        p = [m.predict(r) for r in test]
        pred_ms = (time.perf_counter() - t1) / max(1, len(test)) * 1000
        met = classification_metrics(p, yte)
        met.update({"ece": ece(p, yte), "fit_seconds": round(fit_s, 3), "predict_ms_per_row": round(pred_ms, 4)})
        out[label] = met
        models[label] = m
    return {"train_n": len(train), "test_n": len(test), "results": out, "_models": models}


def compare_allocation(world, engine, weeks=range(13, 17)) -> dict:
    """Same edges, same students: greedy vs global matching, scored against the truth."""
    from .simulate import WeekResult, week_start
    rows = {"greedy": [], "global": []}
    for w in weeks:
        now = week_start(w)
        engine.now, engine.states = now, {}
        res = WeekResult()
        for uid in sorted(world.students):
            st = world.checkin(uid, w, now, res)
            if st is not None:
                engine.states[uid] = st
        parts = sorted(engine.states)
        edges = engine.edges(parts)
        with_edge = {n for a, b, _ in edges for n in (a, b)}
        for m in rows:
            t0 = time.perf_counter()
            al = allocate(m, edges, 1, settings.min_edge_score)
            ms = (time.perf_counter() - t0) * 1000
            true = sum(world.true_interest(a, b, w, None, False) * world.true_interest(b, a, w, None, False)
                       for a, b, _ in al.pairs)
            rows[m].append({"pairs": len(al.pairs), "predicted_total": al.total, "true_expected_mutual": true,
                            "coverage": 2 * len(al.pairs) / max(1, len(with_edge)),
                            "blocking_pairs": blocking_pairs(edges, al), "ms": ms, "edges": len(edges)})
    summ = {}
    for m, rs in rows.items():
        k = len(rs)
        summ[m] = {"batches": k, "edges_per_batch": round(sum(r["edges"] for r in rs) / k),
                   "introductions_per_batch": round(sum(r["pairs"] for r in rs) / k, 1),
                   "true_expected_mutual_per_batch": round(sum(r["true_expected_mutual"] for r in rs) / k, 2),
                   "predicted_total_per_batch": round(sum(r["predicted_total"] for r in rs) / k, 2),
                   "coverage_pct": round(100 * sum(r["coverage"] for r in rs) / k, 1),
                   "blocking_pairs_per_batch": round(sum(r["blocking_pairs"] for r in rs) / k, 1),
                   "ms_per_batch": round(sum(r["ms"] for r in rs) / k, 1)}
    return summ


def recommend(pred: dict, alloc: dict, policy: dict | None, learning: dict | None) -> list[dict]:
    recs = []
    for task, block in pred.items():
        res = block["results"]
        win = min((k for k in res if res[k].get("log_loss") is not None), key=lambda k: res[k]["log_loss"])
        lr = res["logistic regression"]
        margin = round(lr["log_loss"] - res[win]["log_loss"], 4)
        if win != "logistic regression" and margin < 0.003:
            choice, why = "logistic regression", (f"{win} is only {margin} log loss better; logistic is faster, "
                                                  "inspectable and gives the posterior uncertainty Thompson sampling needs")
        else:
            choice, why = win, (f"lowest log loss ({res[win]['log_loss']}, AUC {res[win].get('auc')}), "
                                f"calibration error {res[win]['ece']}")
        recs.append({"outcome": f"Accuracy: {task}", "choice": choice, "why": why})
    g, gl = alloc["greedy"], alloc["global"]
    recs.append({"outcome": "Matchmaking: who meets whom",
                 "choice": "global maximum-weight matching" if gl["true_expected_mutual_per_batch"] >= g["true_expected_mutual_per_batch"] else "greedy",
                 "why": f"{gl['true_expected_mutual_per_batch']} vs {g['true_expected_mutual_per_batch']} TRUE expected mutual matches per batch, "
                        f"coverage {gl['coverage_pct']}% vs {g['coverage_pct']}%, {gl['ms_per_batch']} ms per batch. Greedy is stable "
                        f"({g['blocking_pairs_per_batch']} blocking pairs vs {gl['blocking_pairs_per_batch']})."})
    if learning:
        a = learning["arms"]
        recs.append({"outcome": "Unique features: variety without losing matches",
                     "choice": "Thompson sampling above a 25% interest floor, used only when the weekly policy chooses it",
                     "why": f"always-on novel picks got {a['learning_thompson']['second_slot_mutual_per_100']['per_100']} mutual/100 "
                            f"vs {a['learning']['second_slot_mutual_per_100']['per_100']} for the safe pick, so novelty needs a policy deciding when"})
    if policy:
        ev = policy["evaluation"]
        baselines = ("random", "current rules", "current rules + something different", "fixed: never ask, next-best 2nd")
        learned = {k: v for k, v in ev.items() if k not in baselines}
        win = max(learned, key=lambda k: learned[k]["return_per_student"])
        fixed = ev.get("fixed: never ask, next-best 2nd", {}).get("return_per_student")
        mix = max(learned[win]["action_mix"].items(), key=lambda kv: kv[1])
        collapsed = mix[1] > 0.95
        if fixed is not None and fixed >= learned[win]["return_per_student"]:
            recs.append({"outcome": "Sequential decisions: weekly policy",
                         "choice": "fixed rule: never ask a follow-up, give a next-best 2nd intro (no RL)",
                         "why": f"the fixed rule scored {fixed}, above every learned policy (best: {win} at "
                                f"{learned[win]['return_per_student']}) and current rules ({ev['current rules']['return_per_student']}). "
                                "It wins only because of the simulator's assumed question fatigue; the pilot has to measure that cost."})
            return recs
        recs.append({"outcome": "Sequential decisions: weekly policy", "choice": win,
                     "why": f"highest return among learned policies ({learned[win]['return_per_student']}); current rules "
                            f"{ev['current rules']['return_per_student']}, simple fixed rule {fixed}. "
                            + (f"It collapsed to one action ('{mix[0]}', {round(mix[1] * 100)}%), so the gain comes from that simple rule, "
                               "which depends on the simulator's question-fatigue assumption." if collapsed else
                               "It uses different actions in different states.")})
    return recs
