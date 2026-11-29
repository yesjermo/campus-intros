"""Reproducible commands.

    python -m intros.cli seed        # institutions, personas, simulated students + 12 weeks of simulated history
    python -m intros.cli train       # logistic models from the database, chronological holdout
    python -m intros.cli evaluate    # simulated experiments -> reports/evaluation.json + eval_reports table
    python -m intros.cli benchmark   # the 4-node greedy vs global matching example
    python -m intros.cli scenarios   # the scripted demo checks
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timedelta, timezone

import numpy as np
from sqlalchemy import delete, select, text

from . import db
from .core.matching import benchmark
from .dating import experiment
from .dating.domain import INSTITUTIONS, SHAREABLE, Student
from .dating.personas import persona_blocks, persona_checkins, personas
from .dating.simulate import BASE, World, week_start

SEED = 7


def _student_row(s: Student, demo: bool) -> db.Student:
    return db.Student(
        id=s.id, name=s.name, age=s.age, institution_id=s.institution_id, academic_stage=s.stage, gender=s.gender,
        interested_in=sorted(s.interested_in), age_min=s.age_min, age_max=s.age_max,
        discovery_scope=s.discovery_scope, preferred_stages=sorted(s.preferred_stages),
        stage_dealbreaker=s.stage_dealbreaker, interests=sorted(s.interests), home_area=s.home_area,
        plans_opt_in=s.plans_opt_in, share_fields=sorted(s.share_fields), verified_student=s.verified_student,
        paused=s.paused, is_demo=demo, prompts=list(s.prompts), about=dict(s.about), prefs=dict(s.prefs),
    )


def seed_personas(session, now: datetime) -> None:
    session.execute(delete(db.DailyPick).where((db.DailyPick.student_id < 1000) | (db.DailyPick.candidate_id < 1000)
                                               | db.DailyPick.introduction_id.is_not(None)))
    session.execute(delete(db.TasteLive).where(db.TasteLive.student_id < 1000))
    for t in (db.IntroEvent, db.Introduction, db.Transcript, db.CheckinField, db.Block):
        if t in (db.IntroEvent,):
            ids = select(db.Introduction.id).where(db.Introduction.user_a < 1000)
            session.execute(delete(db.IntroEvent).where(db.IntroEvent.introduction_id.in_(ids)))
        elif t is db.Introduction:
            session.execute(delete(t).where((t.user_a < 1000) | (t.user_b < 1000)))
        elif t is db.Block:
            session.execute(delete(t).where(t.blocker_id < 1000))
        else:
            session.execute(delete(t).where(t.student_id < 1000))
    session.execute(delete(db.QuestionEvent).where(db.QuestionEvent.subject_id < 1000))
    session.execute(delete(db.BrowseEvent).where((db.BrowseEvent.student_id < 1000) | (db.BrowseEvent.candidate_id < 1000)))
    session.execute(delete(db.Student).where(db.Student.id < 1000))
    session.flush()
    from .dating.personas import _with_profile
    for p in personas():
        session.add(_student_row(_with_profile(p), True))
    session.flush()
    for uid, fields in persona_checkins(now).items():
        for f, fv in fields.items():
            session.add(db.CheckinField(student_id=uid, field=f, value=fv.value, source=fv.source, confirmed=True,
                                        created_at=fv.set_at, expires_at=fv.expires_at))
    for pair in persona_blocks().pairs:
        a, b = sorted(pair)
        session.add(db.Block(blocker_id=a, blocked_id=b))


def cmd_seed(args) -> None:
    from .dating.learning_sim import LearningPolicy, run_arm
    now = datetime.now(timezone.utc)
    world = World(args.seed, args.scale)
    weeks = experiment.HISTORY_WEEKS
    print(f"Simulating {len(world.students)} fictional students, {weeks} weeks of history with the learning engine ...")
    hist = run_arm(world, LearningPolicy("history_learning", second_slot="novel_thompson"), weeks)
    with db.SessionLocal() as s, s.begin():
        s.execute(text("TRUNCATE dating_intro_events, dating_introductions, dating_batches, dating_transcripts, "
                       "dating_checkin_fields, dating_blocks, dating_browse_events, dating_taste_live, dating_daily_picks, "
                       "question_events, dating_students, "
                       "dating_institutions, model_registry, eval_reports RESTART IDENTITY CASCADE"))
        for i in INSTITUTIONS:
            s.add(db.Institution(id=i.id, name=i.name, short=i.short, city=i.city, kind=i.kind, size=i.size,
                                 area=i.area, stages=list(i.stages), nearby=list(i.nearby)))
        s.flush()
        for st in world.students.values():
            s.add(_student_row(st, False))
        s.flush()
        for pair in world.blocks.pairs:
            a, b = sorted(pair)
            s.add(db.Block(blocker_id=a, blocked_id=b))
        by_week: dict[int, list] = {}
        for e in hist.exposures:
            by_week.setdefault(e["week"], []).append(e)
        for w in range(1, weeks + 1):
            at = week_start(w).replace(tzinfo=timezone.utc)
            rows = by_week.get(w, [])
            batch = db.Batch(method="global", slots=2, n_pairs=len(rows), total_score=sum(e["edge_score"] for e in rows),
                             summary={"policy": "history_learning (best + something different)"},
                             simulated_week=w, created_at=at)
            s.add(batch)
            s.flush()
            for e in rows:
                s.add(_intro_row(e, batch.id, at))
        for w, confirmed in hist.checkins:
            at = week_start(w).replace(tzinfo=timezone.utc)
            for uid, fields in confirmed.items():
                for f, v in fields.items():
                    s.add(db.CheckinField(student_id=uid, field=f, value=v, source="history", confirmed=True,
                                          created_at=at, expires_at=at + timedelta(days=7)))
        for w, u, v, liked, prompt_id in hist.browse:
            s.add(db.BrowseEvent(student_id=u, candidate_id=v, action="like" if liked else "skip", simulated_week=w,
                                 prompt_id=prompt_id,
                                 created_at=week_start(w).replace(tzinfo=timezone.utc)))
        for a in hist.answers:
            s.add(db.QuestionEvent(domain="dating", subject_id=a["user"], question_id=a["question_id"], kind="answered",
                                   answer=a["answer"], simulated=True,
                                   created_at=week_start(a["week"]).replace(tzinfo=timezone.utc)))
        s.flush()
        _add_intro_events(s)
        # current check-ins for the simulated population (expire in 7 days)
        from .dating.simulate import WeekResult
        wr = WeekResult()
        for uid in sorted(world.students):
            st = world.checkin(uid, weeks + 1, now, wr)
            if st is None:
                continue
            for f, fv in st.expiring.items():
                s.add(db.CheckinField(student_id=uid, field=f, value=fv.value, source=fv.source, confirmed=True,
                                      created_at=now, expires_at=now + timedelta(days=7)))
        seed_personas(s, now)
    print(f"Seeded {len(INSTITUTIONS)} institutions, {len(world.students)} simulated students, "
          f"{len(personas())} demo personas, {len(hist.exposures)} simulated introductions, "
          f"{len(hist.browse)} browse signals.")


def _intro_row(e: dict, batch_id: int, at: datetime) -> db.Introduction:
    return db.Introduction(
        batch_id=batch_id, user_a=e["a"], user_b=e["b"], policy=e["policy"], mode=e["mode"], edge_score=e["edge_score"],
        slot="something_different" if e.get("slot") == "second" and e.get("novel") else "best",
        plan={"key": e["plan"], "p_accept": e["p_plan"]} if e["plan"] else None,
        x_interest=e["x_interest"], x_profile=e["x_profile"], x_plan=e["x_plan"],
        response_a=e["response_a"], response_b=e["response_b"], viewed_a=e["viewed_a"], viewed_b=e["viewed_b"],
        met_a=e.get("met"), met_b=e.get("met"), again_a=e.get("again_a"), again_b=e.get("again_b"),
        mutual=e["mutual"], plan_accepted=e["plan_accepted"], replan=e["replan"], simulated_week=e["week"],
        created_at=at, closes_at=at + timedelta(hours=72),
    )


def _add_intro_events(s) -> None:
    for i in s.scalars(select(db.Introduction)).all():
        for uid, viewed, resp in ((i.user_a, i.viewed_a, i.response_a), (i.user_b, i.viewed_b, i.response_b)):
            if viewed:
                s.add(db.IntroEvent(introduction_id=i.id, student_id=uid, kind="view", created_at=i.created_at))
            kind = {"yes": "yes", "pass": "pass"}.get(resp, "timeout")
            s.add(db.IntroEvent(introduction_id=i.id, student_id=uid, kind=kind, created_at=i.created_at))
        if i.plan and i.mutual:
            key = i.plan["key"]
            if i.plan_accepted:
                for uid in (i.user_a, i.user_b):
                    s.add(db.IntroEvent(introduction_id=i.id, student_id=uid, kind="plan_accept",
                                        payload={"plan": key}, created_at=i.created_at))
            elif i.replan:
                s.add(db.IntroEvent(introduction_id=i.id, student_id=i.replan["by"], kind="plan_change_request",
                                    payload={"rejected": key, "new_plan": i.replan["plan"]}, created_at=i.created_at))
            if i.met_a is not None:
                plan_key = (i.replan or {}).get("plan") or key
                for uid, again in ((i.user_a, i.again_a), (i.user_b, i.again_b)):
                    s.add(db.IntroEvent(introduction_id=i.id, student_id=uid, kind="met",
                                        payload={"met": i.met_a, "again": again, "plan": plan_key}, created_at=i.created_at))


def exposures_from_db(s) -> list[dict]:
    """Rebuild training rows from stored snapshots. Only closed introductions count."""
    now = datetime.now(timezone.utc)
    rows = []
    for i in s.scalars(select(db.Introduction).where(db.Introduction.closes_at <= now)).all():
        week = i.simulated_week or ((i.created_at - BASE.replace(tzinfo=timezone.utc)).days // 7 + 1)
        rows.append({
            "domain": "dating", "week": week, "x_interest": i.x_interest, "x_profile": i.x_profile,
            "x_plan": i.x_plan, "plan": (i.plan or {}).get("key"), "both_viewed": i.viewed_a and i.viewed_b,
            "mutual": bool(i.mutual), "plan_accepted": i.plan_accepted, "replan": i.replan,
        })
    return rows


def cmd_train(args) -> None:
    with db.SessionLocal() as s, s.begin():
        rows = exposures_from_db(s)
        print(f"Training on {len(rows)} closed introductions (features snapshotted at recommendation time)")
        models = experiment.train_models(rows, args.cutoff)
        s.execute(db.ModelRecord.__table__.update().where(db.ModelRecord.domain == "dating").values(active=False))
        from .core.embeddings import TasteModel
        sig = [(r.student_id, r.candidate_id, int(r.action == "like")) for r in s.scalars(select(db.BrowseEvent)).all()]
        now = datetime.now(timezone.utc)
        for i in s.scalars(select(db.Introduction).where(db.Introduction.closes_at <= now)).all():
            for u, v, resp in ((i.user_a, i.user_b, i.response_a), (i.user_b, i.user_a, i.response_b)):
                if resp in ("yes", "pass"):
                    sig.append((u, v, int(resp == "yes")))
        for i in s.scalars(select(db.Introduction).where(db.Introduction.met_a.is_(True))).all():
            for u, v, again in ((i.user_a, i.user_b, i.again_a), (i.user_b, i.user_a, i.again_b)):
                if again:
                    sig.extend([(u, v, int(again == "yes"))] * 2)  # "we met" counts double
        taste = TasteModel().fit(sig)
        s.execute(delete(db.TasteLive))  # the refit now includes every live signal
        s.add(db.ModelRecord(domain="dating", role="taste", name="taste_vectors", params=taste.to_json(),
                             metrics={"signals": len(sig), "people": len(taste.index), "dim": taste.dim}))
        print(f"  taste_vectors                {len(sig)} like/skip/yes/pass signals, {len(taste.index)} people")
        for role, m in models.items():
            s.add(db.ModelRecord(domain="dating", role=role, name=m.name, params=m.to_json(), metrics=m.metrics))
            h, r = m.metrics["holdout_logistic"], m.metrics["holdout_rules_baseline"]
            print(f"  {m.name:28s} train n={m.metrics['train_n']:5d}  holdout n={h['n']:4d}  "
                  f"AUC {h.get('auc')} (rules {r.get('auc')})  log loss {h.get('log_loss')} (rules {r.get('log_loss')})")


def cmd_evaluate(args) -> None:
    from .dating.repository import active_scorer
    with db.SessionLocal() as s:
        sc = active_scorer(s)
    models = None
    if hasattr(sc.interest_model, "coef"):
        models = {"interest": sc.interest_model, "plan": sc.plan_model, "profile": sc.profile_model}
        print("Using the active models from the registry")
    rep = experiment.full_report(args.seed, models=models, scale=args.scale)
    rep.pop("_history")
    rep.pop("_models")
    os.makedirs("reports", exist_ok=True)
    with open("reports/evaluation.json", "w") as fh:
        json.dump(rep, fh, indent=2, default=str)
    with db.SessionLocal() as s, s.begin():
        s.add(db.EvalReport(domain="dating", seed=args.seed, simulated=True, report=json.loads(json.dumps(rep, default=str))))
    print(rep["label"])
    for k, m in rep["arms"].items():
        print(f"  {k:28s} n={m['assigned_introductions']:5d}  mutual/100 {m['mutual_yes_per_100']['per_100']:5}  "
              f"plans/100 {m['accepted_plans_per_100']['per_100']:5}  view {m['view_rate']['per_100']}%  "
              f"coverage {m['eligible_user_coverage']['per_100']}%")
    print(f"wrote reports/evaluation.json ({rep['runtime_seconds']}s)")


def cmd_methods() -> None:
    """Compare model families on accuracy, allocation on matchmaking, then deploy the winners."""
    from .dating import methods
    from .dating.repository import active_scorer
    from .dating.scoring import INTEREST_FEATURES, INTEREST_RULES, PLAN_FEATURES, PLAN_RULES
    from .dating.simulate import make_engine
    print("Comparing prediction models, allocation methods and reading the RL results ...")
    with db.SessionLocal() as s:
        rows = exposures_from_db(s)
        sc = active_scorer(s)
    cut = experiment.TRAIN_CUTOFF_WEEK
    irows, prows = experiment.interest_rows(rows), experiment.plan_rows(rows)
    pred = {
        "mutual interest": methods.compare_predictors("interest", INTEREST_FEATURES, INTEREST_RULES,
                                                      [r for r in irows if r["_week"] < cut], [r for r in irows if r["_week"] >= cut]),
        "plan acceptance": methods.compare_predictors("plan", PLAN_FEATURES, PLAN_RULES,
                                                      [r for r in prows if r["_week"] < cut], [r for r in prows if r["_week"] >= cut]),
    }
    world = World(SEED, 1.0)
    eng = make_engine(world, sc)
    alloc = methods.compare_allocation(world, eng)
    def load(path):
        return json.load(open(path)) if os.path.exists(path) else None
    learning, policy = load("reports/learning.json"), load("reports/policy.json")
    recs = methods.recommend(pred, alloc, policy, learning)
    # deploy the accuracy winners (refit on all rows so the live model uses every closed introduction)
    deployed = {}
    with db.SessionLocal() as s, s.begin():
        for task, role, feats, rws in (("mutual interest", "interest", INTEREST_FEATURES, irows),
                                       ("plan acceptance", "plan", PLAN_FEATURES, prows)):
            choice = next(r["choice"] for r in recs if r["outcome"] == f"Accuracy: {task}")
            deployed[task] = choice
            if choice in ("gradient boosting", "neural network"):
                X = np.array([[float(r.get(f, 0.0)) for f in feats] for r in rws])
                est = methods._fit_sklearn("gradient_boosting" if choice == "gradient boosting" else "neural_net",
                                           X, [int(r["_y"]) for r in rws])
                from .core.models import SklearnModel
                m = SklearnModel(f"{role}_{choice.replace(' ', '_')}", feats, est, pred[task]["results"][choice])
                s.execute(db.ModelRecord.__table__.update().where(db.ModelRecord.domain == "dating",
                                                                 db.ModelRecord.role == role).values(active=False))
                s.add(db.ModelRecord(domain="dating", role=role, name=m.name, params=m.to_json(), metrics=m.metrics))
    for b in pred.values():
        b.pop("_models")
    rep = {"label": "SIMULATED: fictional students. The comparison shows which method wins under the simulator's assumptions; a pilot decides for real students.",
           "prediction": pred, "allocation": alloc, "recommendations": recs, "deployed": deployed,
           "policy_deployed": (policy or {}).get("deployed_policy")}
    with open("reports/methods.json", "w") as fh:
        json.dump(rep, fh, indent=1, default=str)
    with db.SessionLocal() as s, s.begin():
        s.add(db.EvalReport(domain="dating_methods", seed=SEED, simulated=True, report=json.loads(json.dumps(rep, default=str))))
    print(rep["label"])
    for r in recs:
        print(f"  {r['outcome']:45s} -> {r['choice']}\n      {r['why']}")
    print("wrote reports/methods.json")


def main() -> None:
    p = argparse.ArgumentParser(prog="intros")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("seed"); a.add_argument("--seed", type=int, default=SEED); a.add_argument("--scale", type=float, default=experiment.DEFAULT_SCALE)
    a = sub.add_parser("train"); a.add_argument("--cutoff", type=int, default=experiment.TRAIN_CUTOFF_WEEK)
    a = sub.add_parser("evaluate"); a.add_argument("--seed", type=int, default=SEED); a.add_argument("--scale", type=float, default=experiment.DEFAULT_SCALE)
    a = sub.add_parser("learning"); a.add_argument("--seed", type=int, default=SEED); a.add_argument("--weeks", type=int, default=16)
    a = sub.add_parser("policy"); a.add_argument("--seed", type=int, default=SEED); a.add_argument("--weeks", type=int, default=12)
    sub.add_parser("methods")
    sub.add_parser("benchmark")
    sub.add_parser("scenarios")
    sub.add_parser("reset-demo")
    args = p.parse_args()
    if args.cmd == "seed":
        cmd_seed(args)
    elif args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "evaluate":
        cmd_evaluate(args)
    elif args.cmd == "learning":
        from .dating.learning_sim import learning_report
        print("Simulating 16 weeks of learning from a cold start (4 arms, about 2 minutes) ...")
        rep = learning_report(args.seed, weeks=args.weeks)
        os.makedirs("reports", exist_ok=True)
        with open("reports/learning.json", "w") as fh:
            json.dump(rep, fh, indent=1, default=str)
        with db.SessionLocal() as s, s.begin():
            s.add(db.EvalReport(domain="dating_learning", seed=args.seed, simulated=True,
                                report=json.loads(json.dumps(rep, default=str))))
        print(rep["label"])
        for k, m in rep["arms"].items():
            print(f"  {k:18s} mutual/100 {m['mutual_per_100']['per_100']:5}  regret {m['total_regret_best_slot']:7}  "
                  f"questions {m['questions_per_checkin_first4']}->{m['questions_per_checkin_last4']}  "
                  f"novel mutual {m['novel_mutual_matches']}  habit error {m['habit_error_last_week']}")
        print(f"wrote reports/learning.json ({rep['runtime_seconds']}s)")
    elif args.cmd == "policy":
        from .dating.policy_sim import policy_report
        print("Logging random actions, learning Q offline, then evaluating 5 policies (about 4 minutes) ...")
        rep = policy_report(args.seed, weeks=args.weeks)
        tab = rep.pop("_tabular")
        models = rep.pop("_models")
        from .dating.policy_sim import FAMILIES
        from .core.rl import ConstantPolicy
        from .dating.policy_sim import ACTIONS
        fixed_name = "fixed: never ask, next-best 2nd"
        models[fixed_name] = ConstantPolicy(ACTIONS.index((False, "best")))
        learned = {k: v for k, v in rep["evaluation"].items() if k in FAMILIES or k == fixed_name}
        # pick the best family by mean return, but only if it is also never worse than current rules on any population
        base = rep["evaluation"]["current rules"]["per_population_return"]
        safe = {k: v for k, v in learned.items() if all(a >= b for a, b in zip(v["per_population_return"], base))}
        pool = safe or learned
        winner = max(pool, key=lambda k: pool[k]["return_per_student"])
        fam = FAMILIES[winner][0] if winner in FAMILIES else "fixed rule (no learning)"
        rep["deployed_policy"] = {"name": winner, "family": fam,
                                  "rule": "highest mean return among learned policies and the fixed rule, counting only those that beat current rules on every unseen population"
                                          if safe else "highest mean return (no learned policy beat current rules on every population)"}
        import base64, pickle
        uses_state = winner not in FAMILIES or FAMILIES[winner][2].__name__ == "state_policy"
        os.makedirs("reports", exist_ok=True)
        with open("reports/policy.json", "w") as fh:
            json.dump(rep, fh, indent=1, default=str)
        with db.SessionLocal() as s, s.begin():
            s.execute(db.ModelRecord.__table__.update().where(db.ModelRecord.domain == "dating",
                                                             db.ModelRecord.role == "policy").values(active=False))
            s.add(db.ModelRecord(domain="dating", role="policy", name=winner,
                                 params={"kind": "pickle_policy", "uses_state": uses_state,
                                         "pickle": base64.b64encode(pickle.dumps(models[winner])).decode(),
                                         "tabular": tab.to_json()},
                                 metrics={"family": fam, "return_per_student": rep["evaluation"][winner]["return_per_student"]}))
            s.add(db.EvalReport(domain="dating_policy", seed=args.seed, simulated=True,
                                report=json.loads(json.dumps(rep, default=str))))
        print(rep["label"])
        for k, m in rep["evaluation"].items():
            print(f"  {k:38s} return/student {m['return_per_student']:6}  dates/100 sw {m['dates_per_100_student_weeks']['per_100']:5}  "
                  f"questions {m['questions_per_checkin']:5}  active at end {m['still_active_at_end']['per_100']}%")
        print(f"wrote reports/policy.json ({rep['runtime_seconds']}s)")
    elif args.cmd == "methods":
        cmd_methods()
    elif args.cmd == "benchmark":
        print(json.dumps(benchmark(), indent=2))
    elif args.cmd == "scenarios":
        from .dating.personas import scenario_checks
        for c in scenario_checks():
            print(("PASS " if c["passed"] else "FAIL ") + c["scenario"])
    elif args.cmd == "reset-demo":
        with db.SessionLocal() as s, s.begin():
            seed_personas(s, datetime.now(timezone.utc))
        print("Demo personas reset")


if __name__ == "__main__":
    main()
