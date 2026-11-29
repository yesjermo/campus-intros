"""Load database rows into the in-memory Engine, and write results back."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import db
from ..core.embeddings import TasteModel
from ..core.habits import HabitModel
from ..core.models import model_from_json
from .domain import plan_from_key
from .learning import new_habits, observe_fields, observe_plan
from ..core.preferences import FieldValue, PreferenceState
from .domain import Blocks, Student
from .recommender import Engine
from .scoring import Scorer


def to_student(r: db.Student) -> Student:
    return Student(
        id=r.id, name=r.name, age=r.age, institution_id=r.institution_id, stage=r.academic_stage,
        gender=r.gender, interested_in=frozenset(r.interested_in), age_min=r.age_min, age_max=r.age_max,
        discovery_scope=r.discovery_scope, preferred_stages=frozenset(r.preferred_stages or []),
        stage_dealbreaker=r.stage_dealbreaker, interests=frozenset(r.interests or []), home_area=r.home_area,
        plans_opt_in=r.plans_opt_in, share_fields=frozenset(r.share_fields or []),
        verified_student=r.verified_student, paused=r.paused,
        prompts=tuple(r.prompts or ()), about=dict(r.about or {}), prefs=dict(r.prefs or {}),
    )


def active_scorer(s: Session) -> Scorer:
    rows = s.scalars(select(db.ModelRecord).where(db.ModelRecord.domain == "dating", db.ModelRecord.active)).all()
    sc = Scorer()
    for r in rows:
        if r.role == "taste":
            sc.taste = TasteModel.from_json(r.params)
            _overlay_live_taste(s, sc.taste)
            continue
        if r.role not in ("interest", "plan", "profile"):
            continue  # e.g. the weekly policy (tabular Q), loaded by its own endpoint
        m = model_from_json(r.params)
        if r.role == "interest":
            sc.interest_model = m
        elif r.role == "plan":
            sc.plan_model = m
        elif r.role == "profile":
            sc.profile_model = m
    return sc


def _overlay_live_taste(s: Session, taste: TasteModel) -> None:
    """Apply per-person vectors updated in real time since the last refit."""
    import numpy as np
    for row in s.scalars(select(db.TasteLive)).all():
        if row.student_id not in taste.index:
            taste.index[row.student_id] = len(taste.index)
            taste.vibe = np.vstack([taste.vibe, np.zeros((1, taste.dim))])
            taste.pickiness = np.append(taste.pickiness, 0.0)
            taste.appeal = np.append(taste.appeal, 0.0)
        i = taste.index[row.student_id]
        taste.vibe[i] = np.array(row.vibe)
        taste.pickiness[i] = row.pickiness
        taste.counts[row.student_id] = taste.counts.get(row.student_id, 0) + row.signals


def live_taste_update(s: Session, u: int, v: int, liked: int, weight: float = 1.0) -> float | None:
    """Real-time taste update after one like/skip/yes/pass, persisted immediately."""
    sc = active_scorer(s)
    if sc.taste is None:
        return None
    logit = sc.taste.online_update(u, v, liked, weight=weight)
    i = sc.taste.index[u]
    row = s.get(db.TasteLive, u)
    if row is None:
        row = db.TasteLive(student_id=u, vibe=[], pickiness=0.0, signals=0)
        s.add(row)
    row.vibe = [round(float(x), 5) for x in sc.taste.vibe[i]]
    row.pickiness = float(sc.taste.pickiness[i])
    row.signals = (row.signals or 0) + 1
    row.updated_at = datetime.now(timezone.utc)
    return logit


def load_states(s: Session, now: datetime, ids=None) -> dict[int, PreferenceState]:
    q = select(db.CheckinField).where(db.CheckinField.confirmed, ~db.CheckinField.superseded,
                                      db.CheckinField.expires_at > now)
    if ids is not None:
        q = q.where(db.CheckinField.student_id.in_(list(ids)))
    fields: dict[int, dict] = defaultdict(dict)
    for r in s.scalars(q.order_by(db.CheckinField.created_at)).all():
        fields[r.student_id][r.field] = FieldValue(r.value, r.confirmed, r.source, r.created_at, r.expires_at)
    return {uid: PreferenceState(now, f) for uid, f in fields.items()}


def load_habits(s: Session, ids=None) -> dict[int, HabitModel]:
    """Rebuild every person's habit beliefs from stored in-app behaviour,
    honouring resets and the person's own corrections."""
    stud = {r.id: r for r in s.scalars(select(db.Student) if ids is None else
                                         select(db.Student).where(db.Student.id.in_(list(ids)))).all()}
    habits: dict[int, HabitModel] = {}

    def h(uid):
        if uid not in habits:
            habits[uid] = new_habits()
        return habits[uid]

    def fresh(uid, at):
        r = stud.get(uid)
        return r is not None and (r.habits_reset_at is None or at > r.habits_reset_at)

    q = select(db.CheckinField).where(db.CheckinField.confirmed)
    if ids is not None:
        q = q.where(db.CheckinField.student_id.in_(list(ids)))
    for r in s.scalars(q.order_by(db.CheckinField.created_at)).all():
        if fresh(r.student_id, r.created_at):
            observe_fields(h(r.student_id), {r.field: r.value}, r.created_at, r.source)
    q = select(db.IntroEvent, db.Introduction).join(db.Introduction, db.Introduction.id == db.IntroEvent.introduction_id) \
        .where(db.IntroEvent.kind.in_(["plan_accept", "plan_decline", "plan_change_request"]))
    if ids is not None:
        q = q.where(db.IntroEvent.student_id.in_(list(ids)))
    for ev, intro in s.execute(q.order_by(db.IntroEvent.created_at)).all():
        if not fresh(ev.student_id, ev.created_at):
            continue
        key = (ev.payload or {}).get("plan") or (ev.payload or {}).get("rejected")
        if not key:
            continue
        plan = plan_from_key(key)
        if ev.kind == "plan_accept":
            observe_plan(h(ev.student_id), plan, True, ev.created_at)
        elif ev.kind == "plan_change_request":
            observe_plan(h(ev.student_id), plan, False, ev.created_at, (ev.payload or {}).get("avoid_window"))
        else:
            observe_plan(h(ev.student_id), plan, False, ev.created_at)
    # prompt likes: a like lands on one prompt; a skip weakly lowers the shown topics
    from .learning import observe_met, observe_prompt_like
    from .profile import prompt_topics
    q = select(db.BrowseEvent)
    if ids is not None:
        q = q.where(db.BrowseEvent.student_id.in_(list(ids)))
    browse = s.scalars(q.order_by(db.BrowseEvent.created_at)).all()
    cand_ids = {b.candidate_id for b in browse}
    cand_prompts = {r.id: r.prompts or [] for r in s.scalars(select(db.Student).where(db.Student.id.in_(cand_ids))).all()} if cand_ids else {}
    for b in browse:
        if not fresh(b.student_id, b.created_at):
            continue
        ps = cand_prompts.get(b.candidate_id, [])
        liked = next((p["topics"] for p in ps if p.get("prompt_id") == b.prompt_id), []) if b.prompt_id else []
        observe_prompt_like(h(b.student_id), liked, prompt_topics(ps), b.created_at, b.action == "like")
    # "We met"
    q = select(db.IntroEvent).where(db.IntroEvent.kind == "met")
    if ids is not None:
        q = q.where(db.IntroEvent.student_id.in_(list(ids)))
    for ev in s.scalars(q.order_by(db.IntroEvent.created_at)).all():
        p = ev.payload or {}
        if fresh(ev.student_id, ev.created_at) and p.get("plan"):
            observe_met(h(ev.student_id), plan_from_key(p["plan"]), bool(p.get("met")), p.get("again"), ev.created_at)
    for uid, r in stud.items():
        for item in (r.habit_overrides or {}).values():
            h(uid).override(item["dim"], item["key"], float(item["value"]), datetime.fromisoformat(item["at"]))
    return habits


def load_engine(s: Session, now: datetime | None = None) -> Engine:
    now = now or datetime.now(timezone.utc)
    students = {r.id: to_student(r) for r in s.scalars(select(db.Student)).all()}
    blocks = Blocks()
    for b in s.scalars(select(db.Block)).all():
        blocks.add(b.blocker_id, b.blocked_id)
    past = {frozenset((a, b)) for a, b in s.execute(select(db.Introduction.user_a, db.Introduction.user_b)).all()}
    counts: dict[str, Counter] = defaultdict(Counter)
    for qid, ans in s.execute(select(db.QuestionEvent.question_id, db.QuestionEvent.answer).where(
            db.QuestionEvent.domain == "dating", db.QuestionEvent.kind == "answered")).all():
        counts[qid][ans] += 1
    history: dict[int, list[int]] = defaultdict(list)
    for a, b in s.execute(select(db.Introduction.user_a, db.Introduction.user_b)).all():
        history[a].append(b)
        history[b].append(a)
    return Engine(students=students, states=load_states(s, now), blocks=blocks, scorer=active_scorer(s),
                  past_pairs=past, answer_counts={k: dict(v) for k, v in counts.items()}, now=now,
                  habits=load_habits(s), history=dict(history))
