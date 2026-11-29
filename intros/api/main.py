"""FastAPI app. The mobile demo (/app) and the dashboard (/dashboard) both call
these same endpoints."""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import Integer, cast, func, select
from sqlalchemy.orm import Session

from .. import db
from ..config import settings
from ..core.matching import allocate, benchmark
from ..core.transcription import TranscriptionUnavailable, transcribe_bytes
from ..dating.domain import (
    ACTIVITIES, AREAS, BUDGET_LABEL, INST_BY_ID, SCOPES, SHAREABLE, STAGES, WINDOWS, plan_from_key,
)
from ..dating.eligibility import check_pair
from ..dating.extraction import extract
from ..dating.questions import ALL_QUESTIONS, CHECKIN, FOLLOWUPS
from ..dating.repository import load_engine
from ..dating.scoring import interest_features, plan_features

app = FastAPI(title="Campus Intros API", version="0.1.0",
              description="Recommendation engine for student introductions. All institutions and people are fictional.")
WEB = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "web"))
REPORTS = os.path.abspath(os.path.join(WEB, "..", "reports"))


_engine_cache = {"version": 0, "built_for": -1, "at": 0.0, "engine": None}


@app.middleware("http")
async def _invalidate_on_write(request, call_next):
    response = await call_next(request)
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        _engine_cache["version"] += 1  # any write may change what the engine would load
    return response


def cached_engine(s: Session):
    """Read-only endpoints share one loaded engine until a write happens or a
    minute passes (check-ins expire with time). Writers keep calling load_engine."""
    import time as _time
    c = _engine_cache
    if c["engine"] is None or c["built_for"] != c["version"] or _time.time() - c["at"] > 60:
        c["engine"], c["built_for"], c["at"] = load_engine(s), c["version"], _time.time()
    return c["engine"]


def session():
    with db.SessionLocal() as s:
        yield s


def now() -> datetime:
    return datetime.now(timezone.utc)


def _student(s: Session, sid: int) -> db.Student:
    r = s.get(db.Student, sid)
    if not r:
        raise HTTPException(404, "student not found")
    return r


# ---------------------------------------------------------------- reference data
@app.get("/api/health")
def health(s: Session = Depends(session)):
    return {"ok": True, "students": s.scalar(select(func.count()).select_from(db.Student))}


def _q(q):
    return {"id": q.id, "text": q.text, "target": q.target, "field": q.field,
            "answers": [{"key": a.key, "label": a.label} for a in q.answers]}


@app.get("/api/vocab")
def vocab():
    return {
        "activities": {k: v["label"] for k, v in ACTIVITIES.items()},
        "windows": WINDOWS, "budgets": BUDGET_LABEL, "stages": STAGES, "scopes": SCOPES,
        "areas": {k: {"name": a.name, "city": a.city} for k, a in AREAS.items()}, "shareable": SHAREABLE,
        "checkin_questions": [_q(q) for q in CHECKIN],
    }


@app.get("/api/institutions")
def institutions(s: Session = Depends(session)):
    rows = s.scalars(select(db.Institution)).all()
    counts = dict(s.execute(select(db.Student.institution_id, func.count()).group_by(db.Student.institution_id)).all())
    return [{"id": r.id, "name": r.name, "short": r.short, "city": r.city, "kind": r.kind, "size": r.size,
             "stages": r.stages, "nearby": r.nearby, "students": counts.get(r.id, 0)} for r in rows]


def _profile(r: db.Student, with_settings: bool = True) -> dict:
    inst = INST_BY_ID[r.institution_id]
    out = {"id": r.id, "name": r.name, "age": r.age, "school": inst.short, "school_name": inst.name, "city": inst.city,
           "academic_stage": r.academic_stage, "stage_label": STAGES[r.academic_stage], "interests": r.interests,
           "prompts": r.prompts or [], "about": _about_view(r.about or {})}
    if with_settings:
        out.update({"gender": r.gender, "interested_in": r.interested_in, "settings": {
            "discovery_scope": r.discovery_scope, "preferred_stages": r.preferred_stages,
            "stage_dealbreaker": r.stage_dealbreaker, "plans_opt_in": r.plans_opt_in,
            "share_fields": r.share_fields, "age_min": r.age_min, "age_max": r.age_max, "paused": r.paused},
            "about_raw": r.about or {}, "prefs": r.prefs or {}})
    return out


def _starter(s: Session, viewer: int, other) -> str:
    from ..dating.profile import conversation_starter
    me = s.get(db.Student, viewer)
    return conversation_starter(me.prompts or [], other.prompts or [], other.name)


def _about_view(about: dict) -> list[str]:
    from ..dating.profile import DRINKING, PREF_FIELDS
    out = [PREF_FIELDS[k][v] for k, v in about.items() if k in PREF_FIELDS and v in PREF_FIELDS[k]]
    if about.get("drinking") in DRINKING:
        out.append(DRINKING[about["drinking"]])
    if about.get("ethnicity"):
        out.append(about["ethnicity"])
    return out


@app.get("/api/students")
def students(demo: bool = True, s: Session = Depends(session)):
    q = select(db.Student).order_by(db.Student.id)
    if demo:
        q = q.where(db.Student.is_demo)
    return [_profile(r) for r in s.scalars(q.limit(200)).all()]


@app.get("/api/students/{sid}")
def student(sid: int, s: Session = Depends(session)):
    r = _student(s, sid)
    t = now()
    fields = s.scalars(select(db.CheckinField).where(db.CheckinField.student_id == sid, ~db.CheckinField.superseded)
                       .order_by(db.CheckinField.created_at)).all()
    active = {f.field: {"value": f.value, "source": f.source, "expires_at": f.expires_at} for f in fields if f.expires_at > t}
    expired = {f.field: {"value": f.value, "expired_at": f.expires_at} for f in fields
               if f.expires_at <= t and f.field not in active}
    blocks = s.scalars(select(db.Block.blocked_id).where(db.Block.blocker_id == sid)).all()
    return {**_profile(r), "checkin": {"active": active, "expired": expired}, "blocked": blocks,
            "followup_used": _followup_used(s, sid)}


class SettingsIn(BaseModel):
    discovery_scope: Literal["own_campus", "nearby", "citywide"] | None = None
    preferred_stages: list[str] | None = None
    stage_dealbreaker: bool | None = None
    plans_opt_in: bool | None = None
    share_fields: list[str] | None = None
    age_min: int | None = Field(None, ge=18)
    age_max: int | None = Field(None, ge=18)
    paused: bool | None = None


@app.patch("/api/students/{sid}/settings")
def update_settings(sid: int, body: SettingsIn, s: Session = Depends(session)):
    r = _student(s, sid)
    for k, v in body.model_dump(exclude_none=True).items():
        if k == "preferred_stages" and any(x not in STAGES for x in v):
            raise HTTPException(422, "unknown academic stage")
        if k == "share_fields" and any(x not in SHAREABLE for x in v):
            raise HTTPException(422, "unknown shareable field")
        setattr(r, k, v)
    s.commit()
    return _profile(r)


# ---------------------------------------------------------------- check-ins
class ExtractIn(BaseModel):
    question_id: str = "checkin_fun"
    text: str = Field(..., max_length=500)


@app.post("/api/students/{sid}/checkin/extract")
def checkin_extract(sid: int, body: ExtractIn, s: Session = Depends(session)):
    """Proposes fields from free text. Nothing is saved; the client shows an
    editable review card and calls /confirm with what the user keeps."""
    r = _student(s, sid)
    ex = extract(body.text, INST_BY_ID[r.institution_id].city)
    return {**ex.as_dict(), "saved": False}


@app.post("/api/students/{sid}/checkin/voice")
async def checkin_voice(sid: int, audio: UploadFile = File(...), question_id: str = Form("checkin_fun"),
                        s: Session = Depends(session)):
    r = _student(s, sid)
    data = await audio.read()
    if len(data) > 5_000_000:
        raise HTTPException(413, "recording too long")
    try:
        res = transcribe_bytes(data, os.path.splitext(audio.filename or "a.webm")[1] or ".webm")
    except TranscriptionUnavailable as e:
        raise HTTPException(503, {"error": str(e), "fallback": "typed"})
    t = db.Transcript(student_id=sid, question_id=question_id, text=res.text, adapter=res.adapter,
                      status="needs_review", audio_deleted=res.audio_deleted)
    s.add(t)
    s.commit()
    ex = extract(res.text, INST_BY_ID[r.institution_id].city)
    return {"transcript_id": t.id, "transcript": res.text, "adapter": res.adapter, "audio_deleted": res.audio_deleted,
            "proposed": ex.as_dict(), "note": "Review and edit the transcript before saving."}


class ConfirmIn(BaseModel):
    question_id: str
    fields: dict[str, Any]
    source: Literal["tap", "text", "voice"] = "tap"
    transcript_id: int | None = None
    transcript_text: str | None = None


def _validate_fields(fields: dict) -> dict:
    out = {}
    for k, v in fields.items():
        if v in (None, "", [], {}):
            continue  # left unset
        if k == "activity":
            if not isinstance(v, list) or any(a not in ACTIVITIES for a in v):
                raise HTTPException(422, "activity must be a list of known activities")
            out[k] = v[:2]
        elif k == "availability":
            if not isinstance(v, dict) or any(w not in WINDOWS or not isinstance(b, bool) for w, b in v.items()):
                raise HTTPException(422, "availability must map windows to true/false")
            out[k] = v
        elif k == "budget":
            if v not in BUDGET_LABEL:
                raise HTTPException(422, "unknown budget")
            out[k] = v
        elif k == "pace":
            if v not in ("chat_first", "plan_first"):
                raise HTTPException(422, "unknown pace")
            out[k] = v
        elif k == "area":
            if v not in ("near_campus", "anywhere") and v not in AREAS:
                raise HTTPException(422, "unknown area")
            out[k] = v
        else:
            raise HTTPException(422, f"unknown field {k}")
    return out


def _save_fields(s: Session, sid: int, fields: dict, source: str, qid: str) -> None:
    t = now()
    for k, v in fields.items():
        prev = s.scalars(select(db.CheckinField).where(db.CheckinField.student_id == sid, db.CheckinField.field == k,
                                                        ~db.CheckinField.superseded)).all()
        if k == "availability":  # merge windows with any still-active availability
            for p in prev:
                if p.expires_at > t:
                    v = {**p.value, **v}
        for p in prev:
            p.superseded = True
        s.add(db.CheckinField(student_id=sid, field=k, value=v, source=source, confirmed=True, question_id=qid,
                              created_at=t, expires_at=t + timedelta(days=settings.checkin_ttl_days)))


def _tap_key(qid: str, fields: dict) -> str:
    if qid == "checkin_fun" and fields.get("activity"):
        return fields["activity"][0]
    if qid == "checkin_pace":
        return fields.get("pace", "skip")
    return "tap"


@app.post("/api/students/{sid}/checkin/confirm")
def checkin_confirm(sid: int, body: ConfirmIn, s: Session = Depends(session)):
    _student(s, sid)
    fields = _validate_fields(body.fields)
    if body.transcript_id:
        tr = s.get(db.Transcript, body.transcript_id)
        if tr and tr.student_id == sid:
            tr.status = "confirmed"
            if body.transcript_text is not None:
                tr.text = body.transcript_text
    if body.question_id == "checkin_fun":  # a new check-in resets the follow-up budget
        s.add(db.QuestionEvent(domain="dating", subject_id=sid, question_id="checkin_fun", kind="checkin_started"))
        s.flush()
    _save_fields(s, sid, fields, body.source, body.question_id)
    s.add(db.QuestionEvent(domain="dating", subject_id=sid, question_id=body.question_id, kind="answered",
                           answer="free_text" if body.source != "tap" else _tap_key(body.question_id, fields)))
    s.commit()
    return {"saved": fields, "expires_in_days": settings.checkin_ttl_days}


@app.post("/api/students/{sid}/checkin/skip")
def checkin_skip(sid: int, question_id: str, s: Session = Depends(session)):
    _student(s, sid)
    if question_id == "checkin_fun":
        s.add(db.QuestionEvent(domain="dating", subject_id=sid, question_id="checkin_fun", kind="checkin_started"))
        s.flush()
    s.add(db.QuestionEvent(domain="dating", subject_id=sid, question_id=question_id, kind="answered", answer="skip"))
    s.commit()
    return {"skipped": question_id, "note": "Skipped fields stay unset; nothing is guessed."}


# ---------------------------------------------------------------- follow-up (EVOI)
def _followup_used(s: Session, sid: int) -> bool:
    last_checkin = s.scalar(select(func.max(db.QuestionEvent.created_at)).where(
        db.QuestionEvent.subject_id == sid, db.QuestionEvent.kind == "checkin_started"))
    q = select(func.count()).select_from(db.QuestionEvent).where(
        db.QuestionEvent.subject_id == sid, db.QuestionEvent.domain == "dating",
        db.QuestionEvent.question_id.in_([q.id for q in FOLLOWUPS]), db.QuestionEvent.kind == "answered")
    if last_checkin:
        q = q.where(db.QuestionEvent.created_at >= last_checkin)
    return (s.scalar(q) or 0) >= settings.max_followups


@app.get("/api/students/{sid}/next-question")
def next_question(sid: int, dry_run: bool = False, s: Session = Depends(session)):
    _student(s, sid)
    e = cached_engine(s)
    d = e.next_question(sid)
    out = d.as_dict()
    if _followup_used(s, sid):
        out.update({"ask": None, "ask_text": None, "reason": "follow-up budget used: at most one per check-in"})
    out["question"] = _q(ALL_QUESTIONS[out["ask"]]) if out["ask"] else None
    out["settings"] = {"question_cost": e.question_cost, "min_gain": e.min_gain, "top_k_candidates": e.top_k}
    if not dry_run:
        s.add(db.QuestionEvent(domain="dating", subject_id=sid, question_id=out["ask"] or "none",
                               kind="asked" if out["ask"] else "skipped_low_value",
                               value=d.breakdown[0].value if d.breakdown else None, breakdown=out["breakdown"][:8]))
        s.commit()
    return out


class FollowupIn(BaseModel):
    question_id: str
    answer: str


@app.post("/api/students/{sid}/followup")
def followup(sid: int, body: FollowupIn, s: Session = Depends(session)):
    _student(s, sid)
    q = ALL_QUESTIONS.get(body.question_id)
    if not q or q not in FOLLOWUPS:
        raise HTTPException(404, "unknown follow-up")
    if _followup_used(s, sid):
        raise HTTPException(409, "follow-up budget used: at most one per check-in")
    try:
        upd = q.answer(body.answer).updates
    except KeyError:
        raise HTTPException(422, "unknown answer")
    before = load_engine(s).recommend(sid)
    if upd:
        _save_fields(s, sid, _validate_fields(dict(upd)), "followup", q.id)
    s.add(db.QuestionEvent(domain="dating", subject_id=sid, question_id=q.id, kind="answered", answer=body.answer))
    s.commit()
    after = load_engine(s).recommend(sid)
    return {"answer": body.answer, "applied": upd, "before": before, "after": after,
            "changed": _key(before) != _key(after)}


def _key(intro):
    return (intro or {}).get("candidate_id"), ((intro or {}).get("plan") or {}).get("key")


# ---------------------------------------------------------------- introductions
@app.get("/api/students/{sid}/recommendation")
def recommendation(sid: int, s: Session = Depends(session)):
    """Preview of the best introduction right now (not persisted)."""
    _student(s, sid)
    e = cached_engine(s)
    return {"introduction": e.recommend(sid), "eligible_candidates": len(e.eligible_ids(sid))}


def _intro_view(s: Session, i: db.Introduction, viewer: int) -> dict:
    other = s.get(db.Student, i.user_b if viewer == i.user_a else i.user_a)
    events = s.scalars(select(db.IntroEvent).where(db.IntroEvent.introduction_id == i.id).order_by(db.IntroEvent.id)).all()
    return {"id": i.id, "slot": i.slot, "novelty": i.novelty, "mode": i.mode, "p_mutual": i.edge_score,
            "plan": i.plan, "explanation": i.explanation,
            "candidate": _profile(other, with_settings=False), "closes_at": i.closes_at,
            "responses": {"a": i.response_a, "b": i.response_b}, "mutual": i.mutual, "plan_accepted": i.plan_accepted,
            "replan": i.replan, "viewer_is": "a" if viewer == i.user_a else "b",
            "starter": _starter(s, viewer, other) if i.mutual else None,
            "other_id": other.id,
            "events": [{"student_id": ev.student_id, "kind": ev.kind, "payload": ev.payload} for ev in events]}


def _persist(s: Session, e, a_id: int, b_id: int, rec: dict, batch_id: int | None, policy: str,
             slot: str = "best") -> db.Introduction:
    a, b = e.students[a_id], e.students[b_id]
    ca, cb = e.confirmed(a_id), e.confirmed(b_id)
    plan = rec.get("plan")
    t = now()
    row = db.Introduction(
        batch_id=batch_id, user_a=a_id, user_b=b_id, policy=policy, mode=rec["mode"], edge_score=rec["p_mutual"],
        plan=plan, explanation=rec["explanation"], x_interest=e.scorer.features(a, b, ca, cb), slot=slot,
        novelty={"reasons": rec.get("novelty_reasons"), "why": rec.get("why_different"),
                 "p_sampled": rec.get("p_sampled")} if slot != "best" else None,
        x_profile=interest_features(a, b, ca, cb, profile_only=True),
        x_plan=plan_features(a, b, ca, cb, plan_from_key(plan["key"])) if plan else None,
        created_at=t, closes_at=t + timedelta(hours=72))
    s.add(row)
    s.commit()
    return row


@app.post("/api/students/{sid}/introductions")
def create_introduction(sid: int, slot: Literal["best", "different"] = "best", s: Session = Depends(session)):
    """Create an introduction now. slot=best is the most likely mutual match;
    slot=different is 'Something different': a novel introduction chosen by
    Thompson sampling among candidates whose predicted interest clears a floor."""
    _student(s, sid)
    e = load_engine(s)
    if slot == "best":
        rec = e.recommend(sid)
    else:
        import random
        rec = e.something_different(sid, rng=random.Random())
    if not rec:
        reason = "no eligible candidates right now" if slot == "best" else \
            "nothing different enough that we'd still expect you to like this week"
        return {"introduction": None, "reason": reason}
    row = _persist(s, e, sid, rec["candidate_id"], rec, None, "on_demand",
                   "best" if slot == "best" else "something_different")
    return {"introduction": _intro_view(s, row, sid)}


# ---------------------------------------------------------------- profile: prompts and stated values
@app.get("/api/prompts")
def prompt_bank():
    from ..dating.profile import DRINKING, FAMILY, POLITICS, PROMPTS, RELIGION, TOPICS
    return {"prompts": PROMPTS, "topics": list(TOPICS), "religion": RELIGION, "politics": POLITICS, "family": FAMILY,
            "drinking": DRINKING,
            "policy": "All fields optional and self-described. Religion, politics and family plans can be preferences "
                      "(dealbreaker only if you say so). Ethnicity can be shown but is never used for matching."}


class ProfileIn(BaseModel):
    about: dict | None = None
    prefs: dict | None = None
    prompts: list[dict] | None = None  # [{prompt_id, text, voice}]


@app.put("/api/students/{sid}/profile")
def update_profile(sid: int, body: ProfileIn, s: Session = Depends(session)):
    from ..dating.profile import make_prompt, validate_about, validate_prefs
    r = _student(s, sid)
    try:
        if body.about is not None:
            r.about = validate_about(body.about)
        if body.prefs is not None:
            r.prefs = validate_prefs(body.prefs)
        if body.prompts is not None:
            if len(body.prompts) > 3:
                raise ValueError("at most 3 prompts")
            r.prompts = [make_prompt(p["prompt_id"], p.get("text", ""), bool(p.get("voice"))) for p in body.prompts
                         if (p.get("text") or "").strip()]
    except (ValueError, KeyError) as e:
        raise HTTPException(422, str(e))
    s.commit()
    return _profile(r)


@app.post("/api/students/{sid}/prompts/{prompt_id}/voice")
async def prompt_voice(sid: int, prompt_id: str, audio: UploadFile = File(...), s: Session = Depends(session)):
    """Voice answer to a profile prompt: transcribed, returned for review, NOT saved.
    Topics come from the words only; nothing is inferred from the voice itself."""
    from ..dating.profile import PROMPTS, extract_topics
    _student(s, sid)
    if prompt_id not in PROMPTS:
        raise HTTPException(404, "unknown prompt")
    data = await audio.read()
    if len(data) > 5_000_000:
        raise HTTPException(413, "recording too long")
    try:
        res = transcribe_bytes(data, os.path.splitext(audio.filename or "a.webm")[1] or ".webm",
                               hint="A long walk on the trail, then dumplings and a board game night")
    except TranscriptionUnavailable as e:
        raise HTTPException(503, {"error": str(e), "fallback": "typed"})
    return {"prompt_id": prompt_id, "question": PROMPTS[prompt_id], "transcript": res.text, "adapter": res.adapter,
            "audio_deleted": res.audio_deleted, "topics": extract_topics(res.text),
            "note": "Review and edit, then save with PUT /profile. Only the words are used."}


# ---------------------------------------------------------------- "We met"
class MetIn(BaseModel):
    student_id: int
    met: bool
    see_again: Literal["yes", "maybe", "no"] | None = None


@app.post("/api/introductions/{iid}/met")
def we_met(iid: int, body: MetIn, s: Session = Depends(session)):
    """After an accepted plan: did you meet, and would you see them again? The
    strongest signal the engine gets: it trains taste (counted double) and habits."""
    i = s.get(db.Introduction, iid)
    if not i or body.student_id not in (i.user_a, i.user_b):
        raise HTTPException(404, "introduction not found for this student")
    if not i.plan or not i.plan_accepted:
        raise HTTPException(409, "ask this only after both people accepted a plan")
    side = "a" if body.student_id == i.user_a else "b"
    setattr(i, f"met_{side}", body.met)
    setattr(i, f"again_{side}", body.see_again if body.met else None)
    s.add(db.IntroEvent(introduction_id=iid, student_id=body.student_id, kind="met",
                        payload={"met": body.met, "again": body.see_again, "plan": i.plan["key"]}))
    if body.met and body.see_again:
        from ..dating.repository import live_taste_update
        other = i.user_b if side == "a" else i.user_a
        live_taste_update(s, body.student_id, other, int(body.see_again == "yes"), weight=2.0)
    s.commit()
    return _intro_view(s, i, body.student_id)


# ---------------------------------------------------------------- daily "Most Compatible"
@app.get("/api/students/{sid}/most-compatible")
def most_compatible(sid: int, s: Session = Depends(session)):
    """One pick per day from a single global matching on predicted MUTUAL interest
    across the student's city, so the pick is likely to pick them back.
    Computed once per day for everyone, then cached."""
    from ..dating.recommender import most_compatible_picks
    me = _student(s, sid)
    day = now().date().isoformat()
    row = s.scalar(select(db.DailyPick).where(db.DailyPick.day == day, db.DailyPick.student_id == sid))
    if row is None:
        e = load_engine(s)
        city = INST_BY_ID[me.institution_id].city
        pool = [u for u, st in e.students.items() if st.city == city and not st.paused]
        picks = most_compatible_picks(e, pool)
        for u, (v, w) in picks.items():
            if not s.scalar(select(db.DailyPick.id).where(db.DailyPick.day == day, db.DailyPick.student_id == u)):
                s.add(db.DailyPick(day=day, student_id=u, candidate_id=v, score=w))
        s.commit()
        row = s.scalar(select(db.DailyPick).where(db.DailyPick.day == day, db.DailyPick.student_id == sid))
    if row is None:
        return {"pick": None, "reason": "no one is a strong enough mutual fit today"}
    if row.introduction_id is None:
        e = load_engine(s)
        rec = e.introduction(sid, row.candidate_id)
        rec["explanation"] = ["Picked from both of your preferences: we think they're likely to pick you back."] + rec["explanation"]
        intro = _persist(s, e, sid, row.candidate_id, rec, None, "most_compatible", "most_compatible")
        row.introduction_id = intro.id
        s.commit()
    return {"pick": _intro_view(s, s.get(db.Introduction, row.introduction_id), sid), "day": day,
            "method": "global maximum-weight matching on predicted mutual interest, once per day"}


# ---------------------------------------------------------------- learned beliefs
def _beliefs(s: Session, sid: int) -> dict:
    from ..dating.repository import load_habits, active_scorer
    from ..dating.learning import new_habits
    h = load_habits(s, [sid]).get(sid) or new_habits()
    sc = active_scorer(s)
    taste = sc.taste
    windows = {}
    for w, label in WINDOWS.items():
        b = h.belief("window", w)
        lo, hi = b.interval()
        windows[w] = {"label": label, "p": round(b.mean, 3), "lo": round(lo, 3), "hi": round(hi, 3), "evidence": round(b.n, 2)}
    acts = {}
    for a, meta in ACTIVITIES.items():
        b = h.belief("activity", a)
        lo, hi = b.interval()
        acts[a] = {"label": meta["label"], "p": round(b.mean, 3), "lo": round(lo, 3), "hi": round(hi, 3), "evidence": round(b.n, 2)}
    from ..dating.profile import TOPICS
    topics = {}
    for t in TOPICS:
        b = h.belief("topic", t)
        lo, hi = b.interval()
        topics[t] = {"label": t.capitalize(), "p": round(b.mean, 3), "lo": round(lo, 3), "hi": round(hi, 3), "evidence": round(b.n, 2)}
    d = h.cat("budget")
    r = s.get(db.Student, sid)
    return {
        "windows": windows, "activities": acts, "topics": topics,
        "budget": {k: {"label": BUDGET_LABEL[k], "p": round(v, 3)} for k, v in d.probs().items()},
        "budget_evidence": round(d.n, 2),
        "taste": {"has_history": bool(taste and taste.has(sid)), "signals": (taste.counts.get(sid, 0) if taste else 0),
                  "note": "Learned from your likes, skips, yeses and passes. Refreshed when models retrain."},
        "log": list(reversed(h.log[-15:])),
        "overrides": r.habit_overrides or {}, "reset_at": r.habits_reset_at,
        "sources": "Only actions inside this app: check-ins, follow-ups, plan responses, prompt likes and skips, and 'We met'.",
    }


@app.get("/api/students/{sid}/beliefs")
def beliefs(sid: int, s: Session = Depends(session)):
    _student(s, sid)
    return _beliefs(s, sid)


class OverrideIn(BaseModel):
    dim: Literal["window", "activity", "topic"]
    key: str
    value: float | None = Field(None, ge=0, le=1)  # None removes the correction


@app.post("/api/students/{sid}/beliefs/override")
def belief_override(sid: int, body: OverrideIn, s: Session = Depends(session)):
    r = _student(s, sid)
    from ..dating.profile import TOPICS
    if (body.dim == "window" and body.key not in WINDOWS) or (body.dim == "activity" and body.key not in ACTIVITIES) \
            or (body.dim == "topic" and body.key not in TOPICS):
        raise HTTPException(422, "unknown key")
    o = dict(r.habit_overrides or {})
    k = f"{body.dim}:{body.key}"
    if body.value is None:
        o.pop(k, None)
    else:
        o[k] = {"dim": body.dim, "key": body.key, "value": body.value, "at": now().isoformat()}
    r.habit_overrides = o
    s.commit()
    return _beliefs(s, sid)


@app.post("/api/students/{sid}/beliefs/reset")
def belief_reset(sid: int, s: Session = Depends(session)):
    """Forget learned habits (confirmed check-ins this week still count)."""
    r = _student(s, sid)
    r.habits_reset_at = now()
    r.habit_overrides = {}
    s.commit()
    return _beliefs(s, sid)


# ---------------------------------------------------------------- browse deck
@app.get("/api/students/{sid}/browse")
def browse(sid: int, n: int = 4, s: Session = Depends(session)):
    """A few quick like/skip cards. Chosen by Thompson draws, so people the
    model is unsure about get shown, which is how taste is learned."""
    import random
    _student(s, sid)
    e = cached_engine(s)
    seen = set(s.scalars(select(db.BrowseEvent.candidate_id).where(db.BrowseEvent.student_id == sid)).all())
    a, ca, rng = e.students[sid], e.confirmed(sid), random.Random()
    cands = [j for j in e.eligible_ids(sid) if j not in seen]
    scored = sorted(cands, key=lambda j: -e.scorer.interest_draw(a, e.students[j], ca, e.confirmed(j), rng))[:n]
    return [{**_profile(s.get(db.Student, j), with_settings=False)} for j in scored]


class BrowseIn(BaseModel):
    candidate_id: int
    action: Literal["like", "skip"]
    prompt_id: str | None = None  # the specific prompt the like landed on


@app.post("/api/students/{sid}/browse")
def browse_action(sid: int, body: BrowseIn, s: Session = Depends(session)):
    _student(s, sid)
    _student(s, body.candidate_id)
    from ..dating.repository import live_taste_update
    s.add(db.BrowseEvent(student_id=sid, candidate_id=body.candidate_id, action=body.action,
                         prompt_id=body.prompt_id if body.action == "like" else None))
    logit = live_taste_update(s, sid, body.candidate_id, int(body.action == "like"))
    s.commit()
    n = s.scalar(select(func.count()).select_from(db.BrowseEvent).where(db.BrowseEvent.student_id == sid))
    return {"recorded": body.action, "prompt_id": body.prompt_id, "your_signals": n,
            "taste_updated_now": logit is not None,
            "note": "Your taste profile updated immediately; the full model refits on the next training run."}


@app.get("/api/students/{sid}/introductions")
def list_introductions(sid: int, s: Session = Depends(session)):
    rows = s.scalars(select(db.Introduction).where((db.Introduction.user_a == sid) | (db.Introduction.user_b == sid),
                                                   db.Introduction.simulated_week.is_(None))
                     .order_by(db.Introduction.id.desc()).limit(10)).all()
    return [_intro_view(s, r, sid) for r in rows]


class RespondIn(BaseModel):
    student_id: int
    action: Literal["view", "yes", "pass", "yes_different_plan"]
    avoid_window: str | None = None
    note: str | None = Field(None, max_length=200)


@app.post("/api/introductions/{iid}/respond")
def respond(iid: int, body: RespondIn, s: Session = Depends(session)):
    i = s.get(db.Introduction, iid)
    if not i or body.student_id not in (i.user_a, i.user_b):
        raise HTTPException(404, "introduction not found for this student")
    side = "a" if body.student_id == i.user_a else "b"
    setattr(i, f"viewed_{side}", True)
    if body.action == "view":
        s.add(db.IntroEvent(introduction_id=iid, student_id=body.student_id, kind="view"))
    elif body.action == "pass":
        setattr(i, f"response_{side}", "pass")
        from ..dating.repository import live_taste_update
        live_taste_update(s, body.student_id, i.user_b if side == "a" else i.user_a, 0)
        s.add(db.IntroEvent(introduction_id=iid, student_id=body.student_id, kind="pass"))
    else:
        # Interest in the PERSON is recorded either way ...
        setattr(i, f"response_{side}", "yes")
        from ..dating.repository import live_taste_update
        live_taste_update(s, body.student_id, i.user_b if side == "a" else i.user_a, 1)
        s.add(db.IntroEvent(introduction_id=iid, student_id=body.student_id, kind="yes"))
        if body.action == "yes_different_plan" and i.plan:
            # ... and feedback about the PLAN is recorded separately
            avoid = body.avoid_window if body.avoid_window in WINDOWS else None
            e = load_engine(s)
            rejected = [i.plan["key"]] + [p["key"] for p in ((i.replan or {}).get("history") or [])]
            new = e.replan(i.user_a, i.user_b, rejected, avoid)
            s.add(db.IntroEvent(introduction_id=iid, student_id=body.student_id, kind="plan_change_request",
                                payload={"rejected": i.plan["key"], "avoid_window": avoid, "note": body.note,
                                         "new_plan": new and new["key"]}))
            if new:
                hist = ((i.replan or {}).get("history") or []) + [i.plan]
                i.replan = {"by": body.student_id, "history": hist, "plan": new}
                i.plan = new
                a, b = e.students[i.user_a], e.students[i.user_b]
                i.explanation = e.explanation(a, b, plan_from_key(new["key"]))
    if i.response_a and i.response_b:
        i.mutual = i.response_a == "yes" and i.response_b == "yes"
    s.commit()
    return _intro_view(s, i, body.student_id)


class PlanIn(BaseModel):
    student_id: int
    action: Literal["accept", "decline"]


@app.post("/api/introductions/{iid}/plan")
def plan_response(iid: int, body: PlanIn, s: Session = Depends(session)):
    i = s.get(db.Introduction, iid)
    if not i or body.student_id not in (i.user_a, i.user_b) or not i.plan:
        raise HTTPException(404, "no plan on this introduction for this student")
    s.add(db.IntroEvent(introduction_id=iid, student_id=body.student_id, kind=f"plan_{body.action}",
                        payload={"plan": i.plan["key"]}))
    s.flush()
    evs = s.scalars(select(db.IntroEvent).where(db.IntroEvent.introduction_id == iid,
                                                db.IntroEvent.kind.in_(["plan_accept", "plan_decline"]))).all()
    latest = {}
    for ev in evs:
        if (ev.payload or {}).get("plan") == i.plan["key"]:
            latest[ev.student_id] = ev.kind
    if latest.get(i.user_a) == "plan_accept" and latest.get(i.user_b) == "plan_accept":
        i.plan_accepted = True
    elif "plan_decline" in latest.values():
        i.plan_accepted = False
    s.commit()
    return _intro_view(s, i, body.student_id)


class BlockIn(BaseModel):
    blocked_id: int


@app.post("/api/students/{sid}/blocks")
def block(sid: int, body: BlockIn, s: Session = Depends(session)):
    _student(s, sid)
    _student(s, body.blocked_id)
    if not s.scalar(select(db.Block).where(db.Block.blocker_id == sid, db.Block.blocked_id == body.blocked_id)):
        s.add(db.Block(blocker_id=sid, blocked_id=body.blocked_id))
        s.commit()
    return {"blocked": body.blocked_id, "note": "You will not be introduced to each other again, in either direction."}


@app.get("/api/pairs/{a}/{b}")
def pair_check(a: int, b: int, s: Session = Depends(session)):
    e = cached_engine(s)
    if a not in e.students or b not in e.students:
        raise HTTPException(404, "student not found")
    ok, why = check_pair(e.students[a], e.students[b], e.blocks)
    return {"eligible": ok, "reason": why, "p_mutual": round(e.edge_score(a, b), 4) if ok else None}


# ---------------------------------------------------------------- batches
class BatchIn(BaseModel):
    method: Literal["global", "greedy", "ilp"] = "global"
    slots: int = Field(1, ge=1, le=3)
    city: str | None = "Bay Area"
    persist: bool = False


@app.post("/api/batches")
def run_batch(body: BatchIn, s: Session = Depends(session)):
    """Allocate introductions for everyone with an active check-in, and report
    greedy and global totals on the same edges for comparison."""
    e = load_engine(s)
    pool = [uid for uid in e.states if e.states[uid].confirmed() and
            (body.city is None or e.students[uid].city == body.city)]
    edges = e.edges(pool)
    res = allocate(body.method, edges, body.slots, settings.min_edge_score)
    from ..core.matching import blocking_pairs
    allocs = {m: allocate(m, edges, body.slots, settings.min_edge_score) for m in ("greedy", "global")}
    compare = {m: round(a.total, 3) for m, a in allocs.items()}
    stability = {m: blocking_pairs(edges, a) for m, a in allocs.items()}
    nodes_with_edge = {n for a, b, _ in edges for n in (a, b)}
    matched = {n for a, b, _ in res.pairs for n in (a, b)}
    summary = {"method": body.method, "slots": body.slots, "pool": len(pool), "edges": len(edges),
               "users_with_an_edge": len(nodes_with_edge), "matched_users": len(matched),
               "coverage": round(len(matched) / max(1, len(nodes_with_edge)), 3), "pairs": len(res.pairs),
               "total_score": round(res.total, 3), "same_edges_totals": compare,
               "blocking_pairs": stability,
               "label": "Totals are sums of predicted mutual-interest probabilities (optimization scores)."}
    if body.persist:
        b = db.Batch(method=body.method, slots=body.slots, n_pairs=len(res.pairs), total_score=res.total, summary=summary)
        s.add(b)
        s.commit()
        for a_id, b_id, _ in res.pairs:
            _persist(s, e, a_id, b_id, e.introduction(a_id, b_id), b.id, f"batch_{body.method}")
        summary["batch_id"] = b.id
    summary["top_pairs"] = [{"a": e.students[a].name, "b": e.students[b].name, "score": round(w, 3),
                             "cross_campus": e.students[a].institution_id != e.students[b].institution_id}
                            for a, b, w in res.pairs[:10]]
    return summary


# ---------------------------------------------------------------- evaluation
@app.get("/api/eval/report")
def eval_report(s: Session = Depends(session)):
    r = s.scalars(select(db.EvalReport).where(db.EvalReport.domain == "dating")
                  .order_by(db.EvalReport.id.desc()).limit(1)).first()
    if r:
        return {**r.report, "created_at": r.created_at}
    path = os.path.join(REPORTS, "evaluation.json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    raise HTTPException(404, "no evaluation yet: run `python -m intros.cli evaluate`")


@app.get("/api/eval/learning")
def eval_learning(s: Session = Depends(session)):
    r = s.scalars(select(db.EvalReport).where(db.EvalReport.domain == "dating_learning")
                  .order_by(db.EvalReport.id.desc()).limit(1)).first()
    if r:
        return r.report
    path = os.path.join(REPORTS, "learning.json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    raise HTTPException(404, "no learning report yet: run `python -m intros.cli learning`")


@app.get("/api/eval/policy")
def eval_policy(s: Session = Depends(session)):
    r = s.scalars(select(db.EvalReport).where(db.EvalReport.domain == "dating_policy")
                  .order_by(db.EvalReport.id.desc()).limit(1)).first()
    if r:
        return r.report
    path = os.path.join(REPORTS, "policy.json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    raise HTTPException(404, "no policy report yet: run `python -m intros.cli policy`")


@app.get("/api/students/{sid}/policy")
def student_policy(sid: int, s: Session = Depends(session)):
    """What the learned weekly policy (tabular Q) would do for this student now,
    from the same five state features it was trained on."""
    from ..core.rl import TabularQ
    from ..dating.policy_sim import ACTIONS, LABELS, StudentDyn, features_for, state_name
    _student(s, sid)
    rec = s.scalars(select(db.ModelRecord).where(db.ModelRecord.domain == "dating", db.ModelRecord.role == "policy",
                                                 db.ModelRecord.active)).first()
    if rec is None:
        raise HTTPException(404, "no learned policy yet: run `python -m intros.cli policy`")
    params = rec.params
    if params.get("kind") == "pickle_policy":
        import base64, pickle
        model = pickle.loads(base64.b64decode(params["pickle"]))
        tab = TabularQ.from_json(params["tabular"])
        decide = (lambda st_, x_: model.act(st_)) if params.get("uses_state") else (lambda st_, x_: model.act(x_))
    else:
        tab = TabularQ.from_json(params)
        decide = lambda st_, x_: tab.act(st_)
    e = cached_engine(s)
    t = now()
    dyn = StudentDyn()
    # questions answered in each of the last 3 weeks
    qs = s.scalars(select(db.QuestionEvent.created_at).where(
        db.QuestionEvent.subject_id == sid, db.QuestionEvent.kind == "answered",
        db.QuestionEvent.question_id.in_([q.id for q in FOLLOWUPS]),
        db.QuestionEvent.created_at >= t - timedelta(days=21))).all()
    for k in range(3):
        dyn.recent_q.append(sum(1 for c in qs if t - timedelta(days=7 * (3 - k)) <= c < t - timedelta(days=7 * (2 - k))))
    intros = s.scalars(select(db.Introduction).where((db.Introduction.user_a == sid) | (db.Introduction.user_b == sid))
                       .order_by(db.Introduction.created_at.desc()).limit(12)).all()
    last_mutual = next((i.created_at for i in intros if i.mutual), None)
    dyn.weeks_since_mutual = 6 if last_mutual is None else min(6, (t - last_mutual).days // 7)
    streak = 0
    for i in intros:
        if i.mutual:
            break
        streak += 1
    dyn.pass_streak = min(streak, 3)
    st, x = features_for(e, dyn, sid)
    a = decide(st, x)
    ask, slot = ACTIONS[a]
    q = tab.Q.get(st)
    return {"state": state_name(st), "features": dict(zip(["schedule_evidence", "taste_signals", "weeks_since_mutual",
                                                           "pass_streak", "recent_questions"], [round(v, 3) for v in x])),
            "action": LABELS[a], "ask_followup": ask, "second_slot": slot,
            "q_values": {LABELS[i]: round(float(v), 3) for i, v in enumerate(q)} if q is not None else None,
            "visits": int(tab.visits(st).sum()), "policy": rec.name, "family": (rec.metrics or {}).get("family"),
            "note": "Learned in simulation (offline, from randomly logged actions). Simulated evidence only."}


@app.get("/api/eval/methods")
def eval_methods(s: Session = Depends(session)):
    r = s.scalars(select(db.EvalReport).where(db.EvalReport.domain == "dating_methods")
                  .order_by(db.EvalReport.id.desc()).limit(1)).first()
    if r:
        return r.report
    raise HTTPException(404, "no methods report yet: run `python -m intros.cli methods`")


@app.get("/api/eval/benchmark")
def eval_benchmark():
    return benchmark()


@app.get("/api/eval/scenarios")
def eval_scenarios(s: Session = Depends(session)):
    from ..dating.personas import scenario_checks
    from ..dating.repository import active_scorer
    return scenario_checks(active_scorer(s))


@app.get("/api/models")
def models(s: Session = Depends(session)):
    return [{"role": r.role, "name": r.name, "active": r.active, "created_at": r.created_at, "metrics": r.metrics,
             "coefficients": dict(zip(r.params.get("features", []), [round(c, 3) for c in r.params.get("coef", [])]))}
            for r in s.scalars(select(db.ModelRecord).where(db.ModelRecord.domain == "dating")
                               .order_by(db.ModelRecord.id.desc())).all()]


@app.get("/api/metrics/live")
def live_metrics(s: Session = Depends(session)):
    """Counts in the demo database, simulated history kept apart from live demo clicks."""
    out = {}
    for label, cond in (("simulated_history", db.Introduction.simulated_week.is_not(None)),
                        ("live_demo", db.Introduction.simulated_week.is_(None))):
        n, mutual, plans = s.execute(select(func.count(), func.sum(cast(db.Introduction.mutual, Integer)),
                                            func.sum(cast(db.Introduction.plan_accepted, Integer))).where(cond)).one()
        out[label] = {"introductions": n, "mutual": mutual or 0, "plans_accepted": plans or 0}
    qe = s.execute(select(db.QuestionEvent.question_id, db.QuestionEvent.kind, func.count())
                   .where(db.QuestionEvent.simulated.is_(False))
                   .group_by(db.QuestionEvent.question_id, db.QuestionEvent.kind)).all()
    out["live_question_events"] = [{"question_id": q, "kind": k, "n": n} for q, k, n in qe]
    return out


@app.post("/api/demo/reset")
def demo_reset(s: Session = Depends(session)):
    from ..cli import seed_personas
    seed_personas(s, now())
    s.commit()
    return {"reset": True}


# ---------------------------------------------------------------- static UI
app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.get("/")
def root():
    return RedirectResponse("/app")


@app.get("/app")
def mobile_app():
    return FileResponse(os.path.join(WEB, "app.html"))


@app.get("/lab")
def lab():
    return FileResponse(os.path.join(WEB, "lab.html"))


@app.get("/dashboard")
def dashboard():
    return FileResponse(os.path.join(WEB, "dashboard.html"))
