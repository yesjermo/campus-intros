"""PostgreSQL schema (SQLAlchemy 2.0). Migrations live in migrations/ (Alembic).

Dating tables are prefixed `dating_`; the shared engine tables (`question_events`,
`model_registry`, `eval_reports`) carry a `domain` column so a future feed gets
its own rows and models and never trains on dating data.
"""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    JSON, Boolean, CheckConstraint, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint,
    create_engine,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from .config import settings

J = JSON().with_variant(JSONB(), "postgresql")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Institution(Base):
    __tablename__ = "dating_institutions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    short: Mapped[str] = mapped_column(String(40))
    city: Mapped[str] = mapped_column(String(60))
    kind: Mapped[str] = mapped_column(String(60))
    size: Mapped[str] = mapped_column(String(10))
    area: Mapped[str] = mapped_column(String(40))
    stages: Mapped[list] = mapped_column(J)
    nearby: Mapped[list] = mapped_column(J)


class Student(Base):
    __tablename__ = "dating_students"
    __table_args__ = (CheckConstraint("age >= 18", name="adult_only"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(80))
    age: Mapped[int] = mapped_column(Integer)
    institution_id: Mapped[int] = mapped_column(ForeignKey("dating_institutions.id"), index=True)
    academic_stage: Mapped[str] = mapped_column(String(30))  # stored separately from age
    gender: Mapped[str] = mapped_column(String(20))
    interested_in: Mapped[list] = mapped_column(J)
    age_min: Mapped[int] = mapped_column(Integer, default=18)
    age_max: Mapped[int] = mapped_column(Integer, default=99)
    discovery_scope: Mapped[str] = mapped_column(String(20), default="own_campus")
    preferred_stages: Mapped[list] = mapped_column(J, default=list)
    stage_dealbreaker: Mapped[bool] = mapped_column(Boolean, default=False)
    interests: Mapped[list] = mapped_column(J, default=list)
    home_area: Mapped[str] = mapped_column(String(40))
    plans_opt_in: Mapped[bool] = mapped_column(Boolean, default=True)
    share_fields: Mapped[list] = mapped_column(J, default=list)
    verified_student: Mapped[bool] = mapped_column(Boolean, default=True)
    paused: Mapped[bool] = mapped_column(Boolean, default=False)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    # profile prompts and self-described values (all optional; never inferred)
    prompts: Mapped[object] = mapped_column(J, default=list, server_default="[]")
    about: Mapped[object] = mapped_column(J, default=dict, server_default="{}")
    prefs: Mapped[object] = mapped_column(J, default=dict, server_default="{}")
    # learned habits: the student can correct them or wipe them
    habit_overrides: Mapped[object] = mapped_column(J, default=dict, server_default="{}")
    habits_reset_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class BrowseEvent(Base):
    """Quick like/skip cards. One-sided signals that teach taste vectors."""
    __tablename__ = "dating_browse_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("dating_students.id"), index=True)
    candidate_id: Mapped[int] = mapped_column(ForeignKey("dating_students.id"), index=True)
    action: Mapped[str] = mapped_column(String(10))  # like | skip
    prompt_id: Mapped[str | None] = mapped_column(String(30), nullable=True)  # the prompt a like landed on
    simulated_week: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class Block(Base):
    __tablename__ = "dating_blocks"
    __table_args__ = (UniqueConstraint("blocker_id", "blocked_id"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    blocker_id: Mapped[int] = mapped_column(ForeignKey("dating_students.id"), index=True)
    blocked_id: Mapped[int] = mapped_column(ForeignKey("dating_students.id"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class CheckinField(Base):
    """Expiring answers. Permanent preferences live on dating_students."""
    __tablename__ = "dating_checkin_fields"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("dating_students.id"), index=True)
    field: Mapped[str] = mapped_column(String(30))
    value: Mapped[object] = mapped_column(J)
    source: Mapped[str] = mapped_column(String(20))  # tap | text | voice | followup
    confirmed: Mapped[bool] = mapped_column(Boolean, default=True)
    question_id: Mapped[str | None] = mapped_column(String(40), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    superseded: Mapped[bool] = mapped_column(Boolean, default=False)


class Transcript(Base):
    __tablename__ = "dating_transcripts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("dating_students.id"), index=True)
    question_id: Mapped[str] = mapped_column(String(40))
    text: Mapped[str] = mapped_column(Text)
    adapter: Mapped[str] = mapped_column(String(30))
    status: Mapped[str] = mapped_column(String(20), default="needs_review")  # needs_review | confirmed | discarded
    audio_deleted: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class QuestionEvent(Base):
    __tablename__ = "question_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    domain: Mapped[str] = mapped_column(String(20), index=True)
    subject_id: Mapped[int] = mapped_column(Integer, index=True)
    question_id: Mapped[str] = mapped_column(String(40), index=True)
    kind: Mapped[str] = mapped_column(String(20))  # asked | answered | skipped_low_value
    answer: Mapped[str | None] = mapped_column(String(40), nullable=True)
    value: Mapped[float | None] = mapped_column(Float, nullable=True)
    breakdown: Mapped[object | None] = mapped_column(J, nullable=True)
    simulated: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class Batch(Base):
    __tablename__ = "dating_batches"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    method: Mapped[str] = mapped_column(String(20))
    slots: Mapped[int] = mapped_column(Integer, default=1)
    n_pairs: Mapped[int] = mapped_column(Integer)
    total_score: Mapped[float] = mapped_column(Float)
    summary: Mapped[object] = mapped_column(J)
    simulated_week: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Introduction(Base):
    __tablename__ = "dating_introductions"
    __table_args__ = (UniqueConstraint("batch_id", "user_a", "user_b", name="one_intro_per_pair_per_batch"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    batch_id: Mapped[int | None] = mapped_column(ForeignKey("dating_batches.id"), nullable=True, index=True)
    user_a: Mapped[int] = mapped_column(ForeignKey("dating_students.id"), index=True)
    user_b: Mapped[int] = mapped_column(ForeignKey("dating_students.id"), index=True)
    policy: Mapped[str] = mapped_column(String(40))
    slot: Mapped[str] = mapped_column(String(30), default="best", server_default="best")  # best | something_different
    novelty: Mapped[object | None] = mapped_column(J, nullable=True)
    mode: Mapped[str] = mapped_column(String(20))  # chat_first | plan_first
    edge_score: Mapped[float] = mapped_column(Float)
    plan: Mapped[object | None] = mapped_column(J, nullable=True)
    explanation: Mapped[object | None] = mapped_column(J, nullable=True)
    # feature snapshots taken at recommendation time (training uses only these)
    x_interest: Mapped[object] = mapped_column(J)
    x_profile: Mapped[object] = mapped_column(J)
    x_plan: Mapped[object | None] = mapped_column(J, nullable=True)
    # outcomes, filled in as events arrive
    response_a: Mapped[str | None] = mapped_column(String(30), nullable=True)
    response_b: Mapped[str | None] = mapped_column(String(30), nullable=True)
    viewed_a: Mapped[bool] = mapped_column(Boolean, default=False)
    viewed_b: Mapped[bool] = mapped_column(Boolean, default=False)
    mutual: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    plan_accepted: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    replan: Mapped[object | None] = mapped_column(J, nullable=True)
    # "We met" feedback after an accepted plan
    met_a: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    met_b: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    again_a: Mapped[str | None] = mapped_column(String(10), nullable=True)  # yes | maybe | no
    again_b: Mapped[str | None] = mapped_column(String(10), nullable=True)
    simulated_week: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    closes_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class IntroEvent(Base):
    __tablename__ = "dating_intro_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    introduction_id: Mapped[int] = mapped_column(ForeignKey("dating_introductions.id"), index=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("dating_students.id"))
    kind: Mapped[str] = mapped_column(String(30))  # view | yes | pass | timeout | plan_accept | plan_decline | plan_change_request
    payload: Mapped[object | None] = mapped_column(J, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class TasteLive(Base):
    """Per-person taste vector updated after every like/skip/yes/pass, between
    nightly refits. Cleared when `train` refits the taste model on all signals."""
    __tablename__ = "dating_taste_live"
    student_id: Mapped[int] = mapped_column(ForeignKey("dating_students.id"), primary_key=True)
    vibe: Mapped[object] = mapped_column(J)
    pickiness: Mapped[float] = mapped_column(Float)
    signals: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class DailyPick(Base):
    """One 'Most Compatible' pick per student per day, from one global matching."""
    __tablename__ = "dating_daily_picks"
    __table_args__ = (UniqueConstraint("day", "student_id"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    day: Mapped[str] = mapped_column(String(10), index=True)  # YYYY-MM-DD
    student_id: Mapped[int] = mapped_column(ForeignKey("dating_students.id"), index=True)
    candidate_id: Mapped[int] = mapped_column(ForeignKey("dating_students.id"))
    score: Mapped[float] = mapped_column(Float)
    introduction_id: Mapped[int | None] = mapped_column(ForeignKey("dating_introductions.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ModelRecord(Base):
    __tablename__ = "model_registry"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    domain: Mapped[str] = mapped_column(String(20), index=True)
    role: Mapped[str] = mapped_column(String(30))  # interest | plan | profile
    name: Mapped[str] = mapped_column(String(60))
    params: Mapped[object] = mapped_column(J)
    metrics: Mapped[object] = mapped_column(J)
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class EvalReport(Base):
    __tablename__ = "eval_reports"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    domain: Mapped[str] = mapped_column(String(20))
    seed: Mapped[int] = mapped_column(Integer)
    simulated: Mapped[bool] = mapped_column(Boolean, default=True)
    report: Mapped[object] = mapped_column(J)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


engine = create_engine(settings.database_url, pool_pre_ping=True, future=True)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
