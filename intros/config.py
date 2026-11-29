"""Runtime settings, overridable with environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


@dataclass(frozen=True)
class Settings:
    database_url: str = os.environ.get("DATABASE_URL", "postgresql+psycopg://postgres@localhost:5433/campus_intros")
    # question selection
    question_cost: float = _f("QUESTION_COST", 0.01)
    min_gain: float = _f("QUESTION_MIN_GAIN", 0.01)
    min_logged_answers: int = int(os.environ.get("MIN_LOGGED_ANSWERS", 30))
    max_followups: int = int(os.environ.get("MAX_FOLLOWUPS", 1))
    # check-in answers expire after this many days
    checkin_ttl_days: int = int(os.environ.get("CHECKIN_TTL_DAYS", 7))
    # allocation
    min_edge_score: float = _f("MIN_EDGE_SCORE", 0.05)
    max_travel_minutes: int = int(os.environ.get("MAX_TRAVEL_MINUTES", 45))
    # voice
    transcriber: str = os.environ.get("TRANSCRIBER", "mock")  # mock | none | openai
    keep_raw_audio: bool = os.environ.get("KEEP_RAW_AUDIO", "false").lower() == "true"
    audio_dir: str = os.environ.get("AUDIO_DIR", "var/audio")


settings = Settings()
