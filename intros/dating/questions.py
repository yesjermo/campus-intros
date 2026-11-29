"""The fixed question bank: two check-in questions and the follow-up pool.

Answer priors are configurable; once enough answers are logged the engine
switches to the smoothed empirical distribution (see core.evoi).
"""
from __future__ import annotations

import json
import os
from typing import Any, Mapping

from ..core.evoi import Answer, Question
from .domain import ACTIVITIES

CHECKIN_FUN = Question(
    "checkin_fun", "What sounds fun this week?", "person", "activity",
    tuple(Answer(k, v["label"], {"activity": [k]}, 1.0) for k, v in ACTIVITIES.items())
    + (Answer("skip", "Skip", {}, 1.0),),
)
CHECKIN_PACE = Question(
    "checkin_pace", "Would you rather chat first or see a date idea?", "person", "pace",
    (
        Answer("chat_first", "Chat first", {"pace": "chat_first"}, 0.55),
        Answer("plan_first", "See a date idea", {"pace": "plan_first"}, 0.35),
        Answer("skip", "Skip", {}, 0.10),
    ),
)
CHECKIN = (CHECKIN_FUN, CHECKIN_PACE)


def _window_q(qid: str, window: str, text: str, yes: float, no: float) -> Question:
    return Question(
        qid, text, "plan", f"availability.{window}",
        (
            Answer("yes", "Yes", {"availability": {window: True}}, yes),
            Answer("no", "No", {"availability": {window: False}}, no),
            Answer("skip", "Skip", {}, 1 - yes - no),
        ),
    )


FOLLOWUPS: tuple[Question, ...] = (
    _window_q("q_sun_aft", "sun_aft", "Would Sunday afternoon work?", 0.45, 0.35),
    _window_q("q_sat_eve", "sat_eve", "Would Saturday evening work?", 0.40, 0.40),
    _window_q("q_fri_eve", "fri_eve", "Would Friday evening work?", 0.35, 0.45),
    _window_q("q_weekday_eve", "weekday_eve", "Could a weekday evening work?", 0.40, 0.40),
    Question(
        "q_budget", "What's a comfortable budget for a first meetup?", "plan", "budget",
        (
            Answer("free", "Free", {"budget": "free"}, 0.30),
            Answer("low", "Under $15", {"budget": "low"}, 0.40),
            Answer("medium", "Under $40", {"budget": "medium"}, 0.20),
            Answer("skip", "Skip", {}, 0.10),
        ),
    ),
    Question(
        "q_area", "Where's easiest to meet?", "plan", "area",
        (
            Answer("near_campus", "Near my campus", {"area": "near_campus"}, 0.55),
            Answer("anywhere", "Anywhere in the city", {"area": "anywhere"}, 0.30),
            Answer("skip", "Skip", {}, 0.15),
        ),
    ),
    Question(
        "q_vibe", "Low-key coffee or something active?", "person", "activity",
        (
            Answer("coffee", "Coffee", {"activity": ["coffee"]}, 0.45),
            Answer("active", "Something active", {"activity": ["outdoors", "workout"]}, 0.40),
            Answer("skip", "Skip", {}, 0.15),
        ),
    ),
)
ALL_QUESTIONS = {q.id: q for q in CHECKIN + FOLLOWUPS}


def is_known(question: Question, confirmed: Mapping[str, Any]) -> bool:
    """A follow-up is never asked about a field the user already confirmed."""
    if question.field.startswith("availability."):
        window = question.field.split(".", 1)[1]
        return window in (confirmed.get("availability") or {})
    return question.field in confirmed


def load_prior_overrides(path: str | None = None) -> dict[str, dict[str, float]]:
    """Optional JSON file {question_id: {answer_key: prior}} to override priors."""
    path = path or os.environ.get("QUESTION_PRIORS", "config/question_priors.json")
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        return json.load(fh)


def with_priors(question: Question, overrides: Mapping[str, Mapping[str, float]]) -> Question:
    o = overrides.get(question.id)
    if not o:
        return question
    answers = tuple(Answer(a.key, a.label, a.updates, float(o.get(a.key, a.prior))) for a in question.answers)
    return Question(question.id, question.text, question.target, question.field, answers, question.cost)
