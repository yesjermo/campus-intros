"""Which behaviours teach the engine what, for dating.

Signal -> belief update (weights are pseudo-counts):

  check-in / follow-up "free Sunday afternoon"   window sun_aft   +1.0 (or -1.0 for "busy")
  check-in activity chosen                       activity a       +1.0; activities not chosen -0.15
  check-in or follow-up budget                   budget level     +1.0
  pace answer                                    plan_first       +/-1.0
  plan accepted                                  its window +0.7, its activity +0.5, its budget +0.3
  "different time" on a plan                     its window -0.8
  plan declined                                  its activity -0.3
  like on a specific prompt                      topics of that prompt +1.0 (skip: shown prompts' topics -0.3)
  "We met" and "would see again"                 the plan's window +1.0 and activity +1.0
  browse like / skip, introduction yes / pass    taste model (vibe vectors), not habits
  "We met" and "would see again"                 also a double-weight taste signal

Only in-app actions are used. Nothing outside the app is tracked.
"""
from __future__ import annotations

from datetime import datetime
from typing import Mapping

from ..core.habits import HabitModel
from .domain import ACTIVITIES, BUDGETS, Plan
from .scoring import WINDOW_BASE_RATE

ACTIVITY_PRIOR = {a: 0.3 for a in ACTIVITIES}
BUDGET_PRIOR = {"free": 0.3, "low": 0.45, "medium": 0.25}
PACE_PRIOR = {"plan_first": 0.4}


from .profile import TOPICS

TOPIC_PRIOR = {t: 0.3 for t in TOPICS}


def new_habits() -> HabitModel:
    return HabitModel(
        binary_priors={"window": WINDOW_BASE_RATE, "activity": ACTIVITY_PRIOR, "pace": PACE_PRIOR,
                       "topic": TOPIC_PRIOR},
        categorical_priors={"budget": BUDGET_PRIOR},
    )


def observe_fields(h: HabitModel, fields: Mapping, at: datetime, source: str) -> None:
    why = {"tap": "you tapped this in a check-in", "text": "you wrote this in a check-in",
           "voice": "you said this in a check-in", "followup": "you answered a follow-up"}.get(source, source)
    for w, free in (fields.get("availability") or {}).items():
        h.observe("window", w, bool(free), at, 1.0, why)
    acts = fields.get("activity") or []
    for a in ACTIVITIES:
        if a in acts:
            h.observe("activity", a, True, at, 1.0, why)
        elif acts:
            h.observe("activity", a, False, at, 0.15, "you picked something else this week")
    if fields.get("budget") in BUDGETS:
        h.observe_cat("budget", fields["budget"], at, 1.0, why)
    if fields.get("pace") in ("chat_first", "plan_first"):
        h.observe("pace", "plan_first", fields["pace"] == "plan_first", at, 1.0, why)


def observe_plan(h: HabitModel, plan: Plan, accepted: bool, at: datetime, avoided_window: str | None = None) -> None:
    if accepted:
        h.observe("window", plan.window, True, at, 0.7, "you accepted a plan at this time")
        h.observe("activity", plan.activity, True, at, 0.5, "you accepted this kind of plan")
        h.observe_cat("budget", plan.cost, at, 0.3, "you accepted a plan at this price")
    elif avoided_window:
        h.observe("window", avoided_window, False, at, 0.8, "you asked for a different time")
    else:
        h.observe("activity", plan.activity, False, at, 0.3, "you declined this kind of plan")


def p_budget_at_least(h: HabitModel | None, cost: str) -> float | None:
    if h is None:
        return None
    probs = h.cat("budget").probs()
    return sum(p for k, p in probs.items() if BUDGETS.index(k) >= BUDGETS.index(cost))


def observe_prompt_like(h: HabitModel, liked_topics, shown_topics, at: datetime, liked: bool) -> None:
    """A like on one specific prompt says more than a like on a whole person."""
    if liked:
        for t in liked_topics:
            h.observe("topic", t, True, at, 1.0, "you liked a prompt about this")
    else:
        for t in shown_topics:
            h.observe("topic", t, False, at, 0.3, "you skipped someone whose prompts were about this")


def observe_met(h: HabitModel, plan: Plan | None, met: bool, again: str | None, at: datetime) -> None:
    """'We met' is the strongest signal there is: the plan's time and activity really worked."""
    if not met or plan is None:
        return
    w = 1.0 if again == "yes" else 0.5
    h.observe("window", plan.window, True, at, w, "you met at this time")
    if again != "no":
        h.observe("activity", plan.activity, True, at, w, "you met for this kind of plan")
    else:
        h.observe("activity", plan.activity, False, at, 0.3, "you met but wouldn't again")
