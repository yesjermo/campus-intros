"""Reuse sketch: the SAME question-selection algorithm on a social feed.

Nothing here touches dating data. The feed has its own question bank, its own
outcome model (P(save) - penalty * P(hide)), its own event domain ("feed") and
its own model-registry rows. See FEED.md for the full design.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Mapping

from ..core import evoi
from ..core.models import sigmoid

FEED_QUESTIONS = (
    evoi.Question("f_topic", "More campus events or more study tips this week?", "post", "topic", (
        evoi.Answer("events", "Events", {"topic": "events"}, 0.45),
        evoi.Answer("study", "Study tips", {"topic": "study"}, 0.40),
        evoi.Answer("skip", "Skip", {}, 0.15),
    )),
    evoi.Question("f_format", "Short videos or photo posts?", "post", "format", (
        evoi.Answer("video", "Videos", {"format": "video"}, 0.5),
        evoi.Answer("photo", "Photos", {"format": "photo"}, 0.35),
        evoi.Answer("skip", "Skip", {}, 0.15),
    )),
)


@dataclass(frozen=True)
class FeedState:
    prefs: Mapping[str, str] = field(default_factory=dict)

    def apply(self, updates):
        return replace(self, prefs={**self.prefs, **updates})


@dataclass(frozen=True)
class Post:
    id: str
    topic: str
    format: str
    creator: str
    age_hours: float


def post_value(p: Post, st: FeedState, hide_penalty: float = 2.0) -> float:
    """Expected value on ONE scale: P(save) - penalty * P(hide), with freshness."""
    match = (st.prefs.get("topic") == p.topic) + (st.prefs.get("format") == p.format)
    mismatch = (st.prefs.get("topic") not in (None, p.topic)) + (st.prefs.get("format") not in (None, p.format))
    p_save = sigmoid(-1.5 + 0.9 * match - 0.02 * p.age_hours)
    p_hide = sigmoid(-3.0 + 0.8 * mismatch)
    return p_save - hide_penalty * p_hide


def next_feed_question(posts: list[Post], st: FeedState, cost: float = 0.01, min_gain: float = 0.01) -> evoi.Decision:
    items = {p.id: p for p in posts}
    values = [
        evoi.question_value(q, st, list(items), lambda i, s: post_value(items[i], s), lambda s, u: s.apply(u),
                            evoi.answer_probabilities(q)[0], cost)
        for q in FEED_QUESTIONS if q.field not in st.prefs
    ]
    return evoi.select_question(values, min_gain)


def rerank(posts: list[Post], st: FeedState, max_per_creator: int = 2) -> list[Post]:
    """Score, then enforce creator variety (no creator more than N times in the top list)."""
    out, seen = [], {}
    for p in sorted(posts, key=lambda p: -post_value(p, st)):
        if seen.get(p.creator, 0) < max_per_creator:
            out.append(p)
            seen[p.creator] = seen.get(p.creator, 0) + 1
    return out
