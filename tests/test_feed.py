"""The feed reuses core.evoi unchanged and never sees dating data."""
import pytest

from intros.core.events import Event, guard_domain
from intros.feed.questions import FeedState, Post, next_feed_question, rerank


def test_feed_reuses_question_selection():
    posts = [Post("p1", "events", "video", "c1", 2), Post("p2", "study", "photo", "c2", 1),
             Post("p3", "events", "photo", "c1", 30)]
    d = next_feed_question(posts, FeedState())
    assert d.breakdown and all(q.target == "post" for q in d.breakdown)


def test_creator_variety():
    posts = [Post(f"p{i}", "events", "video", "same", i) for i in range(5)] + [Post("x", "study", "photo", "other", 1)]
    top = rerank(posts, FeedState({"topic": "events"}), max_per_creator=2)
    assert sum(p.creator == "same" for p in top) == 2


def test_dating_rows_rejected_by_feed_training():
    with pytest.raises(ValueError):
        guard_domain([{"domain": "dating"}], "feed")
    with pytest.raises(ValueError):
        Event(domain="instagram", kind="view", at=None)
