"""Event logging and evaluation helpers shared by every domain.

An event row always carries the domain ("dating", "feed") so the two never
share training data. Features are snapshotted at recommendation time and
stored on the exposure, so training never sees information from the future.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable, Sequence

DOMAINS = ("dating", "feed")


@dataclass
class Event:
    domain: str
    kind: str  # e.g. "view", "yes", "pass", "timeout", "plan_accept", "plan_change", "question_answer"
    at: datetime
    subject_id: int | None = None
    item_id: Any = None
    payload: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.domain not in DOMAINS:
            raise ValueError(f"unknown domain {self.domain!r}")


def guard_domain(rows: Iterable[dict], domain: str) -> list[dict]:
    """Refuse to mix domains in a training set."""
    out = list(rows)
    bad = [r for r in out if r.get("domain") != domain]
    if bad:
        raise ValueError(f"{len(bad)} rows from another domain passed to {domain} training")
    return out


def chronological_split(rows: Sequence[dict], key: str, cutoff: Any) -> tuple[list[dict], list[dict]]:
    """Everything strictly before `cutoff` trains; the rest is the holdout."""
    train = [r for r in rows if r[key] < cutoff]
    test = [r for r in rows if r[key] >= cutoff]
    return train, test


def per_100(count: int, n: int) -> dict:
    """Rate per 100 with a 95% Wilson interval."""
    if n == 0:
        return {"per_100": None, "count": count, "n": 0, "ci95": None}
    p = count / n
    z = 1.96
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return {
        "per_100": round(100 * p, 1),
        "count": count,
        "n": n,
        "ci95": [round(100 * (centre - half), 1), round(100 * (centre + half), 1)],
    }
