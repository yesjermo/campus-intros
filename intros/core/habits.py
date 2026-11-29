"""Per-person habit beliefs learned from behaviour (reusable by any domain).

Binary habits ("free on Sunday afternoons", "enjoys coffee dates") are Beta
beliefs; categorical habits ("budget") are Dirichlet beliefs. Each starts from
a population prior with a small pseudo-count, so one action never dominates.

Recency: evidence decays with a half-life (default 90 days: weekly routines are
fairly stable, but a new semester should win within a few months). The prior does
not decay, so a person who goes quiet drifts back toward the population.

Beliefs are probabilities, not confirmed answers. Confirmed check-in fields
always win; beliefs only replace population base rates where nothing is
confirmed, and the person can see, correct or reset them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Mapping

DAY = 86400.0


@dataclass
class Beta:
    prior_a: float
    prior_b: float
    a: float = 0.0  # decayed evidence for
    b: float = 0.0  # decayed evidence against
    at: float | None = None  # epoch seconds of last update

    @property
    def mean(self) -> float:
        return (self.prior_a + self.a) / (self.prior_a + self.prior_b + self.a + self.b)

    @property
    def n(self) -> float:
        return self.a + self.b

    def interval(self, z: float = 1.645) -> tuple[float, float]:
        """~90% normal approximation to the Beta interval, clipped to [0, 1]."""
        A, B = self.prior_a + self.a, self.prior_b + self.b
        m = A / (A + B)
        sd = math.sqrt(A * B / ((A + B) ** 2 * (A + B + 1)))
        return max(0.0, m - z * sd), min(1.0, m + z * sd)

    def sample(self, rng) -> float:
        return rng.betavariate(self.prior_a + self.a, self.prior_b + self.b)


@dataclass
class Dirichlet:
    prior: dict[str, float]
    counts: dict[str, float] = field(default_factory=dict)
    at: float | None = None

    def probs(self) -> dict[str, float]:
        tot = sum(self.prior.values()) + sum(self.counts.values())
        return {k: (self.prior[k] + self.counts.get(k, 0.0)) / tot for k in self.prior}

    @property
    def n(self) -> float:
        return sum(self.counts.values())


@dataclass
class HabitModel:
    """Beliefs for one person."""
    binary_priors: Mapping[str, Mapping[str, float]]  # dim -> key -> population rate
    categorical_priors: Mapping[str, Mapping[str, float]]  # dim -> key -> population share
    strength: float = 2.0  # prior pseudo-count
    half_life_days: float = 90.0
    beta: dict[tuple[str, str], Beta] = field(default_factory=dict)
    dirichlet: dict[str, Dirichlet] = field(default_factory=dict)
    log: list[dict] = field(default_factory=list)  # "what changed my mind"

    def _decay(self, x, now: float) -> None:
        if x.at is not None and now > x.at:
            f = 0.5 ** ((now - x.at) / (self.half_life_days * DAY))
            if isinstance(x, Beta):
                x.a *= f
                x.b *= f
            else:
                x.counts = {k: v * f for k, v in x.counts.items()}
        x.at = now

    def belief(self, dim: str, key: str) -> Beta:
        k = (dim, key)
        if k not in self.beta:
            p = self.binary_priors[dim][key]
            self.beta[k] = Beta(self.strength * p, self.strength * (1 - p))
        return self.beta[k]

    def cat(self, dim: str) -> Dirichlet:
        if dim not in self.dirichlet:
            self.dirichlet[dim] = Dirichlet({k: self.strength * v for k, v in self.categorical_priors[dim].items()})
        return self.dirichlet[dim]

    def observe(self, dim: str, key: str, positive: bool, at: datetime, weight: float = 1.0, reason: str = "") -> None:
        b = self.belief(dim, key)
        self._decay(b, at.timestamp())
        before = b.mean
        if positive:
            b.a += weight
        else:
            b.b += weight
        self.log.append({"at": at.isoformat(), "dim": dim, "key": key, "positive": positive, "weight": weight,
                         "before": round(before, 3), "after": round(b.mean, 3), "reason": reason})

    def observe_cat(self, dim: str, key: str, at: datetime, weight: float = 1.0, reason: str = "") -> None:
        d = self.cat(dim)
        self._decay(d, at.timestamp())
        before = d.probs().get(key)
        d.counts[key] = d.counts.get(key, 0.0) + weight
        self.log.append({"at": at.isoformat(), "dim": dim, "key": key, "positive": True, "weight": weight,
                         "before": round(before, 3), "after": round(d.probs()[key], 3), "reason": reason})

    def p(self, dim: str, key: str) -> float:
        return self.belief(dim, key).mean

    def override(self, dim: str, key: str, value: float, at: datetime) -> None:
        """The person corrects a belief: replace evidence with a firm statement."""
        b = self.belief(dim, key)
        b.a, b.b, b.at = 6.0 * value, 6.0 * (1 - value), at.timestamp()
        self.log.append({"at": at.isoformat(), "dim": dim, "key": key, "positive": value >= 0.5, "weight": 6.0,
                         "before": None, "after": round(b.mean, 3), "reason": "you corrected this"})

    def summary(self) -> dict:
        out: dict = {}
        for (dim, key), b in sorted(self.beta.items()):
            lo, hi = b.interval()
            out.setdefault(dim, {})[key] = {"p": round(b.mean, 3), "lo": round(lo, 3), "hi": round(hi, 3),
                                            "evidence": round(b.n, 2)}
        for dim, d in self.dirichlet.items():
            out[dim] = {k: {"p": round(v, 3), "evidence": round(d.n, 2)} for k, v in d.probs().items()}
        return out
