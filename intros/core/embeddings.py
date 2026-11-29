"""Reciprocal taste embeddings from one-sided yes/no signals.

    logit P(u says yes to v) = mu + pickiness_u + appeal_v + vibe_u . vibe_v

Each person gets a small "vibe" vector; people whose vibes align tend to like
each other. The vector is shared between the liking and the being-liked side,
which halves the parameters and learns far better from the few dozen signals a
student produces (an asymmetric version scored ~0.55 vs ~0.62 AUC in our
check, against a 0.70 simulator ceiling). The cost: it cannot represent
one-directional attraction beyond the bias terms.

Fit by L-BFGS on the L2-penalized log loss. Signals are browse likes/skips and
introduction yes/pass from BEFORE the moment a score is used. People with no
history get zeros (cold start).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Hashable, Iterable

import numpy as np


@dataclass
class TasteModel:
    dim: int = 3
    l2: float = 1.0
    max_iter: int = 300
    seed: int = 0
    index: dict[Hashable, int] = field(default_factory=dict)
    vibe: np.ndarray | None = None
    pickiness: np.ndarray | None = None
    appeal: np.ndarray | None = None
    mu: float = 0.0
    n_signals: int = 0
    counts: dict = field(default_factory=dict)

    def fit(self, signals: Iterable[tuple[Hashable, Hashable, int]]) -> "TasteModel":
        from scipy.optimize import minimize

        sig = list(signals)
        self.n_signals = len(sig)
        self.counts = {}
        for u, v, _ in sig:
            self.counts[u] = self.counts.get(u, 0) + 1
            self.counts[v] = self.counts.get(v, 0) + 1
        ids = sorted({x for u, v, _ in sig for x in (u, v)}, key=str)
        self.index = {x: i for i, x in enumerate(ids)}
        n, d, l2 = len(ids), self.dim, self.l2
        if not sig:
            self.vibe, self.pickiness, self.appeal = np.zeros((0, d)), np.zeros(0), np.zeros(0)
            return self
        U = np.array([self.index[u] for u, _, _ in sig])
        V = np.array([self.index[v] for _, v, _ in sig])
        y = np.array([s for _, _, s in sig], dtype=float)

        def unpack(w):
            return w[:n * d].reshape(n, d), w[n * d:n * d + n], w[n * d + n:n * d + 2 * n], w[-1]

        def loss(w):
            P, b, a, mu = unpack(w)
            z = mu + b[U] + a[V] + np.einsum("ij,ij->i", P[U], P[V])
            g = 1 / (1 + np.exp(-np.clip(z, -30, 30))) - y
            f = np.sum(np.logaddexp(0, z) - y * z) + l2 * (np.sum(P ** 2) + np.sum(b ** 2) + np.sum(a ** 2))
            gP = np.zeros_like(P)
            np.add.at(gP, U, g[:, None] * P[V])
            np.add.at(gP, V, g[:, None] * P[U])
            grad = np.concatenate([(gP + 2 * l2 * P).ravel(), np.bincount(U, g, n) + 2 * l2 * b,
                                   np.bincount(V, g, n) + 2 * l2 * a, [g.sum()]])
            return f, grad

        rng = np.random.default_rng(self.seed)
        w0 = np.concatenate([rng.normal(0, 0.1, n * d), np.zeros(2 * n + 1)])
        r = minimize(loss, w0, jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter})
        self.vibe, self.pickiness, self.appeal, self.mu = unpack(r.x)
        self.mu = float(self.mu)
        return self

    def online_update(self, u, v, liked: int, lr: float = 0.35, weight: float = 1.0) -> float:
        """Real-time update after one like/skip/yes/pass: one gradient step on u's
        vibe vector and pickiness, others held fixed. A newcomer starts from zero
        and moves toward the people they like immediately, before the nightly refit.
        Returns u's new one-way logit toward v."""
        import numpy as _np
        d = self.dim
        for x in (u, v):
            if x not in self.index:
                self.index[x] = len(self.index)
                self.vibe = _np.vstack([self.vibe, _np.zeros((1, d))]) if self.vibe is not None and len(self.vibe) else _np.zeros((1, d))
                self.pickiness = _np.append(self.pickiness if self.pickiness is not None else [], 0.0)
                self.appeal = _np.append(self.appeal if self.appeal is not None else [], 0.0)
        i, j = self.index[u], self.index[v]
        z = self.mu + self.pickiness[i] + self.appeal[j] + self.vibe[i] @ self.vibe[j]
        g = liked - 1 / (1 + _np.exp(-z))
        self.vibe[i] = self.vibe[i] + lr * weight * (g * self.vibe[j] - 0.05 * self.vibe[i])
        self.pickiness[i] = self.pickiness[i] + lr * weight * 0.5 * g
        self.counts[u] = self.counts.get(u, 0) + 1
        return self.one_way_logit(u, v)

    def uncertainty(self, u) -> float:
        """Extra logit variance for people the taste model has seen little of."""
        return 0.6 / (1.0 + self.counts.get(u, 0))

    def has(self, u) -> bool:
        return u in self.index

    def affinity(self, u, v) -> float:
        """vibe_u . vibe_v (symmetric); 0 for anyone without history."""
        if u not in self.index or v not in self.index:
            return 0.0
        return float(self.vibe[self.index[u]] @ self.vibe[self.index[v]])

    def one_way_logit(self, u, v) -> float:
        if u not in self.index or v not in self.index:
            return self.mu
        i, j = self.index[u], self.index[v]
        return float(self.mu + self.pickiness[i] + self.appeal[j] + self.vibe[i] @ self.vibe[j])

    def history(self, u) -> float:
        return 1.0 if u in self.index else 0.0

    def to_json(self) -> dict:
        return {"kind": "taste", "dim": self.dim, "l2": self.l2, "mu": self.mu, "n_signals": self.n_signals,
                "ids": list(self.index), "counts": [self.counts.get(i, 0) for i in self.index], "vibe": np.round(self.vibe, 4).tolist(),
                "pickiness": np.round(self.pickiness, 4).tolist(), "appeal": np.round(self.appeal, 4).tolist()}

    @classmethod
    def from_json(cls, d: dict) -> "TasteModel":
        m = cls(dim=d["dim"], l2=d.get("l2", 1.0))
        m.index = {x: i for i, x in enumerate(d["ids"])}
        m.vibe, m.pickiness, m.appeal = np.array(d["vibe"]), np.array(d["pickiness"]), np.array(d["appeal"])
        m.mu, m.n_signals = d["mu"], d["n_signals"]
        m.counts = dict(zip(d["ids"], d.get("counts", [0] * len(d["ids"]))))
        return m
