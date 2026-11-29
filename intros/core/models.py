"""Outcome models on a shared interface.

`RulesModel` is a hand-weighted logistic score for cold start. `LogisticModel`
is fit with scikit-learn and stored as plain JSON (scaler mean/scale plus
coefficients) so it can live in the model registry table and be inspected.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


@dataclass
class RulesModel:
    name: str
    intercept: float
    weights: dict[str, float]
    kind: str = "rules"

    @property
    def features(self) -> list[str]:
        return list(self.weights)

    def sample(self, rng, rel_sd: float = 0.3) -> "RulesModel":
        """Cold-start Thompson sampling: hand-set weights are uncertain too."""
        return RulesModel(self.name, self.intercept + rng.gauss(0, 0.2),
                          {k: w * (1 + rng.gauss(0, rel_sd)) for k, w in self.weights.items()})

    def predict(self, x: Mapping[str, float]) -> float:
        return sigmoid(self.intercept + sum(w * float(x.get(k, 0.0)) for k, w in self.weights.items()))

    def to_json(self) -> dict:
        return {"kind": self.kind, "name": self.name, "intercept": self.intercept, "weights": self.weights}

    def predict_sample(self, x: Mapping[str, float], rng, extra_var: float = 0.0) -> float:
        z = self.intercept + sum(w * float(x.get(k, 0.0)) for k, w in self.weights.items())
        return sigmoid(rng.gauss(z, (0.36 + extra_var) ** 0.5))


@dataclass
class LogisticModel:
    name: str
    features: list[str]
    mean: list[float]
    scale: list[float]
    coef: list[float]
    intercept: float
    metrics: dict = field(default_factory=dict)
    kind: str = "logistic"
    cov: list | None = None  # Laplace posterior covariance of [coef..., intercept]

    def sample(self, rng) -> "LogisticModel":
        """Thompson sampling: draw weights from the Laplace posterior N(w_MAP, H^-1)."""
        if self.cov is None:
            return self
        w = np.array(self.coef + [self.intercept])
        draw = w + np.linalg.cholesky(np.array(self.cov) + 1e-9 * np.eye(len(w))) @ np.array(
            [rng.gauss(0, 1) for _ in range(len(w))])
        return LogisticModel(self.name, self.features, self.mean, self.scale, draw[:-1].tolist(), float(draw[-1]))

    def predict(self, x: Mapping[str, float]) -> float:
        return sigmoid(self.logit(x))

    def logit(self, x: Mapping[str, float]) -> float:
        z = self.intercept
        for f, m, s, c in zip(self.features, self.mean, self.scale, self.coef):
            z += c * (float(x.get(f, 0.0)) - m) / s
        return z

    def logit_var(self, x: Mapping[str, float]) -> float:
        """Posterior variance of the linear predictor, x' Sigma x."""
        if self.cov is None:
            return 0.25
        v = np.array([(float(x.get(f, 0.0)) - m) / s for f, m, s in zip(self.features, self.mean, self.scale)] + [1.0])
        return float(v @ np.array(self.cov) @ v)

    def predict_sample(self, x: Mapping[str, float], rng, extra_var: float = 0.0) -> float:
        """Per-item Thompson draw from the posterior predictive of the logit."""
        return sigmoid(rng.gauss(self.logit(x), (self.logit_var(x) + extra_var) ** 0.5))

    def predict_many(self, rows: Sequence[Mapping[str, float]]) -> np.ndarray:
        return np.array([self.predict(r) for r in rows])

    def to_json(self) -> dict:
        return {
            "kind": self.kind,
            "name": self.name,
            "features": self.features,
            "mean": self.mean,
            "scale": self.scale,
            "coef": self.coef,
            "intercept": self.intercept,
            "metrics": self.metrics,
            "cov": self.cov,
        }

    @classmethod
    def fit(cls, name: str, features: list[str], rows: Sequence[Mapping[str, float]], y: Sequence[int], C: float = 1.0):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        X = np.array([[float(r.get(f, 0.0)) for f in features] for r in rows])
        yv = np.asarray(y, dtype=int)
        if len(set(yv.tolist())) < 2:
            raise ValueError(f"{name}: need both outcomes in training data (n={len(yv)})")
        scaler = StandardScaler().fit(X)
        scale = np.where(scaler.scale_ == 0, 1.0, scaler.scale_)
        Xs = (X - scaler.mean_) / scale
        lr = LogisticRegression(C=C, max_iter=2000).fit(Xs, yv)
        # Laplace approximation: H = X'WX + penalty, posterior cov = H^-1
        Xa = np.hstack([Xs, np.ones((len(Xs), 1))])
        p = lr.predict_proba(Xs)[:, 1]
        H = (Xa * (p * (1 - p))[:, None]).T @ Xa + np.diag([1.0 / C] * Xs.shape[1] + [1e-6])
        return cls(
            name=name,
            features=features,
            mean=scaler.mean_.tolist(),
            scale=scale.tolist(),
            coef=lr.coef_[0].tolist(),
            intercept=float(lr.intercept_[0]),
            cov=np.linalg.inv(H).tolist(),
        )


def model_from_json(d: dict | str):
    if isinstance(d, str):
        d = json.loads(d)
    if d["kind"] == "sklearn":
        return SklearnModel.from_json(d)
    if d["kind"] == "rules":
        return RulesModel(d["name"], d["intercept"], d["weights"])
    return LogisticModel(
        d["name"], d["features"], d["mean"], d["scale"], d["coef"], d["intercept"], d.get("metrics", {}),
        cov=d.get("cov"),
    )


def classification_metrics(p: Sequence[float], y: Sequence[int]) -> dict:
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, dtype=int)
    out = {"n": int(len(y)), "positives": int(y.sum()), "base_rate": round(float(y.mean()), 4) if len(y) else None}
    if len(set(y.tolist())) == 2:
        out["auc"] = round(float(roc_auc_score(y, p)), 4)
        out["log_loss"] = round(float(log_loss(y, p)), 4)
        out["brier"] = round(float(brier_score_loss(y, p)), 4)
    out["mean_prediction"] = round(float(p.mean()), 4) if len(p) else None
    return out



class SklearnModel:
    """Any fitted scikit-learn classifier behind the same predict(dict) interface,
    stored as base64 pickle in the model registry (local, trusted data only)."""
    kind = "sklearn"

    def __init__(self, name: str, features: list[str], est, metrics: dict | None = None):
        self.name, self.features, self.est, self.metrics = name, features, est, metrics or {}

    def predict(self, x: Mapping[str, float]) -> float:
        return float(self.est.predict_proba(np.array([[float(x.get(f, 0.0)) for f in self.features]]))[0, 1])

    def predict_sample(self, x: Mapping[str, float], rng, extra_var: float = 0.0) -> float:
        p = min(max(self.predict(x), 1e-4), 1 - 1e-4)
        z = float(np.log(p / (1 - p)))
        return sigmoid(rng.gauss(z, (0.25 + extra_var) ** 0.5))

    def sample(self, rng):
        return self

    def to_json(self) -> dict:
        import base64
        import pickle
        return {"kind": "sklearn", "name": self.name, "features": self.features, "metrics": self.metrics,
                "pickle": base64.b64encode(pickle.dumps(self.est)).decode()}

    @classmethod
    def from_json(cls, d: dict) -> "SklearnModel":
        import base64
        import pickle
        return cls(d["name"], d["features"], pickle.loads(base64.b64decode(d["pickle"])), d.get("metrics"))
