"""Reinforcement learning for sequential decisions (domain-agnostic).

A transition is a dict:
    {"s": discrete state tuple, "x": continuous feature list, "a": action index,
     "r": reward, "s2": next discrete state, "x2": next features, "done": bool,
     "p": probability the logging policy chose `a`, "ep": episode/trajectory id}

* TabularQ    batch Q-learning over logged transitions (repeated sweeps).
              Small, interpretable: one row of action values per state.
* FittedQ     neural fitted Q-iteration: the batch form of DQN. A network
              estimates Q(x, a); each iteration regresses on targets
              r + gamma * max_a' Q_prev(x', a') from a FROZEN previous network
              (DQN's target network), over the whole logged dataset (DQN's
              replay buffer). Uses scikit-learn's MLPRegressor.
* wis_value   per-decision weighted importance sampling: estimates a new
              policy's value from data logged by another policy, before any
              user sees it.
"""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Hashable, Sequence

import numpy as np


@dataclass
class TabularQ:
    n_actions: int
    gamma: float = 0.9
    alpha: float = 0.1
    default_action: int = 0
    Q: dict = field(default_factory=dict)
    N: dict = field(default_factory=dict)

    def q(self, s: Hashable) -> np.ndarray:
        if s not in self.Q:
            self.Q[s] = np.zeros(self.n_actions)
        return self.Q[s]

    def visits(self, s: Hashable) -> np.ndarray:
        return self.N.get(s, np.zeros(self.n_actions))

    def fit_batch(self, transitions: Sequence[dict], sweeps: int = 40, seed: int = 0) -> "TabularQ":
        rng = random.Random(seed)
        data = list(transitions)
        self.N = {}
        for t in data:
            self.N.setdefault(t["s"], np.zeros(self.n_actions))[t["a"]] += 1
        for k in range(sweeps):
            rng.shuffle(data)
            alpha = self.alpha / (1 + k / 10)
            for t in data:
                target = t["r"] + (0.0 if t["done"] else self.gamma * self.q(t["s2"]).max())
                q = self.q(t["s"])
                q[t["a"]] += alpha * (target - q[t["a"]])
        return self

    def act(self, s: Hashable, min_visits: int = 5) -> int:
        """Greedy action; falls back to the default where the data is too thin."""
        n = self.visits(s)
        if s not in self.Q or n.sum() < min_visits:
            return self.default_action
        q = self.Q[s].copy()
        q[n < 2] = -np.inf  # never pick an action the data barely saw
        return int(np.argmax(q)) if np.isfinite(q).any() else self.default_action

    def table(self, labels: Sequence[str], state_names: Callable[[Hashable], str], top: int = 12) -> list[dict]:
        rows = []
        for s, q in self.Q.items():
            n = int(self.visits(s).sum())
            if n < 5:
                continue
            rows.append({"state": state_names(s), "visits": n, "best": labels[self.act(s)],
                         "q": {labels[i]: round(float(v), 3) for i, v in enumerate(q)}})
        return sorted(rows, key=lambda r: -r["visits"])[:top]

    def to_json(self) -> dict:
        return {"kind": "tabular_q", "n_actions": self.n_actions, "gamma": self.gamma,
                "default_action": self.default_action,
                "states": [[list(s), [round(float(v), 5) for v in self.Q[s]], [int(c) for c in self.visits(s)]]
                           for s in self.Q]}

    @classmethod
    def from_json(cls, d: dict) -> "TabularQ":
        m = cls(d["n_actions"], d["gamma"], default_action=d["default_action"])
        for s, q, n in d["states"]:
            m.Q[tuple(s)] = np.array(q)
            m.N[tuple(s)] = np.array(n, dtype=float)
        return m


@dataclass
class FittedQ:
    n_actions: int
    gamma: float = 0.9
    iters: int = 12
    hidden: tuple = (32, 32)
    seed: int = 0
    model: object = None
    history: list = field(default_factory=list)

    def _inp(self, X: np.ndarray, a: np.ndarray) -> np.ndarray:
        return np.hstack([X, np.eye(self.n_actions)[a]])

    def q_all(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            return np.zeros((len(X), self.n_actions))
        return np.column_stack([self.model.predict(self._inp(X, np.full(len(X), k))) for k in range(self.n_actions)])

    def fit(self, transitions: Sequence[dict]) -> "FittedQ":
        from sklearn.neural_network import MLPRegressor

        X = np.array([t["x"] for t in transitions], dtype=float)
        X2 = np.array([t["x2"] for t in transitions], dtype=float)
        A = np.array([t["a"] for t in transitions])
        R = np.array([t["r"] for t in transitions], dtype=float)
        D = np.array([t["done"] for t in transitions], dtype=bool)
        inp = self._inp(X, A)
        for k in range(self.iters):
            frozen = self.model  # target network: the previous iteration, held fixed
            nxt = np.zeros(len(X)) if frozen is None else self.q_all(X2).max(axis=1)
            y = R + self.gamma * np.where(D, 0.0, nxt)
            net = MLPRegressor(hidden_layer_sizes=self.hidden, max_iter=300, early_stopping=True,
                               random_state=self.seed + k, learning_rate_init=0.003)
            net.fit(inp, y)
            self.model = net
            self.history.append({"iter": k + 1, "mean_target": round(float(y.mean()), 4),
                                 "fit_r2": round(float(net.score(inp, y)), 3)})
        return self

    def act(self, x: Sequence[float]) -> int:
        return int(np.argmax(self.q_all(np.array([x], dtype=float))[0]))


def wis_value(transitions: Sequence[dict], target_prob: Callable[[dict], float], gamma: float = 0.9) -> dict:
    """Per-decision weighted importance sampling over trajectories ('ep' ids).
    target_prob(t) = probability the NEW policy takes t['a'] in t's state.
    Returns the estimated average discounted return per trajectory and the
    effective sample size (small ESS = don't trust the estimate)."""
    by_ep = defaultdict(list)
    for t in transitions:
        by_ep[t["ep"]].append(t)
    trajs = list(by_ep.values())
    H = max(len(tr) for tr in trajs)
    W = np.zeros((len(trajs), H))
    Rw = np.zeros((len(trajs), H))
    for i, tr in enumerate(trajs):
        w = 1.0
        for h, t in enumerate(tr):
            w *= target_prob(t) / max(t["p"], 1e-6)
            W[i, h] = w
            Rw[i, h] = t["r"]
    est = 0.0
    for h in range(H):
        col = W[:, h]
        if col.sum() > 0:
            est += (gamma ** h) * float((col * Rw[:, h]).sum() / col.sum())
    final = W[np.arange(len(trajs)), [len(tr) - 1 for tr in trajs]]
    ess = float(final.sum() ** 2 / max((final ** 2).sum(), 1e-12))
    return {"estimate": round(est, 4), "trajectories": len(trajs), "effective_sample_size": round(ess, 1)}


# ======================================================================
# Policy-based, actor-critic and model-based learners (all OFFLINE: they
# learn only from logged transitions, which is what a pilot can supply).
# ======================================================================

def _returns_to_go(transitions: Sequence[dict], gamma: float) -> np.ndarray:
    """Discounted return from each step to the end of its trajectory."""
    by_ep = defaultdict(list)
    for i, t in enumerate(transitions):
        by_ep[t["ep"]].append(i)
    G = np.zeros(len(transitions))
    for idx in by_ep.values():
        g = 0.0
        for i in reversed(idx):
            g = transitions[i]["r"] + gamma * g
            G[i] = g
    return G


def _softmax(Z: np.ndarray) -> np.ndarray:
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


@dataclass
class OffPolicyReinforce:
    """Policy-based. A linear softmax policy pi(a|x) trained by off-policy
    REINFORCE: gradient of sum_t w_t * G_t * log pi(a_t|x_t), with a one-step
    importance weight w_t = pi(a_t|x_t)/beta(a_t|x_t) (capped), the correction
    YouTube used for its REINFORCE recommender (Chen et al., 2019), and the
    mean return as a variance-reducing baseline."""
    n_actions: int
    gamma: float = 0.9
    lr: float = 0.5
    epochs: int = 300
    cap: float = 5.0
    l2: float = 1e-3
    W: np.ndarray | None = None

    def _phi(self, X):
        return np.hstack([np.asarray(X, dtype=float), np.ones((len(X), 1))])

    def probs(self, X) -> np.ndarray:
        return _softmax(self._phi(X) @ self.W)

    def fit(self, transitions: Sequence[dict]) -> "OffPolicyReinforce":
        Phi = self._phi([t["x"] for t in transitions])
        A = np.array([t["a"] for t in transitions])
        B = np.array([t["p"] for t in transitions])
        G = _returns_to_go(transitions, self.gamma)
        adv = G - G.mean()
        self.W = np.zeros((Phi.shape[1], self.n_actions))
        onehot = np.eye(self.n_actions)[A]
        for _ in range(self.epochs):
            P = _softmax(Phi @ self.W)
            w = np.minimum(P[np.arange(len(A)), A] / B, self.cap)
            grad = Phi.T @ ((onehot - P) * (w * adv)[:, None]) / len(A) - self.l2 * self.W
            self.W += self.lr * grad
        return self

    def act(self, x) -> int:
        return int(np.argmax(self.probs([x])[0]))

    def to_json(self) -> dict:
        return {"kind": "linear_softmax", "W": self.W.round(5).tolist()}


@dataclass
class AdvantageWeightedActorCritic:
    """Actor-critic, offline. The critic V(x) is regressed on discounted
    returns; the actor is a softmax policy fit by weighted maximum likelihood
    with weights exp(advantage / beta), i.e. advantage-weighted regression
    (Peng et al., 2019). Stable offline because the actor only re-weights
    actions that were actually logged."""
    n_actions: int
    gamma: float = 0.9
    beta: float = 0.5
    max_weight: float = 20.0
    critic: object = None
    actor: object = None

    def fit(self, transitions: Sequence[dict]) -> "AdvantageWeightedActorCritic":
        from sklearn.linear_model import LogisticRegression
        from sklearn.neural_network import MLPRegressor

        X = np.array([t["x"] for t in transitions], dtype=float)
        A = np.array([t["a"] for t in transitions])
        G = _returns_to_go(transitions, self.gamma)
        self.critic = MLPRegressor(hidden_layer_sizes=(32,), max_iter=400, early_stopping=True, random_state=0).fit(X, G)
        adv = G - self.critic.predict(X)
        w = np.minimum(np.exp(adv / self.beta), self.max_weight)
        self.actor = LogisticRegression(max_iter=2000, C=1.0).fit(X, A, sample_weight=w)
        return self

    def act(self, x) -> int:
        return int(self.actor.predict(np.array([x], dtype=float))[0])


@dataclass
class PessimisticModelBased:
    """Model-based. Estimates the MDP itself from the log (transition
    probabilities P(s'|s,a) and mean rewards R(s,a) over the discrete states),
    then plans with value iteration. Rarely seen (s,a) pairs get a penalty
    kappa/sqrt(n), so the planner does not trust what it has barely observed
    (the pessimism behind offline methods such as MOReL and MOPO)."""
    n_actions: int
    gamma: float = 0.9
    kappa: float = 0.3
    default_action: int = 0
    V: dict = field(default_factory=dict)
    policy: dict = field(default_factory=dict)
    n: dict = field(default_factory=dict)

    def fit(self, transitions: Sequence[dict], iters: int = 200) -> "PessimisticModelBased":
        counts = defaultdict(lambda: defaultdict(float))
        rsum = defaultdict(float)
        done = defaultdict(float)
        for t in transitions:
            k = (t["s"], t["a"])
            self.n[k] = self.n.get(k, 0) + 1
            rsum[k] += t["r"]
            if t["done"]:
                done[k] += 1
            else:
                counts[k][t["s2"]] += 1
        states = {t["s"] for t in transitions} | {t["s2"] for t in transitions}
        self.V = {s: 0.0 for s in states}
        for _ in range(iters):
            newV = {}
            for s in states:
                best = None
                for a in range(self.n_actions):
                    k = (s, a)
                    n = self.n.get(k, 0)
                    if n == 0:
                        continue
                    nxt = sum(c * self.V[s2] for s2, c in counts[k].items()) / n
                    q = rsum[k] / n + self.gamma * nxt - self.kappa / np.sqrt(n)
                    if best is None or q > best[0]:
                        best = (q, a)
                newV[s] = best[0] if best else 0.0
                if best:
                    self.policy[s] = best[1]
            self.V = newV
        return self

    def act(self, s) -> int:
        return self.policy.get(s, self.default_action)

    def to_json(self) -> dict:
        return {"kind": "state_table", "default_action": self.default_action,
                "table": [[list(s), a] for s, a in self.policy.items()]}


@dataclass
class ConstantPolicy:
    """Always the same action: the baseline every learner has to beat."""
    action: int

    def act(self, _state) -> int:
        return self.action
