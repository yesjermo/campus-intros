"""Allocation of introductions over a graph of eligible pairs.

Edges are (u, v, weight) with weight on one outcome scale (mutual-interest
probability). Eligibility filtering happens BEFORE edges are built, so every
edge here is an allowed introduction. Users may stay unmatched: edges below
`min_weight` are dropped and no solver is forced to use every vertex.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Hashable, Iterable, Mapping

import networkx as nx

Edge = tuple[Hashable, Hashable, float]


@dataclass
class Allocation:
    method: str
    pairs: list[tuple[Hashable, Hashable, float]]

    @property
    def total(self) -> float:
        return sum(w for _, _, w in self.pairs)

    def as_dict(self) -> dict:
        return {
            "method": self.method,
            "pairs": [{"a": a, "b": b, "score": round(w, 4)} for a, b, w in self.pairs],
            "total": round(self.total, 4),
        }


def _clean(edges: Iterable[Edge], min_weight: float) -> list[Edge]:
    best: dict[frozenset, Edge] = {}
    for u, v, w in edges:
        if u == v or w < min_weight:
            continue
        key = frozenset((u, v))  # one introduction per pair per batch
        if key not in best or w > best[key][2]:
            best[key] = (u, v, float(w))
    return list(best.values())


def greedy(edges: Iterable[Edge], capacity: Mapping[Hashable, int] | int = 1, min_weight: float = 0.0) -> Allocation:
    """Take the heaviest remaining edge whose endpoints still have capacity."""
    es = sorted(_clean(edges, min_weight), key=lambda e: (-e[2], str(e[0]), str(e[1])))
    used: dict[Hashable, int] = defaultdict(int)
    cap = (lambda n: capacity) if isinstance(capacity, int) else (lambda n: capacity.get(n, 1))
    out = []
    for u, v, w in es:
        if used[u] < cap(u) and used[v] < cap(v):
            used[u] += 1
            used[v] += 1
            out.append((u, v, w))
    return Allocation("greedy", out)


def max_weight_matching(edges: Iterable[Edge], min_weight: float = 0.0) -> Allocation:
    """Exact maximum-weight matching (one introduction per user)."""
    es = _clean(edges, min_weight)
    g = nx.Graph()
    for u, v, w in es:
        g.add_edge(u, v, weight=w)
    # maxcardinality=False: a user is left unmatched if that raises the total
    m = nx.max_weight_matching(g, maxcardinality=False, weight="weight")
    out = sorted(((u, v, g[u][v]["weight"]) for u, v in m), key=lambda e: -e[2])
    return Allocation("global_matching", out)


def integer_program(
    edges: Iterable[Edge], capacity: Mapping[Hashable, int] | int = 1, min_weight: float = 0.0
) -> Allocation:
    """Binary integer program for several slots per user.

    max  sum_e w_e x_e
    s.t. sum_{e incident to u} x_e <= capacity_u   for every user u
         x_e in {0, 1}                               (at most one intro per pair)
    """
    import pulp

    es = _clean(edges, min_weight)
    if not es:
        return Allocation("integer_program", [])
    prob = pulp.LpProblem("introductions", pulp.LpMaximize)
    x = {i: pulp.LpVariable(f"x_{i}", cat="Binary") for i in range(len(es))}
    prob += pulp.lpSum(es[i][2] * x[i] for i in x)
    incident: dict[Hashable, list[int]] = defaultdict(list)
    for i, (u, v, _) in enumerate(es):
        incident[u].append(i)
        incident[v].append(i)
    for node, idx in incident.items():
        cap = capacity if isinstance(capacity, int) else capacity.get(node, 1)
        prob += pulp.lpSum(x[i] for i in idx) <= cap
    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    out = [es[i] for i in x if (x[i].value() or 0) > 0.5]
    return Allocation("integer_program", sorted(out, key=lambda e: -e[2]))


def allocate(method: str, edges: list[Edge], slots: int = 1, min_weight: float = 0.0) -> Allocation:
    if method == "greedy":
        return greedy(edges, slots, min_weight)
    if method == "global":
        if slots == 1:
            return max_weight_matching(edges, min_weight)
        return integer_program(edges, slots, min_weight)
    if method == "ilp":
        return integer_program(edges, slots, min_weight)
    raise ValueError(f"unknown allocation method {method!r}")


BENCHMARK_EDGES: list[Edge] = [("A", "B", 0.42), ("A", "C", 0.39), ("B", "D", 0.38), ("C", "D", 0.05)]


def benchmark() -> dict:
    """The reproducible 4-node example. Totals are illustrative optimization
    scores (sums of edge weights), not predicted outcome counts."""
    g = greedy(BENCHMARK_EDGES)
    m = max_weight_matching(BENCHMARK_EDGES)
    ilp = integer_program(BENCHMARK_EDGES, 1)
    return {
        "label": "Illustrative optimization scores (sum of edge weights), one slot per person",
        "edges": [{"a": a, "b": b, "weight": w} for a, b, w in BENCHMARK_EDGES],
        "greedy": g.as_dict(),
        "global_matching": m.as_dict(),
        "integer_program": ilp.as_dict(),
    }


def blocking_pairs(edges: Iterable[Edge], alloc: Allocation) -> int:
    """Pairs who both score each other higher than what they were given: the
    instability a stable-matching rule (Gale-Shapley style) would rule out.
    With symmetric scores, greedy is stable but leaves value on the table;
    global matching maximizes the total and may leave a few blocking pairs."""
    partner: dict[Hashable, float] = defaultdict(float)
    chosen = set()
    for a, b, w in alloc.pairs:
        partner[a] = max(partner[a], w)
        partner[b] = max(partner[b], w)
        chosen.add(frozenset((a, b)))
    return sum(1 for a, b, w in edges if frozenset((a, b)) not in chosen and w > partner[a] and w > partner[b])
