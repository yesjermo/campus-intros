"""Expected value of information for choosing the next question.

Domain-agnostic: the caller supplies the items being ranked (people, plans,
posts), a score function on ONE outcome scale, and a function that applies an
answer's updates to the current state.

    question_value = E_a[ max_i f(i, s_a) ]          expected best score after the answer
                   - E_a[ f(r0, s_a) ]                keep the current recommendation r0,
                                                      scored under the SAME answer scenarios
                   - cost(question)

r0 is the item that is best under the current state. Because both expectations
use the same scenarios and the same probabilities, the gross gain is never
negative; the cost and the minimum-gain threshold decide whether to ask.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Hashable, Iterable, Mapping, Sequence

SKIP = "skip"


@dataclass(frozen=True)
class Answer:
    key: str
    label: str
    updates: Mapping[str, Any]  # empty for a skip: the state is unchanged
    prior: float


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    target: str  # which ranking it can change, e.g. "person" or "plan"
    field: str  # the preference field it fills
    answers: tuple[Answer, ...]
    cost: float | None = None  # None -> use the configured default

    def answer(self, key: str) -> Answer:
        for a in self.answers:
            if a.key == key:
                return a
        raise KeyError(f"{self.id} has no answer {key!r}")


@dataclass
class AnswerScenario:
    answer: str
    probability: float
    best_item: Hashable | None
    best_score: float
    current_item_score: float

    @property
    def gain(self) -> float:
        return self.best_score - self.current_item_score


@dataclass
class QuestionValue:
    question_id: str
    text: str
    target: str
    current_item: Hashable | None
    current_score: float
    expected_best: float
    expected_keep: float
    cost: float
    scenarios: list[AnswerScenario] = field(default_factory=list)
    probability_source: str = "prior"

    @property
    def gross_gain(self) -> float:
        return self.expected_best - self.expected_keep

    @property
    def value(self) -> float:
        return self.gross_gain - self.cost

    def as_dict(self) -> dict:
        return {
            "question_id": self.question_id,
            "text": self.text,
            "target": self.target,
            "current_item": self.current_item,
            "current_score": round(self.current_score, 4),
            "expected_best": round(self.expected_best, 4),
            "expected_keep": round(self.expected_keep, 4),
            "gross_gain": round(self.gross_gain, 4),
            "cost": round(self.cost, 4),
            "value": round(self.value, 4),
            "probability_source": self.probability_source,
            "scenarios": [
                {
                    "answer": s.answer,
                    "probability": round(s.probability, 4),
                    "best_item": s.best_item,
                    "best_score": round(s.best_score, 4),
                    "current_item_score": round(s.current_item_score, 4),
                    "gain": round(s.gain, 4),
                }
                for s in self.scenarios
            ],
        }


@dataclass
class Decision:
    ask: QuestionValue | None
    breakdown: list[QuestionValue]
    min_gain: float
    reason: str

    def as_dict(self) -> dict:
        return {
            "ask": self.ask.question_id if self.ask else None,
            "ask_text": self.ask.text if self.ask else None,
            "min_gain": self.min_gain,
            "reason": self.reason,
            "breakdown": [q.as_dict() for q in self.breakdown],
        }


def answer_probabilities(
    question: Question,
    logged_counts: Mapping[str, int] | None = None,
    min_count: int = 30,
    prior_strength: float = 10.0,
) -> tuple[dict[str, float], str]:
    """Configured priors until enough answers are logged, then a Dirichlet
    posterior mean (counts + prior_strength * prior) / (n + prior_strength)."""
    total_prior = sum(a.prior for a in question.answers) or 1.0
    priors = {a.key: a.prior / total_prior for a in question.answers}
    counts = {k: int((logged_counts or {}).get(k, 0)) for k in priors}
    n = sum(counts.values())
    if n < min_count:
        return priors, "prior"
    probs = {k: (counts[k] + prior_strength * priors[k]) / (n + prior_strength) for k in priors}
    return probs, f"logged (n={n})"


def _argmax(scores: Mapping[Hashable, float]) -> tuple[Hashable | None, float]:
    if not scores:
        return None, 0.0
    # deterministic tie-break on the item key
    best = max(sorted(scores, key=str), key=lambda k: scores[k])
    return best, scores[best]


def question_value(
    question: Question,
    state: Any,
    items: Sequence[Hashable],
    score: Callable[[Hashable, Any], float],
    apply_answer: Callable[[Any, Mapping[str, Any]], Any],
    probabilities: Mapping[str, float],
    cost: float,
    probability_source: str = "prior",
) -> QuestionValue:
    current = {i: score(i, state) for i in items}
    r0, r0_score = _argmax(current)
    scenarios: list[AnswerScenario] = []
    for a in question.answers:
        p = probabilities.get(a.key, 0.0)
        s_a = state if not a.updates else apply_answer(state, a.updates)
        scored = current if s_a is state else {i: score(i, s_a) for i in items}
        best, best_score = _argmax(scored)
        keep = scored[r0] if r0 is not None else 0.0
        scenarios.append(AnswerScenario(a.key, p, best, best_score, keep))
    return QuestionValue(
        question_id=question.id,
        text=question.text,
        target=question.target,
        current_item=r0,
        current_score=r0_score,
        expected_best=sum(s.probability * s.best_score for s in scenarios),
        expected_keep=sum(s.probability * s.current_item_score for s in scenarios),
        cost=cost,
        scenarios=scenarios,
        probability_source=probability_source,
    )


def select_question(values: Iterable[QuestionValue], min_gain: float) -> Decision:
    ranked = sorted(values, key=lambda q: q.value, reverse=True)
    if not ranked:
        return Decision(None, [], min_gain, "no open questions: every field is already known")
    top = ranked[0]
    if top.value >= min_gain:
        return Decision(top, ranked, min_gain, f"asking: net value {top.value:.3f} >= threshold {min_gain:.3f}")
    return Decision(
        None,
        ranked,
        min_gain,
        f"skipping: best net value {top.value:.3f} is below threshold {min_gain:.3f}",
    )
