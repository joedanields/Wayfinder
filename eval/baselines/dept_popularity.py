"""Baseline 2: same-department popularity.

Recommends the roles that people leaving the query's department most often moved
into before the cutoff, scored by share of those moves. "Department" is whatever
``baselines.department_source`` says (D-016): the recorded field, the SOC major group
of the title, or field-then-proxy.

With ``popularity_fallback: none`` (the default), a query whose department is unknown
or unseen gets no recommendations. With ``global``, it gets overall popularity
instead, which buys 100% coverage for this baseline and makes it a different baseline.
"""

from __future__ import annotations

from collections import Counter

from eval.protocol import Query, Recommendation, TrainData

Ranked = list[tuple[str, float]]


def _ranked(counts: Counter[str]) -> Ranked:
    total = sum(counts.values())
    shares = ((label, n / total) for label, n in counts.items())
    return sorted(shares, key=lambda ls: (-ls[1], ls[0]))


class DeptPopularity:
    name = "dept_popularity"

    def __init__(self, fallback: str = "none") -> None:
        if fallback not in ("none", "global"):
            raise ValueError(f"unknown popularity fallback {fallback!r}")
        self.fallback = fallback

    def fit(self, train: TrainData) -> None:
        t = train.transitions
        by_dept: dict[str, Counter[str]] = {}
        for dept, label in zip(t["from_department"], t["to_label"], strict=True):
            if isinstance(dept, str) and dept:
                by_dept.setdefault(dept, Counter())[label] += 1
        self._by_dept = {d: _ranked(c) for d, c in by_dept.items()}
        self._global = _ranked(Counter(t["to_label"])) if len(t) else []

    def recommend(self, query: Query, k: int) -> list[Recommendation]:
        ranked = self._by_dept.get(query.department) if query.department else None
        if ranked is None and self.fallback == "global":
            ranked = self._global
        return [Recommendation(label, score) for label, score in (ranked or [])[:k]]
