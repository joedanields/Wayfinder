"""Ranking metrics (CLAUDE.md evaluation contract, D-015).

Definitions, for a query with truth set R and shown ranked list L:

- precision@k = |L[:k] ∩ R| / k. With one true next role its maximum is 1/k
  (0.2 at k = 5). That is the standard definition, and the ceiling has to be quoted
  alongside any number.
- recall@k = |L[:k] ∩ R| / |R|. With one true role it equals hit@k.
- reciprocal rank = 1 / (position of the first element of R in L), or 0. MRR is its
  mean. L holds at most ``metrics.k_max`` items.
- covered = L is non-empty after the shown filter. Coverage is its mean.

Uncovered queries score 0 on every ranking metric in the headline numbers.
``precision_covered`` is reported separately, so a method that is precise on the few
people it covers cannot hide behind the average, and cannot hide its low coverage
behind the conditional number either.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from eval.protocol import Recommendation


@dataclass(frozen=True)
class QueryScore:
    precision: float
    recall: float
    rr: float
    covered: bool


def shown(
    recs: Sequence[Recommendation], current_label: str, min_score: float, k_max: int
) -> list[str]:
    """What the user would see: above threshold, not the current role, no duplicates."""
    out: list[str] = []
    seen: set[str] = set()
    for r in recs:
        if r.score > min_score and r.label != current_label and r.label not in seen:
            out.append(r.label)
            seen.add(r.label)
            if len(out) == k_max:
                break
    return out


def score_query(
    ranked: Sequence[str], truth: frozenset[str], precision_k: int, recall_k: int
) -> QueryScore:
    hits_p = sum(1 for label in ranked[:precision_k] if label in truth)
    hits_r = sum(1 for label in ranked[:recall_k] if label in truth)
    rr = next((1.0 / (i + 1) for i, label in enumerate(ranked) if label in truth), 0.0)
    return QueryScore(
        precision=hits_p / precision_k,
        recall=hits_r / len(truth) if truth else 0.0,
        rr=rr,
        covered=len(ranked) > 0,
    )


def bootstrap_ci(
    values: np.ndarray, n_boot: int, level: float, rng: np.random.Generator
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean. NaN bounds if there is nothing to resample."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n == 0 or n_boot == 0:
        return (float("nan"), float("nan"))
    means = np.empty(n_boot)
    chunk = max(1, 2_000_000 // n)
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        means[start : start + m] = values[rng.integers(0, n, size=(m, n))].mean(axis=1)
    alpha = (1.0 - level) / 2.0
    return (float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha)))
