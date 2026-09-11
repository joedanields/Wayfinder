"""Metrics over per-query outcomes (CLAUDE.md evaluation contract, D-015).

Every metric comes from three numbers per (definition, method, query): ``top_score``,
``hit_rank`` and ``hit_score`` (see ``eval.scoring``). Truth is a set of *acceptable*
labels for the one actual next role, so a query has at most one hit.

At a threshold τ, the shown list is the prefix of items scoring at least τ:

- covered(τ) = top_score >= τ
- hit@k(τ) = 0 <= hit_rank < k and hit_score >= τ
- precision@k(τ) = hit@k(τ) / k. Its ceiling is 1/k: 0.2 at k = 5.
- recall@k(τ) = hit@k(τ)

τ = 0 is the loosest threshold, where everything a method outputs is shown. MRR is
reported only there.

Coverage is a curve, not a number. Its thresholds are quantiles of each method's own
per-query top scores. Raw scores are not comparable across methods, but coverage is,
so methods are compared at *matched coverage* (see ``eval.report``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def curve_thresholds(top_scores: np.ndarray, n_points: int) -> np.ndarray:
    """0 (show everything) plus ``n_points`` quantiles of the finite top scores."""
    top_scores = np.asarray(top_scores, dtype=float)
    finite = top_scores[np.isfinite(top_scores)]
    quantiles = np.quantile(finite, np.linspace(0.0, 1.0, n_points)) if finite.size else []
    return np.unique(np.concatenate([[0.0], quantiles]))


def masks(
    top: np.ndarray, hit_rank: np.ndarray, hit_score: np.ndarray, tau: float, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """(covered, hit within k) per query at threshold ``tau``."""
    covered = np.nan_to_num(top, nan=-np.inf) >= tau
    hit = (hit_rank >= 0) & (hit_rank < k) & (np.nan_to_num(hit_score, nan=-np.inf) >= tau)
    return covered, hit


@dataclass(frozen=True)
class CurvePoint:
    n: int
    n_covered: int
    coverage: float
    precision_covered: float
    recall_covered: float
    precision_all: float


def point_at(
    top: np.ndarray,
    hit_rank: np.ndarray,
    hit_score: np.ndarray,
    tau: float,
    precision_k: int,
    recall_k: int,
) -> CurvePoint:
    covered, hit_p = masks(top, hit_rank, hit_score, tau, precision_k)
    _, hit_r = masks(top, hit_rank, hit_score, tau, recall_k)
    n, nc = len(top), int(covered.sum())
    nan = float("nan")
    return CurvePoint(
        n=n,
        n_covered=nc,
        coverage=nc / n if n else nan,
        precision_covered=float(hit_p[covered].mean()) / precision_k if nc else nan,
        recall_covered=float(hit_r[covered].mean()) if nc else nan,
        precision_all=float(hit_p.sum()) / precision_k / n if n else nan,
    )


def loosest(hit_rank: np.ndarray, recall_k: int) -> dict[str, np.ndarray]:
    """Per-query ranking metrics at τ = 0, over all queries (uncovered score 0)."""
    hit = hit_rank >= 0
    return {
        "rr": np.where(hit, 1.0 / np.maximum(hit_rank + 1, 1), 0.0),
        "recall": (hit & (hit_rank < recall_k)).astype(float),
        "recall_kmax": hit.astype(float),
    }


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
