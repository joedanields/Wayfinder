from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest

from eval.metrics import bootstrap_ci, curve_thresholds, loosest, point_at

# Four queries: (top score, hit rank, hit score). Query 2 got no recommendations.
TOP = np.array([0.9, 0.5, np.nan, 0.2])
HIT_RANK = np.array([0, 3, -1, 7])
HIT_SCORE = np.array([0.9, 0.3, np.nan, 0.1])


def test_thresholds_start_at_zero_are_unique_and_ignore_nan() -> None:
    t = curve_thresholds(np.array([0.2, 0.5, 0.9, np.nan]), 3)
    assert t.tolist() == pytest.approx([0.0, 0.2, 0.5, 0.9])
    assert curve_thresholds(np.array([np.nan]), 5).tolist() == [0.0]


def test_loosest_point() -> None:
    p = point_at(TOP, HIT_RANK, HIT_SCORE, 0.0, 5, 10)
    assert (p.n, p.n_covered) == (4, 3)
    assert p.coverage == pytest.approx(0.75)
    # Hits within 5: queries 0 and 1 of the 3 covered.
    assert p.precision_covered == pytest.approx((2 / 3) / 5)
    assert p.recall_covered == pytest.approx(1.0)  # query 3's hit is at rank 7 < 10
    assert p.precision_all == pytest.approx(2 / 5 / 4)


def test_threshold_shows_only_the_prefix_scoring_at_least_tau() -> None:
    p = point_at(TOP, HIT_RANK, HIT_SCORE, 0.4, 5, 10)
    # Queries 0 and 1 are still covered, but query 1's hit scored 0.3 and is hidden.
    assert p.n_covered == 2
    assert p.coverage == pytest.approx(0.5)
    assert p.precision_covered == pytest.approx((1 / 2) / 5)


def test_coverage_never_increases_with_the_threshold() -> None:
    rng = np.random.default_rng(0)
    top = rng.random(200)
    ranks = rng.integers(-1, 20, 200)
    scores = np.where(ranks >= 0, top * rng.random(200), np.nan)
    covs = [point_at(top, ranks, scores, t, 5, 10).coverage for t in curve_thresholds(top, 21)]
    assert all(a >= b for a, b in pairwise(covs))


def test_loosest_ranking_metrics() -> None:
    m = loosest(HIT_RANK, 10)
    assert m["rr"].tolist() == pytest.approx([1.0, 0.25, 0.0, 1 / 8])
    assert m["recall"].tolist() == [1.0, 1.0, 0.0, 1.0]
    assert m["recall_kmax"].tolist() == [1.0, 1.0, 0.0, 1.0]


def test_bootstrap_ci_properties() -> None:
    rng = np.random.default_rng(0)
    assert bootstrap_ci(np.full(20, 0.3), 100, 0.95, rng) == pytest.approx((0.3, 0.3))
    values = np.random.default_rng(1).random(200)
    lo, hi = bootstrap_ci(values, 500, 0.95, np.random.default_rng(2))
    assert lo < values.mean() < hi
    assert bootstrap_ci(values, 500, 0.95, np.random.default_rng(2)) == (lo, hi)
    assert all(np.isnan(bootstrap_ci(np.array([]), 100, 0.95, rng)))
