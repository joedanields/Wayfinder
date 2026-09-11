from __future__ import annotations

import numpy as np
import pytest

from eval.metrics import bootstrap_ci, score_query, shown
from eval.protocol import Recommendation


def test_hit_at_rank_three() -> None:
    s = score_query(["a", "b", "c", "d", "e", "f"], frozenset({"c"}), 5, 10)
    assert s.precision == pytest.approx(0.2)  # 1 hit / k=5: the ceiling with one truth
    assert s.recall == 1.0
    assert s.rr == pytest.approx(1 / 3)
    assert s.covered


def test_hit_beyond_precision_k_but_within_recall_k() -> None:
    ranked = [f"x{i}" for i in range(7)] + ["t"]
    s = score_query(ranked, frozenset({"t"}), 5, 10)
    assert s.precision == 0.0
    assert s.recall == 1.0
    assert s.rr == pytest.approx(1 / 8)


def test_miss_and_empty() -> None:
    miss = score_query(["a", "b"], frozenset({"z"}), 5, 10)
    assert (miss.precision, miss.recall, miss.rr, miss.covered) == (0.0, 0.0, 0.0, True)
    empty = score_query([], frozenset({"z"}), 5, 10)
    assert (empty.precision, empty.recall, empty.rr, empty.covered) == (0.0, 0.0, 0.0, False)


def test_multiple_truths() -> None:
    s = score_query(["a", "b", "c"], frozenset({"a", "c", "q"}), 5, 10)
    assert s.precision == pytest.approx(2 / 5)
    assert s.recall == pytest.approx(2 / 3)
    assert s.rr == 1.0


def test_shown_applies_threshold_current_role_dedup_and_cap() -> None:
    recs = [
        Recommendation("current", 0.9),
        Recommendation("a", 0.8),
        Recommendation("a", 0.7),
        Recommendation("b", 0.0),  # not strictly above the threshold
        Recommendation("c", 0.5),
        Recommendation("d", 0.4),
    ]
    assert shown(recs, "current", 0.0, 10) == ["a", "c", "d"]
    assert shown(recs, "current", 0.0, 2) == ["a", "c"]
    assert shown(recs, "current", 0.45, 10) == ["a", "c"]


def test_bootstrap_ci_properties() -> None:
    rng = np.random.default_rng(0)
    assert bootstrap_ci(np.full(20, 0.3), 100, 0.95, rng) == pytest.approx((0.3, 0.3))
    values = np.random.default_rng(1).random(200)
    lo, hi = bootstrap_ci(values, 500, 0.95, np.random.default_rng(2))
    assert lo < values.mean() < hi
    again = bootstrap_ci(values, 500, 0.95, np.random.default_rng(2))
    assert (lo, hi) == again
    assert all(np.isnan(bootstrap_ci(np.array([]), 100, 0.95, rng)))
