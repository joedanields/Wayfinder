from __future__ import annotations

import math

import pandas as pd

from eval.protocol import EvalCase, Query, Recommendation
from eval.scoring import canonical_order, label_cases, outcome, rank_labels
from eval.truth import StrictTitle

R = Recommendation

LABELS = {"a": {"A"}, "b": {"B"}, "ab": {"A", "B"}, "c": {"C"}}


def label_of(role: str) -> frozenset[str]:
    return frozenset(LABELS.get(role, set()))


def test_canonical_order_breaks_ties_by_role() -> None:
    recs = [R("b", 1.0), R("a", 1.0), R("c", 2.0)]
    assert [r.role for r in canonical_order(recs)] == ["c", "a", "b"]


def test_rank_labels_expands_dedupes_and_drops_non_positive() -> None:
    recs = [R("a", 0.8), R("ab", 0.9), R("c", 0.7), R("b", 0.0)]
    ranked = rank_labels(recs, label_of, frozenset(), 10)
    assert [(label, score) for label, score, _ in ranked] == [("A", 0.9), ("B", 0.9), ("C", 0.7)]


def test_rank_labels_excludes_current_and_truncates() -> None:
    recs = [R("ab", 0.9), R("c", 0.7)]
    assert [x[0] for x in rank_labels(recs, label_of, frozenset({"A"}), 10)] == ["B", "C"]
    assert [x[0] for x in rank_labels(recs, label_of, frozenset(), 1)] == ["A"]


def test_rank_labels_skips_roles_a_definition_cannot_label() -> None:
    recs = [R("unknown", 0.9), R("c", 0.5)]
    assert [x[0] for x in rank_labels(recs, label_of, frozenset(), 10)] == ["C"]


def test_outcome() -> None:
    ranked = [("A", 0.9, frozenset()), ("B", 0.5, frozenset({"graph", "vector"}))]
    hit = outcome(ranked, frozenset({"B"}))
    assert (hit.n_items, hit.top_score, hit.hit_rank, hit.hit_score) == (2, 0.9, 1, 0.5)
    assert hit.hit_sources == "graph+vector"
    miss = outcome(ranked, frozenset({"Z"}))
    assert miss.hit_rank == -1 and math.isnan(miss.hit_score)
    empty = outcome([], frozenset({"Z"}))
    assert empty.n_items == 0 and math.isnan(empty.top_score)


def test_truth_alternatives_give_at_most_one_hit() -> None:
    ranked = [("A", 0.9, frozenset()), ("B", 0.5, frozenset())]
    assert outcome(ranked, frozenset({"A", "B"})).hit_rank == 0


def _case(pid: str, current: str, nxt: str) -> EvalCase:
    q = Query(pid, pid, pd.Timestamp("2018-01-01"), current, current.lower(), None, 1, (), (), 0)
    return EvalCase(q, nxt)


def test_label_cases_drops_per_definition_and_counts_people() -> None:
    cases = [
        _case("p1", "Accountant", "Senior Accountant"),
        _case("p2", "Accountant", "Accountant"),  # same label
        _case("p2", "Accountant", "Accountant"),  # thinned copy of the same person
        _case("p3", "Nurse", "..."),  # next title normalises to nothing
    ]
    kept, dropped = label_cases(cases, StrictTitle(), drop_same_label=True)
    assert [lc.case.query.person_id for lc in kept] == ["p1"]
    assert kept[0].truth == frozenset({"senior accountant"})
    assert dropped == {"no_truth_label": 1, "same_label_move": 1}
    kept_all, _ = label_cases(cases, StrictTitle(), drop_same_label=False)
    assert len(kept_all) == 3
