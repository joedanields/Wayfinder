from __future__ import annotations

import math

import numpy as np
import pytest

from wayfinder.text.bm25 import BM25Index

DOCS = [
    ["software", "engineer"],
    ["software", "developer"],
    ["staff", "nurse"],
    ["senior", "software", "engineer", "manager"],
    ["accountant"],
]


def test_exact_doc_scores_highest() -> None:
    idx = BM25Index(DOCS)
    top = idx.top_k(["software", "engineer"])
    assert top[0][0] == 0
    # The longer document with the same terms scores lower (length normalisation).
    assert dict(top)[0] > dict(top)[3]


def test_zero_score_docs_excluded() -> None:
    idx = BM25Index(DOCS)
    assert {i for i, _ in idx.top_k(["nurse"])} == {2}
    assert idx.top_k(["unknown"]) == []
    assert idx.top_k([]) == []


def test_rare_terms_weigh_more() -> None:
    idx = BM25Index(DOCS)
    assert idx.idf("accountant") > idx.idf("software")
    assert idx.idf("never-seen") == pytest.approx(math.log(1 + (5 + 0.5) / 0.5))


def test_scores_match_formula() -> None:
    idx = BM25Index(DOCS, k1=1.2, b=0.75)
    avgdl = np.mean([len(d) for d in DOCS])
    idf = math.log(1 + (5 - 1 + 0.5) / (1 + 0.5))
    expected = idf * 1 * 2.2 / (1 + 1.2 * (1 - 0.75 + 0.75 * 1 / avgdl))
    assert idx.scores(["accountant"])[4] == pytest.approx(expected)


def test_top_k_truncates_and_breaks_ties_by_index() -> None:
    idx = BM25Index([["a"], ["a"], ["a"]])
    assert [i for i, _ in idx.top_k(["a"], k=2)] == [0, 1]


def test_empty_corpus() -> None:
    idx = BM25Index([])
    assert idx.top_k(["a"]) == []
    assert idx.scores(["a"]).shape == (0,)
