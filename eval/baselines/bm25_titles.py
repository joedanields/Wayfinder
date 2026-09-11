"""Baseline 3: BM25 over title text.

Each candidate role is one document: its frozen-normalised title. The query is the
person's current title, normalised by the same frozen rules. This recommends roles
whose titles *look like* the current one. That is strong for promotions and lateral
moves between similar-sounding titles, and weak for genuine role changes.
Tokenisation uses the frozen ground-truth normaliser, so this baseline does not move
when Wayfinder's normalisation changes. The BM25 formula is the shared one.
"""

from __future__ import annotations

from eval.protocol import Query, Recommendation, TrainData
from eval.truth.normalize_v1 import normalize_title
from wayfinder.text.bm25 import BM25Index


class BM25Titles:
    name = "bm25_titles"

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b

    def fit(self, train: TrainData) -> None:
        self._roles = sorted(train.candidate_roles)
        self._index = BM25Index([role.split() for role in self._roles], k1=self.k1, b=self.b)

    def recommend(self, query: Query, k: int) -> list[Recommendation]:
        tokens = normalize_title(query.current_title).split()
        return [Recommendation(self._roles[i], s) for i, s in self._index.top_k(tokens, k)]
