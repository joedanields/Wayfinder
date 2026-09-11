"""Baseline 3: BM25 over title text.

Each candidate role is one document: the distinct normalised titles of every training
position with that label. The query is the person's current title. This recommends
roles whose titles *look like* the current one. That is a strong baseline for
promotions and lateral moves between similar-sounding titles, and a weak one for
genuine role changes. It uses the same BM25 implementation as the title resolver.
"""

from __future__ import annotations

from eval.protocol import Query, Recommendation, TrainData
from wayfinder.text.bm25 import BM25Index
from wayfinder.text.normalize import normalize_title


class BM25Titles:
    name = "bm25_titles"

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b

    def fit(self, train: TrainData) -> None:
        pos = train.positions.dropna(subset=["label"])
        titles = pos.assign(norm=pos["title"].map(normalize_title)).drop_duplicates(
            ["label", "norm"]
        )
        docs = titles.groupby("label")["norm"].agg(lambda s: " ".join(s).split())
        self._labels = list(docs.index)
        self._index = BM25Index(list(docs), k1=self.k1, b=self.b)

    def recommend(self, query: Query, k: int) -> list[Recommendation]:
        tokens = normalize_title(query.current_title).split()
        return [Recommendation(self._labels[i], score) for i, score in self._index.top_k(tokens, k)]
