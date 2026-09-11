"""Okapi BM25 over pre-tokenised documents.

Hand-written instead of adding ``rank_bm25``. It is thirty lines, the scoring formula
is something to be able to explain from memory, and the eval baseline and the title
resolver must share one implementation.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

import numpy as np


class BM25Index:
    def __init__(self, docs: Sequence[Sequence[str]], k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(docs)
        self.doc_len = np.array([len(d) for d in docs], dtype=float)
        self.avgdl = float(self.doc_len.mean()) if self.n_docs else 0.0
        postings: dict[str, dict[int, int]] = {}
        for i, doc in enumerate(docs):
            for token, count in Counter(doc).items():
                postings.setdefault(token, {})[i] = count
        self._postings = {
            t: (np.fromiter(p.keys(), dtype=np.int64), np.fromiter(p.values(), dtype=float))
            for t, p in postings.items()
        }

    def idf(self, token: str) -> float:
        """Lucene's non-negative BM25 idf. An unseen token gets the maximum (df = 0)."""
        df = len(self._postings[token][0]) if token in self._postings else 0
        return math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def scores(self, query: Sequence[str]) -> np.ndarray:
        out = np.zeros(self.n_docs, dtype=float)
        if self.n_docs == 0 or self.avgdl == 0:
            return out
        for token in set(query):
            if token not in self._postings:
                continue
            ids, tf = self._postings[token]
            norm = self.k1 * (1.0 - self.b + self.b * self.doc_len[ids] / self.avgdl)
            out[ids] += self.idf(token) * tf * (self.k1 + 1.0) / (tf + norm)
        return out

    def top_k(self, query: Sequence[str], k: int | None = None) -> list[tuple[int, float]]:
        """Documents with a positive score, best first; ties broken by document index."""
        s = self.scores(query)
        hits = np.flatnonzero(s > 0)
        order = hits[np.lexsort((hits, -s[hits]))]
        if k is not None:
            order = order[:k]
        return [(int(i), float(s[i])) for i in order]
