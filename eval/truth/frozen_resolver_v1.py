"""Frozen occupation resolver for ground truth, version ``occupation-v1``.

It is deliberately simpler and stricter than the live
``wayfinder.ontology.titles.TitleResolver``:

1. exact match of the frozen-normalised title against the O*NET alias table;
2. the same, after stripping seniority tokens;
3. otherwise nothing. There is no fuzzy stage and no configurable threshold.

A title either names an O*NET occupation or it has no occupation-level truth. A title
that names several occupations ("Analyst") resolves to all of them; what counts as
correct then is ``truth.occupation_ambiguous`` (D-013).

The alias table arrives as data (``onet_soc_code``, ``title``, ``source``), so this
module imports nothing from ``wayfinder``. ``alias_digest`` identifies the alias data
it ran over, so a report records both the code version and the data version of its
ground truth. ``tests/test_truth.py`` pins this file's hash; add a v2 rather than
editing it.
"""

from __future__ import annotations

import hashlib

import pandas as pd

from eval.truth.normalize_v1 import normalize_title, strip_seniority

VERSION = "occupation-v1"
SOURCES = ("canonical", "alternate", "short", "reported")


class FrozenOccupationResolverV1:
    version = VERSION

    def __init__(self, occupation_titles: pd.DataFrame) -> None:
        rows = occupation_titles.loc[occupation_titles["source"].isin(SOURCES)]
        index: dict[str, set[str]] = {}
        for code, title in zip(rows["onet_soc_code"], rows["title"], strict=True):
            key = normalize_title(str(title))
            if key:
                index.setdefault(key, set()).add(str(code))
        self._index = {key: frozenset(codes) for key, codes in index.items()}
        payload = "\n".join(f"{k}\t{','.join(sorted(v))}" for k, v in sorted(self._index.items()))
        self.alias_digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    def resolve(self, title: str) -> frozenset[str]:
        norm = normalize_title(title)
        if not norm:
            return frozenset()
        if norm in self._index:
            return self._index[norm]
        stripped = strip_seniority(norm)
        if stripped != norm:
            return self._index.get(stripped, frozenset())
        return frozenset()
