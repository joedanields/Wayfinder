"""Job-title alias resolution: messy title -> distribution over O*NET occupations.

The resolution cascade stops at the first stage that produces a match:

1. ``exact``: the normalised title equals an O*NET title alias (canonical, alternate,
   short or reported, per ``titles.sources``).
2. ``seniority_stripped``: the same, after dropping seniority tokens ("Senior",
   "II", ...), which carry no occupation information.
3. ``fuzzy``: BM25 over the alias strings. It is accepted only if the best alias
   explains at least ``fuzzy_min_coverage`` of the query's idf mass, so titles made
   of unknown words resolve to nothing rather than to a guess.
4. ``none``.

The method is returned with the matches, because a title resolved by exact alias and
one resolved by fuzzy overlap are evidence of very different confidence. The profile
module will need to know which it got.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

from wayfinder.config import TitleConfig
from wayfinder.ingest.onet import OnetIR
from wayfinder.text.bm25 import BM25Index
from wayfinder.text.normalize import match_tokens, normalize_title, strip_seniority

Method = Literal["exact", "seniority_stripped", "fuzzy", "none"]


@dataclass(frozen=True)
class OccupationMatch:
    onet_soc_code: str
    title: str
    weight: float


@dataclass(frozen=True)
class TitleResolution:
    query: str
    normalized: str
    method: Method
    matches: tuple[OccupationMatch, ...]
    matched_alias: str | None = None
    coverage: float | None = None

    @property
    def top(self) -> OccupationMatch | None:
        return self.matches[0] if self.matches else None


class TitleResolver:
    def __init__(
        self, occupation_titles: pd.DataFrame, occupations: pd.DataFrame, config: TitleConfig
    ) -> None:
        self.config = config
        self._occ_title = dict(zip(occupations["onet_soc_code"], occupations["title"], strict=True))
        titles = occupation_titles.loc[occupation_titles["source"].isin(config.sources)]
        normed = titles.assign(alias=titles["title"].map(normalize_title))
        normed = normed[normed["alias"] != ""]
        counts = normed.groupby(["alias", "onet_soc_code"]).size()
        self._exact: dict[str, dict[str, int]] = {}
        for (alias, code), n in counts.items():
            self._exact.setdefault(alias, {})[code] = int(n)
        self._aliases = sorted(self._exact)
        self._alias_tokens = [match_tokens(a) for a in self._aliases]
        self._bm25 = BM25Index(self._alias_tokens, k1=config.bm25_k1, b=config.bm25_b)

    @classmethod
    def from_ir(cls, ir: OnetIR, config: TitleConfig) -> TitleResolver:
        return cls(ir.occupation_titles, ir.occupations, config)

    def resolve(self, title: str) -> TitleResolution:
        norm = normalize_title(title)
        if not norm:
            return TitleResolution(title, norm, "none", ())
        if norm in self._exact:
            return TitleResolution(title, norm, "exact", self._split(self._exact[norm]), norm)
        if self.config.strip_seniority:
            stripped = strip_seniority(norm)
            if stripped != norm and stripped in self._exact:
                matches = self._split(self._exact[stripped])
                return TitleResolution(title, norm, "seniority_stripped", matches, stripped)
        if self.config.fuzzy:
            return self._fuzzy(title, norm)
        return TitleResolution(title, norm, "none", ())

    def _split(self, occ_counts: dict[str, int]) -> tuple[OccupationMatch, ...]:
        if self.config.ambiguous == "uniform":
            raw = dict.fromkeys(occ_counts, 1.0)
        else:  # alias_count
            raw = {c: float(n) for c, n in occ_counts.items()}
        return self._matches(raw)

    def _matches(self, scores: dict[str, float]) -> tuple[OccupationMatch, ...]:
        total = sum(scores.values())
        ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return tuple(OccupationMatch(c, self._occ_title.get(c, c), s / total) for c, s in ordered)

    def _fuzzy(self, title: str, norm: str) -> TitleResolution:
        base = strip_seniority(norm) if self.config.strip_seniority else norm
        query = match_tokens(base)
        hits = self._bm25.top_k(query)
        if not hits:
            return TitleResolution(title, norm, "none", (), coverage=0.0)
        best_idx, best_score = hits[0]
        q = set(query)
        q_mass = sum(self._bm25.idf(t) for t in q)
        covered = sum(self._bm25.idf(t) for t in q & set(self._alias_tokens[best_idx]))
        coverage = covered / q_mass if q_mass > 0 else 0.0
        best_alias = self._aliases[best_idx]
        if coverage < self.config.fuzzy_min_coverage:
            return TitleResolution(title, norm, "none", (), best_alias, coverage)

        occ_score: dict[str, float] = {}
        floor = self.config.fuzzy_relative_cutoff * best_score
        for idx, score in hits:
            if score < floor:
                break
            for code in self._exact[self._aliases[idx]]:
                occ_score[code] = max(occ_score.get(code, 0.0), score)
        top = sorted(occ_score.items(), key=lambda kv: (-kv[1], kv[0]))
        top = top[: self.config.fuzzy_top_n]
        return TitleResolution(title, norm, "fuzzy", self._matches(dict(top)), best_alias, coverage)
