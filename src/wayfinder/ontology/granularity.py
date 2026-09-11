"""Skill-vocabulary granularity strategies (DECISIONS.md D-001).

A strategy turns the full catalogue into (a) the vocabulary of skills that vectors are
built over and (b) a projection from any catalogue node into that vocabulary. All three
share one interface, so everything downstream is written against ``project`` and
``vocabulary`` and never checks which strategy is active.

- ``coarse``: O*NET-level only. Elements and commodities are skills. A specific tool
  collapses into its commodity, so "Python" and "Java" become the same skill.
- ``fine``: flat posting-level vocabulary. Every element, commodity and example is an
  independent skill with no links, so "Python" and "Java" share nothing.
- ``two_level``: both levels, linked. Evidence for an example also credits its
  commodity with weight ``parent_propagation``. "Python" and "Java" then match
  exactly on themselves and partially through their shared commodity.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import pandas as pd

from wayfinder.frames import with_object_strings
from wayfinder.ontology.catalogue import Catalogue

Projection = list[tuple[str, float]]

VOCAB_COLUMNS = ["skill_id", "name", "kind", "domain", "granule", "parent_id"]


class GranularityStrategy(ABC):
    name: ClassVar[str]

    def __init__(self, catalogue: Catalogue) -> None:
        self.catalogue = catalogue
        self._kind: dict[str, str] = dict(
            zip(catalogue.nodes["key"], catalogue.nodes["kind"], strict=True)
        )
        self._parents: dict[str, Projection] = {}
        for child, parent, weight in catalogue.links.itertuples(index=False):
            self._parents.setdefault(child, []).append((parent, float(weight)))
        for plist in self._parents.values():
            plist.sort(key=lambda pw: (-pw[1], pw[0]))

    @abstractmethod
    def vocabulary(self) -> pd.DataFrame:
        """One row per skill in this vocabulary, with columns ``VOCAB_COLUMNS``."""

    @abstractmethod
    def _project_known(self, key: str, kind: str) -> Projection: ...

    def project(self, key: str) -> Projection:
        """Map a catalogue node to weighted vocabulary skills.

        Every returned id is in ``vocabulary()``. Raises ``KeyError`` for unknown keys.
        """
        if key not in self._kind:
            raise KeyError(f"{key!r} is not in the skill catalogue")
        return self._project_known(key, self._kind[key])

    def primary_parent(self, key: str) -> str | None:
        parents = self._parents.get(key)
        return parents[0][0] if parents else None

    def _frame(self, nodes: pd.DataFrame, granule: pd.Series, parent: pd.Series) -> pd.DataFrame:
        frame = pd.DataFrame(
            {
                "skill_id": nodes["key"].to_numpy(),
                "name": nodes["name"].to_numpy(),
                "kind": nodes["kind"].to_numpy(),
                "domain": nodes["domain"].to_numpy(),
                "granule": granule.to_numpy(),
                "parent_id": parent.to_numpy(),
            }
        )
        return with_object_strings(frame)


class CoarseStrategy(GranularityStrategy):
    name = "coarse"

    def vocabulary(self) -> pd.DataFrame:
        nodes = self.catalogue.nodes
        nodes = nodes.loc[nodes["kind"].isin(["element", "commodity"])]
        none = pd.Series([None] * len(nodes), dtype=object)
        return self._frame(nodes, pd.Series(["family"] * len(nodes)), none)

    def _project_known(self, key: str, kind: str) -> Projection:
        if kind == "example":
            return list(self._parents.get(key, []))
        return [(key, 1.0)]


class FineStrategy(GranularityStrategy):
    name = "fine"

    def vocabulary(self) -> pd.DataFrame:
        nodes = self.catalogue.nodes
        none = pd.Series([None] * len(nodes), dtype=object)
        return self._frame(nodes, pd.Series(["flat"] * len(nodes)), none)

    def _project_known(self, key: str, kind: str) -> Projection:
        return [(key, 1.0)]


class TwoLevelStrategy(GranularityStrategy):
    name = "two_level"

    def __init__(self, catalogue: Catalogue, parent_propagation: float = 1.0) -> None:
        if not 0.0 <= parent_propagation <= 1.0:
            raise ValueError("parent_propagation must be in [0, 1]")
        super().__init__(catalogue)
        self.parent_propagation = parent_propagation

    def vocabulary(self) -> pd.DataFrame:
        nodes = self.catalogue.nodes
        granule = nodes["kind"].map(lambda k: "specific" if k == "example" else "family")
        # Built from a list, not .map(), so missing parents stay None rather than NaN.
        parent = pd.Series([self.primary_parent(k) for k in nodes["key"]], dtype=object)
        return self._frame(nodes, granule, parent)

    def _project_known(self, key: str, kind: str) -> Projection:
        if kind != "example":
            return [(key, 1.0)]
        out = [(key, 1.0)]
        out += [
            (parent, w * self.parent_propagation)
            for parent, w in self._parents.get(key, [])
            if w * self.parent_propagation > 0
        ]
        return out


STRATEGIES: dict[str, type[GranularityStrategy]] = {
    s.name: s for s in (CoarseStrategy, FineStrategy, TwoLevelStrategy)
}


def make_strategy(
    name: str, catalogue: Catalogue, parent_propagation: float = 1.0
) -> GranularityStrategy:
    if name not in STRATEGIES:
        raise ValueError(f"unknown granularity {name!r}; choose from {sorted(STRATEGIES)}")
    if name == "two_level":
        return TwoLevelStrategy(catalogue, parent_propagation)
    return STRATEGIES[name](catalogue)
