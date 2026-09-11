"""The two correctness definitions every result is reported under (D-013).

- ``strict_title``: the recommended role is correct iff its frozen-normalised title is
  exactly the actual next title. No model is involved.
- ``occupation``: correct iff it resolves, under the frozen v1 resolver, to an
  occupation the actual next title resolves to.

A definition maps a title (or a role id, which is itself a normalised title) to a set
of labels. The set holds *acceptable alternatives* for the one actual next role, not
several correct answers. An empty set means the definition cannot label the title.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from typing import ClassVar, Literal

import pandas as pd

from eval.truth import normalize_v1
from eval.truth.frozen_resolver_v1 import FrozenOccupationResolverV1

Ambiguous = Literal["accept_any", "drop"]


def role_id(title: str) -> str | None:
    """The identity of a role across the harness: its frozen-normalised title."""
    return normalize_v1.normalize_title(title) or None


class CorrectnessDefinition(ABC):
    name: ClassVar[str]
    title: ClassVar[str]

    def __init__(self) -> None:
        self._cache: dict[str, frozenset[str]] = {}

    @property
    @abstractmethod
    def version(self) -> str: ...

    def label(self, title: str) -> frozenset[str]:
        if title not in self._cache:
            self._cache[title] = self._label(title)
        return self._cache[title]

    @abstractmethod
    def _label(self, title: str) -> frozenset[str]: ...


class StrictTitle(CorrectnessDefinition):
    name = "strict_title"
    title = "strict title match"

    @property
    def version(self) -> str:
        return normalize_v1.VERSION

    def _label(self, title: str) -> frozenset[str]:
        norm = normalize_v1.normalize_title(title)
        return frozenset({norm}) if norm else frozenset()


class FrozenOccupation(CorrectnessDefinition):
    name = "occupation"
    title = "occupation via frozen resolver"

    def __init__(self, resolver: FrozenOccupationResolverV1, ambiguous: Ambiguous) -> None:
        super().__init__()
        if ambiguous not in ("accept_any", "drop"):
            raise ValueError(f"unknown occupation_ambiguous {ambiguous!r}")
        self.resolver = resolver
        self.ambiguous = ambiguous

    @property
    def version(self) -> str:
        return self.resolver.version

    def _label(self, title: str) -> frozenset[str]:
        codes = self.resolver.resolve(title)
        if self.ambiguous == "drop" and len(codes) > 1:
            return frozenset()
        return codes


@dataclass(frozen=True)
class TruthDefinitions:
    strict: StrictTitle
    occupation: FrozenOccupation

    def __iter__(self) -> Iterator[CorrectnessDefinition]:
        return iter((self.strict, self.occupation))


def build_definitions(
    occupation_titles: pd.DataFrame, occupation_ambiguous: Ambiguous = "accept_any"
) -> TruthDefinitions:
    resolver = FrozenOccupationResolverV1(occupation_titles)
    return TruthDefinitions(StrictTitle(), FrozenOccupation(resolver, occupation_ambiguous))
