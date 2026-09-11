"""Role labels (what counts as "the same role", D-013) and the department proxy (D-016).

Every method is scored in one shared label space. That space is part of the
definition of a correct prediction, so it is chosen by config and printed at the top
of every report.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from wayfinder.ontology.titles import TitleResolver
from wayfinder.text.normalize import normalize_title

NEEDS_RESOLVER = {"occupation", "soc_major_group"}
DEPARTMENT_PROXY_PREFIX = "soc:"


class Labeler(ABC):
    name: ClassVar[str]

    def __init__(self) -> None:
        self._cache: dict[str, str | None] = {}

    def label(self, title: str) -> str | None:
        if title not in self._cache:
            self._cache[title] = self._label(title)
        return self._cache[title]

    @abstractmethod
    def _label(self, title: str) -> str | None: ...


class NormalizedTitleLabeler(Labeler):
    """Two titles are the same role iff they normalise to the same string."""

    name = "normalized_title"

    def _label(self, title: str) -> str | None:
        return normalize_title(title) or None


class OccupationLabeler(Labeler):
    """Two titles are the same role iff they resolve to the same top O*NET occupation."""

    name = "occupation"

    def __init__(self, resolver: TitleResolver) -> None:
        super().__init__()
        self.resolver = resolver

    def _label(self, title: str) -> str | None:
        top = self.resolver.resolve(title).top
        return top.onet_soc_code if top else None


class MajorGroupLabeler(OccupationLabeler):
    """Same role iff same SOC major group (e.g. 15 = computer and mathematical)."""

    name = "soc_major_group"

    def _label(self, title: str) -> str | None:
        code = super()._label(title)
        return code[:2] if code else None


def make_labeler(strategy: str, resolver: TitleResolver | None) -> Labeler:
    if strategy == "normalized_title":
        return NormalizedTitleLabeler()
    if resolver is None:
        raise ValueError(f"label strategy {strategy!r} needs O*NET title resolution")
    if strategy == "occupation":
        return OccupationLabeler(resolver)
    if strategy == "soc_major_group":
        return MajorGroupLabeler(resolver)
    raise ValueError(f"unknown label strategy {strategy!r}")


class DepartmentResolver:
    """Department for a position: the recorded field, a proxy, or field-then-proxy.

    The proxy is the SOC major group of the title, prefixed ``soc:`` so that it can
    never collide with a real department name. Public career data rarely records
    departments, so without a proxy the same-department baseline would give nobody a
    recommendation. That would not be a fair comparison.
    """

    def __init__(self, source: str, resolver: TitleResolver | None) -> None:
        if source in ("soc_major_group", "auto") and resolver is None:
            raise ValueError(f"department_source {source!r} needs O*NET title resolution")
        self.source = source
        self._groups = MajorGroupLabeler(resolver) if resolver is not None else None

    def __call__(self, department: str | None, title: str) -> str | None:
        if self.source == "field" or (self.source == "auto" and department):
            return department or None
        group = self._groups.label(title) if self._groups else None
        return f"{DEPARTMENT_PROXY_PREFIX}{group}" if group else None
