"""Department for a position (a baseline input, D-016).

Uses the recorded field, a proxy, or field-then-proxy. The proxy is the SOC major
group of the title under the *frozen* ground-truth resolver, prefixed ``soc:`` so it
cannot collide with a real department name. It is frozen, not live, so that the
same-department baseline does not change when Wayfinder's resolver changes. A title
whose occupations span several major groups gets no proxy department.
"""

from __future__ import annotations

from eval.truth import FrozenOccupationResolverV1

PROXY_PREFIX = "soc:"


class DepartmentResolver:
    def __init__(self, source: str, resolver: FrozenOccupationResolverV1 | None) -> None:
        if source not in ("field", "soc_major_group", "auto"):
            raise ValueError(f"unknown department_source {source!r}")
        if source != "field" and resolver is None:
            raise ValueError(f"department_source {source!r} needs the frozen resolver")
        self.source = source
        self.resolver = resolver
        self._cache: dict[str, str | None] = {}

    def _proxy(self, title: str) -> str | None:
        if title not in self._cache:
            groups = {code[:2] for code in self.resolver.resolve(title)} if self.resolver else set()
            self._cache[title] = f"{PROXY_PREFIX}{groups.pop()}" if len(groups) == 1 else None
        return self._cache[title]

    def __call__(self, department: str | None, title: str) -> str | None:
        if self.source == "field" or (self.source == "auto" and department):
            return department or None
        return self._proxy(title)
