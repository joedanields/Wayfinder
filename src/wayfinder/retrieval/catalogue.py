"""The catalogue of roles a person could move into, and how to find similar ones.

A role is a title that exists in the organisation, identified by its normalised title.
For each one the catalogue holds:

- the occupations it resolves to, with weights (D-005);
- its skill vector, from the title prior at ``retrieval.match_weighting`` (tf-idf by
  default, which is D-010's split: frequency to *build* a profile, distinctiveness to
  *match* one);
- its function key and seniority level (D-025);
- its node in the transition graph (D-019), so graph neighbours can be turned back
  into roles.

Similarity is cosine over the skill vectors, computed through an inverted index rather
than a roles x skills matrix. A real catalogue is thousands of roles over thousands of
skills, and a person's vector touches only a few hundred of them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from wayfinder.config import RetrievalConfig
from wayfinder.priors.title_prior import TitlePrior
from wayfinder.retrieval.seniority import parse_seniority

NodeFn = Callable[[str], str | None]


@dataclass(frozen=True)
class Role:
    role_id: str
    occupations: tuple[tuple[str, float], ...]
    function_key: str
    level: int
    node: str | None


class RoleCatalogue:
    def __init__(self, roles: Sequence[Role], prior: TitlePrior, config: RetrievalConfig) -> None:
        self.roles = list(roles)
        self.prior = prior
        self.config = config
        self.role_ids = [r.role_id for r in self.roles]
        self._index_of = {r.role_id: i for i, r in enumerate(self.roles)}
        self._skill_index = {s: i for i, s in enumerate(prior.skill_ids)}

        self._by_function: dict[str, list[int]] = {}
        self._by_node: dict[str, list[int]] = {}
        for i, role in enumerate(self.roles):
            self._by_function.setdefault(role.function_key, []).append(i)
            if role.node is not None:
                self._by_node.setdefault(role.node, []).append(i)

        # Inverted index: skill -> (role indices, values), plus each role's L2 norm.
        postings: dict[str, list[tuple[int, float]]] = {}
        norms = np.zeros(len(self.roles))
        for i, role in enumerate(self.roles):
            scored = prior.from_occupations(
                dict(role.occupations), weighting=config.match_weighting
            )
            total = 0.0
            for skill in scored:
                postings.setdefault(skill.skill_id, []).append((i, skill.score))
                total += skill.score**2
            norms[i] = np.sqrt(total)
        self._postings = {
            skill: (
                np.fromiter((i for i, _ in items), dtype=np.int64, count=len(items)),
                np.fromiter((v for _, v in items), dtype=float, count=len(items)),
            )
            for skill, items in postings.items()
        }
        self._norms = norms

    @classmethod
    def build(
        cls,
        role_ids: Sequence[str],
        resolver,
        prior: TitlePrior,
        config: RetrievalConfig,
        node_of: NodeFn | None = None,
    ) -> RoleCatalogue:
        roles = []
        for role_id in sorted(set(role_ids)):
            resolution = resolver.resolve(role_id)
            function_key, level = parse_seniority(role_id)
            roles.append(
                Role(
                    role_id=role_id,
                    occupations=tuple((m.onet_soc_code, m.weight) for m in resolution.matches),
                    function_key=function_key,
                    level=level,
                    node=node_of(role_id) if node_of else None,
                )
            )
        return cls(roles, prior, config)

    def role(self, role_id: str) -> Role | None:
        index = self._index_of.get(role_id)
        return self.roles[index] if index is not None else None

    def roles_for_node(self, node: str) -> list[str]:
        return [self.role_ids[i] for i in self._by_node.get(node, ())]

    def _query_values(self, vector: Mapping[str, float]) -> tuple[np.ndarray, np.ndarray]:
        skills, values = [], []
        for skill_id, value in vector.items():
            index = self._skill_index.get(skill_id)
            if index is None or value <= 0:
                continue
            weight = value * (
                self.prior.idf[index] if self.config.match_weighting == "tfidf" else 1.0
            )
            skills.append(skill_id)
            values.append(weight)
        return np.array(skills, dtype=object), np.array(values, dtype=float)

    def similar(self, vector: Mapping[str, float], k: int) -> list[tuple[str, float]]:
        """Cosine between a profile vector and every role vector, best first."""
        skills, values = self._query_values(vector)
        if not len(skills):
            return []
        scores = np.zeros(len(self.roles))
        for skill_id, value in zip(skills, values, strict=True):
            posting = self._postings.get(skill_id)
            if posting is None:
                continue
            indices, role_values = posting
            scores[indices] += value * role_values
        query_norm = float(np.sqrt((values**2).sum()))
        denominator = query_norm * self._norms
        with np.errstate(divide="ignore", invalid="ignore"):
            scores = np.where(denominator > 0, scores / denominator, 0.0)
        hits = np.flatnonzero(scores > 0)
        order = hits[np.lexsort((hits, -scores[hits]))][:k]
        return [(self.role_ids[i], float(scores[i])) for i in order]

    def adjacent_by_seniority(self, title: str, k: int) -> list[tuple[str, float]]:
        """Same function, one rung up or down (D-025). A step up scores higher."""
        function_key, level = parse_seniority(title)
        step = self.config.seniority_step
        out = []
        for i in self._by_function.get(function_key, ()):
            role = self.roles[i]
            distance = role.level - level
            if distance == 0 or abs(distance) > step:
                continue
            score = 1.0 if distance > 0 else self.config.seniority_down_weight
            if score > 0:
                out.append((role.role_id, score))
        out.sort(key=lambda pair: (-pair[1], pair[0]))
        return out[:k]
