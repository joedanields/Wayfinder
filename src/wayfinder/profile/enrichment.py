"""Evidence-tiered enrichment: a thin profile becomes a skill vector plus a score.

This is the module the whole project hangs off. A skill vector is *assembled from
evidence of differing confidence*, not read off a document. Three tiers, in falling
confidence (weights are ``profile.tiers``, D-020):

1. ``explicit``: a skill string on the profile that resolves to a canonical skill.
   The strongest evidence there is, and the only tier a rich profile needs.
2. ``title_inferred``: P(skill | title) from the title prior. This is what a person
   with only a job title gets, and it is the reason the system works at all on thin
   profiles. It is discounted by how the title resolved (D-021): an exact alias is
   worth more than a fuzzy match.
3. ``graph_adjacent``: neighbours, in the skill co-occurrence graph, of skills the
   person already has evidence for (D-022). Weakest, and the easiest to overdo.

Each tier produces a strength in [0, 1] per skill. Several pieces of evidence inside
one tier combine by ``within_tier``; the tiers then combine by ``combine`` (D-023),
by default noisy-OR, which treats the tiers as independent observations of the same
underlying "has this skill".

The vector keeps its provenance: for every skill, what each tier contributed. A
recommendation that cannot be explained back to evidence is not much use to an
employee being told to change jobs.

Nothing here is tuned. The weights are provisional defaults for the author to set.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import pandas as pd

from wayfinder.config import ProfileConfig
from wayfinder.graph.skill_graph import SkillGraph
from wayfinder.ontology.skills import SkillOntology
from wayfinder.priors.title_prior import TitlePrior

EXPLICIT = "explicit"
TITLE_INFERRED = "title_inferred"
GRAPH_ADJACENT = "graph_adjacent"
TIERS = (EXPLICIT, TITLE_INFERRED, GRAPH_ADJACENT)


@dataclass(frozen=True)
class EvidenceSummary:
    """How much evidence there was, and how good it was."""

    mass: dict[str, float]  # per tier, the total strength before its confidence weight
    n_skill_strings: int
    n_resolved_strings: int
    unresolved_skills: tuple[str, ...]
    title_method: str  # exact | seniority_stripped | fuzzy | none
    confidence: float  # confidence-weighted average over the evidence mass
    support: float  # confidence-weighted total mass
    score: float  # the configured headline number (D-024)


@dataclass(frozen=True)
class SkillProfile:
    vector: dict[str, float]  # skill_id -> strength in [0, 1]
    provenance: dict[str, dict[str, float]]  # skill_id -> tier -> contribution
    evidence: EvidenceSummary
    config: ProfileConfig = field(repr=False, default_factory=ProfileConfig)

    def top(self, k: int | None = None) -> list[tuple[str, float]]:
        items = sorted(self.vector.items(), key=lambda kv: (-kv[1], kv[0]))
        return items[:k] if k is not None else items

    def as_frame(self, ontology: SkillOntology | None = None) -> pd.DataFrame:
        rows = []
        for skill_id, value in self.top():
            row = {"skill_id": skill_id, "value": value}
            if ontology is not None:
                row["name"] = ontology.name(skill_id)
            row |= {tier: self.provenance[skill_id].get(tier, 0.0) for tier in TIERS}
            rows.append(row)
        return pd.DataFrame(rows)


def _accumulate(into: dict[str, float], skill_id: str, strength: float, how: str) -> None:
    if strength <= 0:
        return
    current = into.get(skill_id, 0.0)
    into[skill_id] = max(current, strength) if how == "max" else min(current + strength, 1.0)


def _combine(contributions: Mapping[str, float], how: str) -> float:
    values = [v for v in contributions.values() if v > 0]
    if not values:
        return 0.0
    if how == "max":
        return max(values)
    if how == "sum":
        return min(sum(values), 1.0)
    product = 1.0
    for value in values:
        product *= 1.0 - value
    return 1.0 - product


class ProfileBuilder:
    """Builds skill vectors. The skill graph is optional: without it the
    graph-adjacent tier is simply empty, which is the ablation for D-022."""

    def __init__(
        self,
        ontology: SkillOntology,
        prior: TitlePrior,
        config: ProfileConfig,
        skill_graph: SkillGraph | None = None,
    ) -> None:
        self.ontology = ontology
        self.prior = prior
        self.config = config
        self.skill_graph = skill_graph

    def _explicit(self, skills: Iterable[str]) -> tuple[dict[str, float], list[str]]:
        found: dict[str, float] = {}
        unresolved: list[str] = []
        for raw in skills:
            resolved = self.ontology.resolve(raw)
            if not resolved:
                unresolved.append(raw)
                continue
            for skill_id, weight in resolved:
                _accumulate(found, skill_id, weight, self.config.within_tier)
        return found, unresolved

    def _title_inferred(self, title: str | None) -> tuple[dict[str, float], str]:
        if not title:
            return {}, "none"
        distribution = self.prior.skill_distribution(
            title, top_k=self.config.title_top_k, weighting=self.config.title_weighting
        )
        method = distribution.resolution.method
        confidence = self.config.title_method_confidence.get(method, 0.0)
        if not distribution.skills or confidence <= 0:
            return {}, method
        # Frequency scores are already "how strongly this occupation uses the skill",
        # in [0, 1]. tf-idf scores are unbounded, so they are scaled by the strongest.
        scale = 1.0
        if self.config.title_weighting == "tfidf":
            scale = max(s.score for s in distribution.skills)
        found: dict[str, float] = {}
        for scored in distribution.skills:
            strength = min(scored.score / scale, 1.0) * confidence
            _accumulate(found, scored.skill_id, strength, self.config.within_tier)
        return found, method

    def _graph_adjacent(self, tiers: Mapping[str, dict[str, float]]) -> dict[str, float]:
        if self.skill_graph is None:
            return {}
        seeds: dict[str, float] = {}
        for tier in self.config.graph_seed_tiers:
            for skill_id, strength in tiers.get(tier, {}).items():
                seeds[skill_id] = max(seeds.get(skill_id, 0.0), strength)
        found: dict[str, float] = {}
        for skill_id, strength in seeds.items():
            for neighbour, weight in self.skill_graph.neighbours(skill_id, self.config.graph_top_k):
                if weight <= self.config.graph_min_weight:
                    continue
                _accumulate(found, neighbour, strength * weight, self.config.within_tier)
        return found

    def _summary(
        self, tiers: Mapping[str, dict[str, float]], given: int, unresolved: Sequence[str],
        title_method: str,
    ) -> EvidenceSummary:  # fmt: skip
        weights = self.config.tiers.model_dump()
        mass = {tier: float(sum(tiers.get(tier, {}).values())) for tier in TIERS}
        total = sum(mass.values())
        support = sum(weights[tier] * mass[tier] for tier in TIERS)
        confidence = support / total if total > 0 else 0.0
        if self.config.evidence_score == "saturating":
            score = 1.0 - math.exp(-support / self.config.evidence_scale)
        else:
            score = confidence
        return EvidenceSummary(
            mass=mass,
            n_skill_strings=given,
            n_resolved_strings=given - len(unresolved),
            unresolved_skills=tuple(unresolved),
            title_method=title_method,
            confidence=confidence,
            support=support,
            score=score,
        )

    def build(self, skills: Sequence[str] = (), title: str | None = None) -> SkillProfile:
        skills = list(skills)
        explicit, unresolved = self._explicit(skills)
        inferred, title_method = self._title_inferred(title)
        tiers = {EXPLICIT: explicit, TITLE_INFERRED: inferred}
        tiers[GRAPH_ADJACENT] = self._graph_adjacent(tiers)

        weights = self.config.tiers.model_dump()
        provenance: dict[str, dict[str, float]] = {}
        for tier in TIERS:
            weight = weights[tier]
            if weight <= 0:
                continue
            for skill_id, strength in tiers[tier].items():
                contribution = weight * strength
                if contribution > 0:
                    provenance.setdefault(skill_id, {})[tier] = contribution
        vector = {
            skill_id: _combine(contributions, self.config.combine)
            for skill_id, contributions in provenance.items()
        }
        vector = {k: v for k, v in vector.items() if v > 0}
        summary = self._summary(tiers, len(skills), unresolved, title_method)
        return SkillProfile(vector, provenance, summary, self.config)
