"""Candidate generation: the union of three strategies, fused into one ranked list.

The job here is *recall*, not precision. Retrieval hands roughly 100 candidates to a
reranker (phase 3); anything it misses can never be recommended, and anything it
includes can still be pushed down later.

The three strategies answer different questions, and each covers a case the others
miss (``retrieval.strategies`` can switch any of them off, which is how each one's
contribution gets measured):

- ``vector``: which roles need the skills this person has evidence for? Works for
  anyone with a profile vector, including one built only from a title.
- ``transition``: where did people in this role actually go? Works even when the
  skill vector is empty or wrong, and it is the only strategy grounded in observed
  behaviour rather than in O*NET's description of the work.
- ``seniority``: the obvious next rung of the same ladder (D-025). The transition
  graph cannot supply this when its nodes are occupations, because a promotion is a
  self-move there (D-019).

Every candidate records which strategies surfaced it and what each scored, so the
report can ask which strategy actually found the roles people moved into.

Fusion is reciprocal rank fusion by default (D-026): the three scores are a cosine, a
probability and a hand-set constant, which are not comparable, but their *ranks* are.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from wayfinder.config import RetrievalConfig
from wayfinder.graph.transition_graph import TransitionGraph
from wayfinder.profile.enrichment import SkillProfile
from wayfinder.retrieval.catalogue import RoleCatalogue
from wayfinder.text.normalize import normalize_title

VECTOR = "vector"
TRANSITION = "transition"
SENIORITY = "seniority"
STRATEGIES = (VECTOR, TRANSITION, SENIORITY)


@dataclass(frozen=True)
class Candidate:
    role_id: str
    score: float
    sources: frozenset[str]
    strategy_scores: dict[str, float] = field(default_factory=dict)
    strategy_ranks: dict[str, int] = field(default_factory=dict)


def fuse(ranked: dict[str, list[tuple[str, float]]], config: RetrievalConfig) -> list[Candidate]:
    """Combine per-strategy ranked lists (D-026). Ties break by role id."""
    scores: dict[str, float] = {}
    per_strategy: dict[str, dict[str, float]] = {}
    per_rank: dict[str, dict[str, int]] = {}
    for strategy, items in ranked.items():
        best = max((s for _, s in items), default=0.0)
        for rank, (role_id, score) in enumerate(items):
            per_strategy.setdefault(role_id, {})[strategy] = score
            per_rank.setdefault(role_id, {})[strategy] = rank
            if config.fusion == "rrf":
                scores[role_id] = scores.get(role_id, 0.0) + 1.0 / (config.rrf_k + rank + 1)
            else:  # max of each strategy's score, scaled by that strategy's best
                normalised = score / best if best > 0 else 0.0
                scores[role_id] = max(scores.get(role_id, 0.0), normalised)
    candidates = [
        Candidate(
            role_id=role_id,
            score=score,
            sources=frozenset(per_strategy[role_id]),
            strategy_scores=per_strategy[role_id],
            strategy_ranks=per_rank[role_id],
        )
        for role_id, score in scores.items()
    ]
    candidates.sort(key=lambda c: (-c.score, c.role_id))
    return candidates


class CandidateGenerator:
    def __init__(
        self,
        catalogue: RoleCatalogue,
        config: RetrievalConfig,
        transition_graph: TransitionGraph | None = None,
    ) -> None:
        self.catalogue = catalogue
        self.config = config
        self.transition_graph = transition_graph

    def _transition(self, current_role: str | None) -> list[tuple[str, float]]:
        if self.transition_graph is None or current_role is None:
            return []
        role = self.catalogue.role(current_role)
        node = role.node if role else None
        if node is None:
            return []
        out: list[tuple[str, float]] = []
        for successor, probability in self.transition_graph.successors(node):
            for role_id in sorted(self.catalogue.roles_for_node(successor)):
                out.append((role_id, probability))
            if len(out) >= self.config.graph_k:
                break
        return out[: self.config.graph_k]

    def generate(
        self,
        profile: SkillProfile,
        current_title: str,
        current_role: str | None = None,
        k: int | None = None,
    ) -> list[Candidate]:
        """``current_role`` is the catalogue id of the person's current role. The
        harness has it already; otherwise it is the normalised current title."""
        current_role = current_role or normalize_title(current_title) or None
        ranked: dict[str, list[tuple[str, float]]] = {}
        if VECTOR in self.config.strategies:
            ranked[VECTOR] = self.catalogue.similar(profile.vector, self.config.vector_k)
        if TRANSITION in self.config.strategies:
            ranked[TRANSITION] = self._transition(current_role)
        if SENIORITY in self.config.strategies:
            ranked[SENIORITY] = self.catalogue.adjacent_by_seniority(
                current_title, self.config.seniority_k
            )
        ranked = {strategy: items for strategy, items in ranked.items() if items}

        candidates = fuse(ranked, self.config)
        if self.config.exclude_current_role:
            candidates = [c for c in candidates if c.role_id != current_role]
        return candidates[: k or self.config.max_candidates]


def strategy_recall(candidates: Sequence[Candidate], wanted: str) -> dict[str, bool]:
    """Which strategies surfaced ``wanted``. Empty when no candidate matches."""
    for candidate in candidates:
        if candidate.role_id == wanted:
            return {strategy: strategy in candidate.sources for strategy in STRATEGIES}
    return {}
