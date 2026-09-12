"""The first Wayfinder model, wired into the harness (phase 2, retrieval only).

This is the adapter: the only place in the harness that imports the system under test.
Everything else, ground truth included, stays independent of it (D-013).

What it does, per query:

1. Build an evidence-tiered skill vector from whatever the person has (explicit
   skills, their title, the skill graph).
2. Generate candidates from the union of vector similarity, transition-graph
   neighbours and the seniority heuristic.
3. Return them with the strategies that surfaced each one, so the report can show
   which strategy found the roles people actually moved into.

There is **no reranker yet**: the returned order is the retrieval fusion order
(D-026). This model exists to prove the plumbing and to make the thin-profile
behaviour visible, not to be good.

Everything it learns comes from ``TrainData``, which holds nothing after the cutoff.
The transition graph refuses late moves itself (D-019), so that guard is enforced
twice.
"""

from __future__ import annotations

import pandas as pd

from eval.protocol import Query, Recommendation, TrainData
from wayfinder.config import WayfinderConfig
from wayfinder.graph import SkillGraph, TransitionGraph, make_node_fn
from wayfinder.ingest.onet import OnetIR
from wayfinder.ontology.titles import TitleResolver
from wayfinder.priors.title_prior import TitlePrior
from wayfinder.profile import ProfileBuilder
from wayfinder.retrieval import CandidateGenerator, RoleCatalogue

MOVE_COLUMNS = ["person_id", "from_title", "to_title", "move_date"]


class WayfinderV0:
    name = "wayfinder"

    def __init__(self, ir: OnetIR, config: WayfinderConfig) -> None:
        self.ir = ir
        self.config = config

    def fit(self, train: TrainData) -> None:
        cfg = self.config
        self.prior = TitlePrior.build(self.ir, cfg)
        self.resolver = TitleResolver.from_ir(self.ir, cfg.titles)
        self.skill_graph = SkillGraph.build(
            self.prior.profiles, self.prior.ontology.vocabulary, cfg.graph.skill
        )
        node_of = make_node_fn(cfg.graph.transition, self.resolver)
        moves = (
            train.transitions[MOVE_COLUMNS]
            if len(train.transitions)
            else pd.DataFrame(columns=MOVE_COLUMNS)
        )
        self.transition_graph = TransitionGraph.build(
            moves, node_of, train.cutoff, cfg.graph.transition
        )
        self.catalogue = RoleCatalogue.build(
            sorted(train.candidate_roles), self.resolver, self.prior, cfg.retrieval, node_of
        )
        self.builder = ProfileBuilder(
            self.prior.ontology, self.prior, cfg.profile, self.skill_graph
        )
        self.generator = CandidateGenerator(self.catalogue, cfg.retrieval, self.transition_graph)

    def recommend(self, query: Query, k: int) -> list[Recommendation]:
        profile = self.builder.build(query.skills, query.current_title)
        candidates = self.generator.generate(
            profile,
            query.current_title,
            current_role=query.current_role,
            # The model keeps to its own candidate budget (D-026); the harness
            # truncates again after mapping roles into label space.
            k=min(k, self.config.retrieval.max_candidates),
        )
        return [Recommendation(c.role_id, c.score, c.sources) for c in candidates]
