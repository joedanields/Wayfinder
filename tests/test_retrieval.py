from __future__ import annotations

import pandas as pd
import pytest

from wayfinder.config import (
    RetrievalConfig,
    SkillGraphConfig,
    TransitionGraphConfig,
    WayfinderConfig,
)
from wayfinder.graph import SkillGraph, TransitionGraph, make_node_fn, moves_from_positions
from wayfinder.ingest.onet import OnetIR
from wayfinder.ontology.titles import TitleResolver
from wayfinder.priors.title_prior import TitlePrior
from wayfinder.profile import ProfileBuilder
from wayfinder.retrieval import (
    SENIORITY,
    STRATEGIES,
    TRANSITION,
    VECTOR,
    CandidateGenerator,
    RoleCatalogue,
    fuse,
    parse_seniority,
    strategy_recall,
)

ROLES = [
    "software engineer",
    "senior software engineer",
    "data scientist",
    "systems analyst",
    "management consultant",
    "marketing manager",
    "accountant",
    "customer service representative",
    "registered nurse",
]
POSITIONS = pd.DataFrame(
    {
        "person_id": ["a", "a", "b", "b", "c", "c"],
        "title": [
            "Software Engineer", "Data Scientist", "Software Engineer", "Systems Analyst",
            "Customer Service Representative", "Marketing Manager",
        ],
        "start_date": pd.to_datetime(
            ["2010-01-01", "2013-01-01", "2011-01-01", "2014-01-01", "2012-01-01", "2015-01-01"]
        ),
    }
)  # fmt: skip
CUTOFF = pd.Timestamp("2018-01-01")


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Software Engineer", ("software engineer", 2)),
        ("Sr. Software Engineer", ("software engineer", 3)),
        ("Software Engineer II", ("software engineer", 3)),
        ("Junior Software Engineer", ("software engineer", 1)),
        ("Entry Level Analyst", ("analyst", 1)),
        ("Engineering Manager", ("engineering manager", 2)),  # manager names a function
        ("Senior", ("senior", 3)),  # nothing but a rank word: it becomes the function
        # Known conflict (D-025): O*NET treats "Staff Nurse"/"Staff Accountant" as
        # occupation names, while the ladder reads "staff" as a rank.
        ("Staff Accountant", ("accountant", 4)),
    ],
)
def test_parse_seniority(title: str, expected: tuple[str, int]) -> None:
    assert parse_seniority(title) == expected


@pytest.fixture(scope="module")
def wayfinder(onet_ir: OnetIR):
    """Prior, resolver, graphs, catalogue and generator over the fixture."""
    cfg = WayfinderConfig()
    prior = TitlePrior.build(onet_ir, cfg)
    resolver = TitleResolver.from_ir(onet_ir, cfg.titles)
    skill_graph = SkillGraph.build(
        prior.profiles, prior.ontology.vocabulary, SkillGraphConfig(min_support=1)
    )
    node_of = make_node_fn(TransitionGraphConfig(), resolver)
    transitions = TransitionGraph.build(
        moves_from_positions(POSITIONS, CUTOFF), node_of, CUTOFF, TransitionGraphConfig()
    )
    catalogue = RoleCatalogue.build(ROLES, resolver, prior, cfg.retrieval, node_of)
    builder = ProfileBuilder(prior.ontology, prior, cfg.profile, skill_graph)
    return {
        "prior": prior,
        "resolver": resolver,
        "catalogue": catalogue,
        "transitions": transitions,
        "builder": builder,
        "config": cfg,
    }


def generator(wayfinder, **kwargs) -> CandidateGenerator:
    config = RetrievalConfig(**kwargs)
    catalogue = RoleCatalogue.build(
        ROLES,
        wayfinder["resolver"],
        wayfinder["prior"],
        config,
        make_node_fn(TransitionGraphConfig(), wayfinder["resolver"]),
    )
    return CandidateGenerator(catalogue, config, wayfinder["transitions"])


# -------------------------------------------------------------------- catalogue


def test_catalogue_resolves_roles(wayfinder) -> None:
    catalogue = wayfinder["catalogue"]
    role = catalogue.role("senior software engineer")
    assert role is not None
    assert role.function_key == "software engineer" and role.level == 3
    assert role.occupations[0][0] == "15-1252.00"
    assert role.node == "15-1252.00"
    assert catalogue.role("no such role") is None


def test_vector_similarity_ranks_related_roles(wayfinder) -> None:
    profile = wayfinder["builder"].build(["Python", "SQL"], "Software Engineer")
    similar = wayfinder["catalogue"].similar(profile.vector, k=5)
    assert similar
    assert {role for role, _ in similar[:3]} & {"software engineer", "senior software engineer"}
    assert all(0.0 < score <= 1.0 + 1e-9 for _, score in similar)


def test_vector_similarity_needs_a_vector(wayfinder) -> None:
    assert wayfinder["catalogue"].similar({}, k=5) == []
    assert wayfinder["catalogue"].similar({"not-a-skill": 1.0}, k=5) == []


def test_seniority_adjacency_is_a_single_rung(wayfinder) -> None:
    catalogue = wayfinder["catalogue"]
    assert catalogue.adjacent_by_seniority("Software Engineer", k=5) == [
        ("senior software engineer", 1.0)
    ]
    # Downwards is allowed but weaker.
    assert catalogue.adjacent_by_seniority("Senior Software Engineer", k=5) == [
        ("software engineer", 0.5)
    ]
    assert catalogue.adjacent_by_seniority("Registered Nurse", k=5) == []


# ----------------------------------------------------------------------- fusion


def test_rrf_rewards_agreement_between_strategies() -> None:
    config = RetrievalConfig()
    ranked = {
        VECTOR: [("a", 0.9), ("b", 0.8)],
        TRANSITION: [("b", 0.5), ("c", 0.4)],
    }
    fused = {c.role_id: c for c in fuse(ranked, config)}
    assert fused["b"].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused["a"].score == pytest.approx(1 / 61)
    assert fused["b"].sources == {VECTOR, TRANSITION}
    assert fused["b"].strategy_ranks == {VECTOR: 1, TRANSITION: 0}
    assert next(c.role_id for c in fuse(ranked, config)) == "b"


def test_max_fusion_uses_scaled_scores() -> None:
    config = RetrievalConfig(fusion="max")
    ranked = {VECTOR: [("a", 0.9), ("b", 0.45)], TRANSITION: [("b", 0.5)]}
    fused = {c.role_id: c for c in fuse(ranked, config)}
    assert fused["a"].score == pytest.approx(1.0)
    assert fused["b"].score == pytest.approx(1.0)  # best of its own strategy's list


# ------------------------------------------------------------------- generation


def test_a_title_only_profile_still_gets_candidates(wayfinder) -> None:
    """The point of the whole project: no skills recorded, still a ranked list."""
    profile = wayfinder["builder"].build([], "Software Engineer")
    candidates = generator(wayfinder).generate(profile, "Software Engineer")
    assert len(candidates) >= 3
    assert all(c.role_id != "software engineer" for c in candidates)  # current role excluded


def test_no_evidence_means_no_candidates(wayfinder) -> None:
    profile = wayfinder["builder"].build([], "Underwater Basket Weaver")
    assert profile.vector == {}
    assert generator(wayfinder).generate(profile, "Underwater Basket Weaver") == []


def test_each_strategy_can_be_run_alone(wayfinder) -> None:
    profile = wayfinder["builder"].build(["Python"], "Software Engineer")
    found = {}
    for strategy in STRATEGIES:
        candidates = generator(wayfinder, strategies=(strategy,)).generate(
            profile, "Software Engineer"
        )
        assert all(c.sources == {strategy} for c in candidates)
        found[strategy] = {c.role_id for c in candidates}
    assert found[SENIORITY] == {"senior software engineer"}
    assert found[TRANSITION] == {"data scientist", "systems analyst"}
    assert len(found[VECTOR]) >= 3


def test_the_union_covers_every_strategy(wayfinder) -> None:
    profile = wayfinder["builder"].build(["Python"], "Software Engineer")
    union = {c.role_id for c in generator(wayfinder).generate(profile, "Software Engineer")}
    for strategy in STRATEGIES:
        alone = generator(wayfinder, strategies=(strategy,)).generate(profile, "Software Engineer")
        assert {c.role_id for c in alone} <= union


def test_candidate_budget_is_respected(wayfinder) -> None:
    profile = wayfinder["builder"].build(["Python"], "Software Engineer")
    candidates = generator(wayfinder, max_candidates=2).generate(profile, "Software Engineer")
    assert len(candidates) == 2


def test_current_role_can_be_kept(wayfinder) -> None:
    profile = wayfinder["builder"].build(["Python"], "Software Engineer")
    kept = generator(wayfinder, exclude_current_role=False).generate(
        profile, "Software Engineer", current_role="software engineer"
    )
    assert "software engineer" in {c.role_id for c in kept}


def test_strategy_recall_reports_who_found_a_role(wayfinder) -> None:
    profile = wayfinder["builder"].build(["Python"], "Software Engineer")
    candidates = generator(wayfinder).generate(profile, "Software Engineer")
    surfaced = strategy_recall(candidates, "senior software engineer")
    assert surfaced[SENIORITY] is True
    assert strategy_recall(candidates, "no such role") == {}
