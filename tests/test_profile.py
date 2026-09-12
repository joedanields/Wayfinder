"""Evidence weighting is one of the two places CLAUDE.md calls out for tests, because
silent wrongness here is invisible: a vector always looks plausible."""

from __future__ import annotations

from pathlib import Path

import pytest

from wayfinder.cli import main as cli_main
from wayfinder.config import ProfileConfig, SkillGraphConfig, WayfinderConfig
from wayfinder.graph import SkillGraph
from wayfinder.ingest.onet import OnetIR
from wayfinder.priors.title_prior import TitlePrior
from wayfinder.profile import (
    EXPLICIT,
    GRAPH_ADJACENT,
    TIERS,
    TITLE_INFERRED,
    ProfileBuilder,
)

PYTHON, OO_DEV = "tx:python", "cm:43232405"
SQL = "tx:structured-query-language-sql"


@pytest.fixture(scope="module")
def prior(onet_ir: OnetIR) -> TitlePrior:
    return TitlePrior.build(onet_ir, WayfinderConfig())


@pytest.fixture(scope="module")
def skill_graph(prior: TitlePrior) -> SkillGraph:
    return SkillGraph.build(
        prior.profiles, prior.ontology.vocabulary, SkillGraphConfig(min_support=1)
    )


def make(prior: TitlePrior, graph: SkillGraph | None = None, **kwargs) -> ProfileBuilder:
    return ProfileBuilder(prior.ontology, prior, ProfileConfig(**kwargs), graph)


# ---------------------------------------------------------------- explicit tier


def test_explicit_skills_carry_full_confidence(prior: TitlePrior) -> None:
    profile = make(prior).build(["Python"])
    assert profile.vector == {PYTHON: 1.0, OO_DEV: 1.0}
    assert profile.provenance[PYTHON] == {EXPLICIT: 1.0}
    assert profile.evidence.title_method == "none"
    assert profile.evidence.confidence == 1.0


def test_unresolved_skill_strings_are_reported_not_guessed(prior: TitlePrior) -> None:
    profile = make(prior).build(["Python", "underwater basket weaving"])
    assert profile.evidence.n_skill_strings == 2
    assert profile.evidence.n_resolved_strings == 1
    assert profile.evidence.unresolved_skills == ("underwater basket weaving",)


def test_within_tier_max_versus_sum(onet_ir: OnetIR) -> None:
    """Two languages under one commodity: does the parent get more evidence than one?"""
    config = WayfinderConfig.model_validate({"ontology": {"parent_propagation": 0.4}})
    half = TitlePrior.build(onet_ir, config)
    both = ["Python", "Java"]
    assert make(half, within_tier="max").build(both).provenance[OO_DEV][EXPLICIT] == pytest.approx(
        0.4
    )
    assert make(half, within_tier="sum").build(both).provenance[OO_DEV][EXPLICIT] == pytest.approx(
        0.8
    )


# ------------------------------------------------------------------- title tier


def test_a_title_alone_still_produces_a_vector(prior: TitlePrior) -> None:
    """The project's thesis: evidence is assembled, not read off a document."""
    profile = make(prior).build(title="Registered Nurse")
    assert profile.vector
    assert profile.evidence.title_method == "exact"
    assert all(value <= 0.5 + 1e-9 for value in profile.vector.values())
    assert all(set(p) == {TITLE_INFERRED} for p in profile.provenance.values())
    assert profile.evidence.confidence == pytest.approx(0.5)


def test_a_fuzzy_title_is_weaker_evidence_than_an_exact_one(prior: TitlePrior) -> None:
    builder = make(prior)
    exact = builder.build(title="Management Consultant")
    fuzzy = builder.build(title="Associate, Strategy")
    assert exact.evidence.title_method == "exact"
    assert fuzzy.evidence.title_method == "fuzzy"
    assert set(fuzzy.vector) == set(exact.vector)  # same occupation, weaker evidence
    for skill_id, value in fuzzy.vector.items():
        assert value == pytest.approx(0.5 * exact.vector[skill_id])


def test_title_confidence_of_zero_drops_the_tier(prior: TitlePrior) -> None:
    builder = make(prior, title_method_confidence={"exact": 1.0, "fuzzy": 0.0})
    assert builder.build(title="Associate, Strategy").vector == {}


def test_unknown_title_resolution_method_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown title resolution method"):
        ProfileConfig(title_method_confidence={"approximate": 1.0})


# ------------------------------------------------------------------- graph tier


def test_graph_tier_spreads_to_neighbours(prior: TitlePrior, skill_graph: SkillGraph) -> None:
    profile = make(prior, skill_graph).build(["Python"])
    # SQL is listed by exactly the occupations that list Python: npmi 1.0.
    assert profile.provenance[SQL] == {GRAPH_ADJACENT: pytest.approx(0.25)}
    assert SQL not in make(prior).build(["Python"]).vector


def test_graph_tier_weight_zero_matches_having_no_graph(
    prior: TitlePrior, skill_graph: SkillGraph
) -> None:
    off = make(prior, skill_graph, tiers={"graph_adjacent": 0.0}).build(["Python"])
    assert off.vector == make(prior).build(["Python"]).vector


def test_graph_seeds_can_include_the_title_tier(prior: TitlePrior, skill_graph: SkillGraph) -> None:
    seeded = make(prior, skill_graph, graph_seed_tiers=("explicit", "title_inferred")).build(
        title="Registered Nurse"
    )
    assert any(GRAPH_ADJACENT in p for p in seeded.provenance.values())
    assert not any(
        GRAPH_ADJACENT in p
        for p in make(prior, skill_graph).build(title="Registered Nurse").provenance.values()
    )


# ------------------------------------------------------- combination and scoring


def test_combination_rules_order_as_expected(prior: TitlePrior, skill_graph: SkillGraph) -> None:
    args = (["Microsoft Excel"], "Registered Nurse")
    values = {}
    for how in ("max", "noisy_or", "sum"):
        profile = make(prior, skill_graph, combine=how).build(*args)
        values[how] = profile.vector["cm:43232110"]
    assert values["max"] <= values["noisy_or"] <= values["sum"]


def test_noisy_or_formula(prior: TitlePrior) -> None:
    profile = make(prior, tiers={"explicit": 0.5, "title_inferred": 0.4}).build(
        ["Epic Systems"], "Registered Nurse"
    )
    contributions = profile.provenance["tx:epic-systems"]
    expected = 1.0 - (1.0 - contributions[EXPLICIT]) * (1.0 - contributions[TITLE_INFERRED])
    assert profile.vector["tx:epic-systems"] == pytest.approx(expected)


def test_every_value_stays_in_the_unit_interval(prior: TitlePrior, skill_graph: SkillGraph) -> None:
    profile = make(prior, skill_graph, within_tier="sum", combine="sum").build(
        ["Python", "Java", "SQL", "Microsoft Excel"], "Software Engineer"
    )
    assert all(0.0 < value <= 1.0 for value in profile.vector.values())


def test_evidence_score_variants(prior: TitlePrior) -> None:
    thin = make(prior).build(["Python"])
    assert thin.evidence.score == pytest.approx(1.0)  # mean confidence: all explicit
    saturating = make(prior, evidence_score="saturating").build(["Python"])
    richer = make(prior, evidence_score="saturating").build(["Python", "Microsoft Excel"])
    assert 0.0 < saturating.evidence.score < richer.evidence.score < 1.0


def test_no_evidence_at_all(prior: TitlePrior) -> None:
    profile = make(prior).build([], None)
    assert profile.vector == {}
    assert profile.evidence.score == 0.0
    assert profile.evidence.mass == {EXPLICIT: 0.0, TITLE_INFERRED: 0.0, GRAPH_ADJACENT: 0.0}


def test_deterministic_and_frame_shaped(prior: TitlePrior, skill_graph: SkillGraph) -> None:
    builder = make(prior, skill_graph)
    first = builder.build(["Python"], "Software Engineer")
    assert first.vector == builder.build(["Python"], "Software Engineer").vector
    frame = first.as_frame(prior.ontology)
    assert list(frame.columns) == ["skill_id", "value", "name", *TIERS]
    assert frame["value"].is_monotonic_decreasing


def test_cli_profile(tmp_path: Path, onet_fixture_dir: Path, capsys) -> None:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "paths:\n"
        f"  onet_raw: {onet_fixture_dir.as_posix()}\n"
        f"  onet_interim: {(tmp_path / 'interim').as_posix()}\n",
        encoding="utf-8",
    )
    code = cli_main(
        ["--config", str(cfg), "profile", "--title", "Software Engineer", "--skill", "Python",
         "--top", "3"]
    )  # fmt: skip
    assert code == 0
    out = capsys.readouterr().out
    assert "evidence score" in out
    assert "tx:python" in out
