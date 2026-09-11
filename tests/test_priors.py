"""Evidence-weighting tests. Values come from the fixture (tests/fixtures), whose
ratings are hand-written test values, not O*NET data."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from wayfinder.config import OntologyConfig, PriorConfig, WayfinderConfig
from wayfinder.ingest.onet import OnetIR
from wayfinder.ontology.skills import SkillOntology
from wayfinder.priors.profiles import element_weights, occupation_profiles
from wayfinder.priors.title_prior import TitlePrior

SWE, CSR, RN, MA, CSA = "15-1252.00", "43-4051.00", "29-1141.00", "13-1111.00", "15-1211.00"
PROGRAMMING, ADMIN = "el:2.B.3.e", "el:2.C.1.a"
OO_DEV = "cm:43232405"


def profiles(ir: OnetIR, granularity: str = "two_level", **prior) -> pd.DataFrame:
    ontology = SkillOntology.build(ir, OntologyConfig(granularity=granularity))
    return occupation_profiles(ir, ontology, PriorConfig(**prior))


def tf(p: pd.DataFrame, code: str, skill_id: str) -> float | None:
    hit = p[(p["onet_soc_code"] == code) & (p["skill_id"] == skill_id)]
    return None if hit.empty else float(hit["tf"].iloc[0])


def prior(ir: OnetIR, **kwargs) -> TitlePrior:
    sections = {k: kwargs.pop(k) for k in ("ontology", "titles") if k in kwargs}
    return TitlePrior.build(ir, WayfinderConfig.model_validate({**sections, "priors": kwargs}))


# ------------------------------------------------------------- rating weights


def _rating(ir: OnetIR, code: str, element: str) -> pd.DataFrame:
    r = ir.element_ratings
    return r[(r["onet_soc_code"] == code) & (r["element_id"] == element[3:])]


def test_importance_weight_maps_1_to_5_onto_0_to_1(onet_ir: OnetIR) -> None:
    w = element_weights(_rating(onet_ir, SWE, PROGRAMMING), PriorConfig())
    assert w.iloc[0] == pytest.approx((4.6 - 1) / 4)


def test_importance_x_level(onet_ir: OnetIR) -> None:
    row = _rating(onet_ir, SWE, PROGRAMMING)
    w = element_weights(row, PriorConfig(rating_weight="importance_x_level"))
    assert w.iloc[0] == pytest.approx((4.6 - 1) / 4 * row["level"].iloc[0] / 7)


def test_binary_threshold(onet_ir: OnetIR) -> None:
    row = _rating(onet_ir, SWE, PROGRAMMING)
    assert element_weights(row, PriorConfig(rating_weight="binary")).iloc[0] == 1.0
    high = PriorConfig(rating_weight="binary", binary_threshold=4.8)
    assert element_weights(row, high).iloc[0] == 0.0


def test_suppression_only_drops_scales_that_are_used(onet_ir: OnetIR) -> None:
    # The fixture flags the LV rating of (CSR, Programming) as Recommend Suppress.
    row = _rating(onet_ir, CSR, PROGRAMMING)
    assert element_weights(row, PriorConfig()).iloc[0] == pytest.approx(0.25)
    assert math.isnan(element_weights(row, PriorConfig(rating_weight="importance_x_level")).iloc[0])
    keep = PriorConfig(rating_weight="importance_x_level", drop_suppressed=False)
    assert not math.isnan(element_weights(row, keep).iloc[0])


def test_not_relevant_forces_zero(onet_ir: OnetIR) -> None:
    # (RN, Programming) has LV marked Not Relevant.
    assert element_weights(_rating(onet_ir, RN, PROGRAMMING), PriorConfig()).iloc[0] == 0.0
    assert tf(profiles(onet_ir), RN, PROGRAMMING) is None


# ------------------------------------------------------------------ profiles


def test_profiles_combine_rated_elements_and_listed_tools(onet_ir: OnetIR) -> None:
    p = profiles(onet_ir)
    assert tf(p, SWE, PROGRAMMING) == pytest.approx(0.9)
    assert tf(p, SWE, "tx:python") == 1.0
    assert "11-9199.00" not in set(p["onet_soc_code"])  # no evidence at all


def test_aggregation_max_vs_sum(onet_ir: OnetIR) -> None:
    # SWE lists Python, Java, C++ and C#, all under the OO-development commodity.
    assert tf(profiles(onet_ir, aggregation="max"), SWE, OO_DEV) == 1.0
    assert tf(profiles(onet_ir, aggregation="sum"), SWE, OO_DEV) == 4.0


def test_coarse_profiles_have_no_specific_tools(onet_ir: OnetIR) -> None:
    p = profiles(onet_ir, granularity="coarse")
    assert not p["skill_id"].str.startswith("tx:").any()
    assert tf(p, SWE, OO_DEV) == 1.0


def test_domain_weights_scale_a_domain(onet_ir: OnetIR) -> None:
    p = profiles(onet_ir, domain_weights={"technology": 0.5})
    assert tf(p, SWE, "tx:python") == 0.5
    assert tf(p, SWE, PROGRAMMING) == pytest.approx(0.9)


def test_equal_mass_gives_each_domain_unit_mass(onet_ir: OnetIR) -> None:
    ontology = SkillOntology.build(onet_ir, OntologyConfig(granularity="fine"))
    p = occupation_profiles(onet_ir, ontology, PriorConfig(domain_balance="equal_mass"))
    domain = ontology.vocabulary.set_index("skill_id")["domain"]
    mass = p.assign(domain=p["skill_id"].map(domain)).groupby(["onet_soc_code", "domain"])["tf"]
    assert mass.sum().to_numpy() == pytest.approx(1.0)


# ---------------------------------------------------------------- the prior


def test_idf_is_smoothed_soft_document_frequency(onet_ir: OnetIR) -> None:
    p = prior(onet_ir)
    idf = p.idf_table().set_index("skill_id")
    assert p.n_occupations == 8
    # Excel is listed for all 8 occupations; Python for 3.
    assert idf.loc["tx:microsoft-excel", "df_soft"] == 8
    assert idf.loc["tx:microsoft-excel", "idf"] == pytest.approx(1.0)
    assert idf.loc["tx:python", "idf"] == pytest.approx(math.log(9 / 4) + 1)


def test_frequency_vs_tfidf_on_a_ubiquitous_tool(onet_ir: OnetIR) -> None:
    """The one behaviour that separates the two weightings."""
    freq = {s.skill_id: s for s in prior(onet_ir, weighting="frequency").skill_distribution(
        "Software Engineer"
    ).skills}  # fmt: skip
    tfidf = {s.skill_id: s for s in prior(onet_ir).skill_distribution("Software Engineer").skills}
    assert freq["tx:python"].score == freq["tx:microsoft-excel"].score == 1.0
    assert tfidf["tx:python"].score > tfidf["tx:microsoft-excel"].score


def test_distribution_is_normalised_and_ranked(onet_ir: OnetIR) -> None:
    dist = prior(onet_ir).skill_distribution("Software Engineer")
    shares = [s.share for s in dist.skills]
    assert sum(shares) == pytest.approx(1.0)
    assert shares == sorted(shares, reverse=True)
    assert dist.resolution.method == "exact"
    assert dist.weighting == "tfidf"


def test_top_k_keeps_shares_of_the_full_distribution(onet_ir: OnetIR) -> None:
    top = prior(onet_ir).skill_distribution("Software Engineer", top_k=5).skills
    assert len(top) == 5
    assert sum(s.share for s in top) < 1.0


def test_ambiguous_title_mixes_occupations(onet_ir: OnetIR) -> None:
    p = prior(onet_ir, weighting="frequency")
    scores = {s.skill_id: s.score for s in p.skill_distribution("Analyst").skills}
    # 0.5 * tf(MA, Admin) + 0.5 * tf(CSA, Admin) = 0.5 * 0.85 + 0.5 * 0.55
    assert scores[ADMIN] == pytest.approx(0.7)


def test_unresolvable_title_gives_no_skills_not_a_guess(onet_ir: OnetIR) -> None:
    dist = prior(onet_ir).skill_distribution("Member of Technical Staff")
    assert dist.skills == ()
    assert dist.resolution.method == "none"


def test_awkward_title_resolves_to_a_plausible_distribution(onet_ir: OnetIR) -> None:
    dist = prior(onet_ir).skill_distribution("Associate, Strategy", top_k=10)
    ids = [s.skill_id for s in dist.skills]
    assert dist.resolution.method == "fuzzy"
    assert ADMIN in ids
    assert PROGRAMMING not in ids
    # Excel is listed for every occupation, so under tf-idf it drops out of the top.
    assert "tx:microsoft-excel" not in ids


@pytest.mark.parametrize("granularity", ["coarse", "fine", "two_level"])
def test_every_granularity_yields_a_valid_distribution(onet_ir: OnetIR, granularity: str) -> None:
    p = prior(onet_ir, ontology={"granularity": granularity})
    dist = p.skill_distribution("Data Scientist")
    assert dist.skills
    assert sum(s.share for s in dist.skills) == pytest.approx(1.0)
    assert {s.skill_id for s in dist.skills} <= set(p.ontology.vocabulary["skill_id"])


def test_save_writes_artifact_with_config(onet_ir: OnetIR, tmp_path: Path) -> None:
    prior(onet_ir).save(tmp_path)
    for name in ("profiles.parquet", "idf.parquet", "config.json", "manifest.json"):
        assert (tmp_path / name).is_file()
    assert (tmp_path / "ontology" / "vocabulary.parquet").is_file()
    config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert WayfinderConfig.model_validate(config) == WayfinderConfig()
