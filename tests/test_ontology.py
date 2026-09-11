from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from wayfinder.config import OntologyConfig
from wayfinder.ingest.onet import OnetIR
from wayfinder.ontology.catalogue import build_catalogue, example_key
from wayfinder.ontology.granularity import STRATEGIES, VOCAB_COLUMNS, make_strategy
from wayfinder.ontology.skills import SkillOntology

ALL_DOMAINS = ("skills", "knowledge", "technology", "tools")
OO_DEV = "cm:43232405"  # "Object or component oriented development software" in the fixture


def build(ir: OnetIR, **kwargs) -> SkillOntology:
    return SkillOntology.build(ir, OntologyConfig(**kwargs))


def with_tech_rows(ir: OnetIR, rows: list[dict]) -> OnetIR:
    extra = pd.DataFrame(rows).reindex(columns=ir.technology.columns)
    return replace(ir, technology=pd.concat([ir.technology, extra], ignore_index=True))


# ------------------------------------------------------------------- catalogue


@pytest.mark.parametrize(
    ("raw", "key"),
    [
        ("C++", "tx:c++"),
        ("C#", "tx:c#"),
        ("Node.js", "tx:node.js"),
        ("Microsoft .NET Framework", "tx:microsoft-.net-framework"),
        ("Microsoft  Excel", "tx:microsoft-excel"),
    ],
)
def test_example_keys(raw: str, key: str) -> None:
    assert example_key(raw) == key


def test_catalogue_counts(onet_ir: OnetIR) -> None:
    cat = build_catalogue(onet_ir, ALL_DOMAINS)
    assert cat.stats["elements"] == 19  # 12 skills + 7 knowledge in the fixture
    assert cat.stats["examples"] == 19  # 16 technology + 3 tools
    assert cat.stats["commodities"] == 15
    assert cat.nodes["key"].is_unique
    # Category nodes of the content model ("2.C.4") are not skills.
    assert "el:2.C.4" not in set(cat.nodes["key"])


def test_domain_filter(onet_ir: OnetIR) -> None:
    keys = set(build_catalogue(onet_ir, ["skills", "technology"]).nodes["key"])
    assert "el:2.A.1.e" in keys
    assert "el:2.C.4.a" not in keys  # knowledge excluded
    assert "tx:python" in keys
    assert "tx:stethoscopes" not in keys  # tools excluded


def test_commodity_conflict_mode_picks_most_common_parent(onet_ir: OnetIR) -> None:
    links = build_catalogue(onet_ir, ALL_DOMAINS, "mode").links
    sas = links[links["child_key"] == "tx:sas"]
    # SAS: two occupations under 43232612, one under 43232314.
    assert list(zip(sas["parent_key"], sas["weight"], strict=True)) == [("cm:43232612", 1.0)]


def test_commodity_conflict_split_keeps_all_parents(onet_ir: OnetIR) -> None:
    links = build_catalogue(onet_ir, ALL_DOMAINS, "split").links
    sas = links[links["child_key"] == "tx:sas"]
    assert dict(zip(sas["parent_key"], sas["weight"], strict=True)) == {
        "cm:43232314": 0.5,
        "cm:43232612": 0.5,
    }


def test_spelling_variants_merge_into_one_node(onet_ir: OnetIR) -> None:
    ir = with_tech_rows(
        onet_ir,
        [
            {
                "onet_soc_code": "15-2051.00",
                "example": "microsoft EXCEL",
                "commodity_code": "43232110",
                "commodity_title": "Spreadsheet software",
                "kind": "technology",
            }
        ],
    )
    cat = build_catalogue(ir, ALL_DOMAINS)
    assert cat.stats["examples"] == 19
    assert cat.stats["example_spellings_merged"] == 1
    name = cat.nodes.set_index("key").loc["tx:microsoft-excel", "name"]
    assert name == "Microsoft Excel"  # the majority spelling is the display name


# ------------------------------------------------------------------ strategies


@pytest.mark.parametrize("granularity", sorted(STRATEGIES))
def test_every_node_projects_into_the_vocabulary(onet_ir: OnetIR, granularity: str) -> None:
    """The interface contract: projection is total over the catalogue and closed over
    the vocabulary, whatever the strategy."""
    o = build(onet_ir, granularity=granularity)
    assert list(o.vocabulary.columns) == VOCAB_COLUMNS
    vocab = set(o.vocabulary["skill_id"])
    assert o.vocabulary["skill_id"].is_unique
    for key in o.catalogue.nodes["key"]:
        projection = o.project(key)
        assert projection, key
        for skill_id, weight in projection:
            assert skill_id in vocab
            assert 0.0 < weight <= 1.0


def test_coarse_collapses_tools_into_their_commodity(onet_ir: OnetIR) -> None:
    o = build(onet_ir, granularity="coarse")
    assert o.resolve("Python") == [(OO_DEV, 1.0)]
    assert o.resolve("Java") == o.resolve("Python")
    assert "tx:python" not in set(o.vocabulary["skill_id"])
    assert set(o.vocabulary["granule"]) == {"family"}


def test_fine_keeps_tools_flat_and_unlinked(onet_ir: OnetIR) -> None:
    o = build(onet_ir, granularity="fine")
    assert o.resolve("Python") == [("tx:python", 1.0)]
    assert o.vocabulary["parent_id"].isna().all()
    assert set(o.vocabulary["granule"]) == {"flat"}


def test_two_level_credits_the_parent(onet_ir: OnetIR) -> None:
    o = build(onet_ir, granularity="two_level", parent_propagation=0.5)
    assert dict(o.resolve("Python")) == {"tx:python": 1.0, OO_DEV: 0.5}
    vocab = o.vocabulary.set_index("skill_id")
    assert vocab.loc["tx:python", "parent_id"] == OO_DEV
    assert vocab.loc["tx:python", "granule"] == "specific"
    assert vocab.loc["el:2.B.3.e", "granule"] == "family"
    assert vocab.loc["el:2.B.3.e", "parent_id"] is None


def test_two_level_with_zero_propagation_matches_fine(onet_ir: OnetIR) -> None:
    o = build(onet_ir, granularity="two_level", parent_propagation=0.0)
    assert o.resolve("Python") == [("tx:python", 1.0)]


def test_two_level_with_split_conflict(onet_ir: OnetIR) -> None:
    o = build(onet_ir, commodity_conflict="split")
    assert dict(o.resolve("SAS")) == {"tx:sas": 1.0, "cm:43232612": 0.5, "cm:43232314": 0.5}


def test_unknown_strategy_and_key(onet_ir: OnetIR) -> None:
    cat = build_catalogue(onet_ir, ALL_DOMAINS)
    with pytest.raises(ValueError, match="unknown granularity"):
        make_strategy("medium", cat)
    with pytest.raises(KeyError):
        make_strategy("fine", cat).project("tx:does-not-exist")


# --------------------------------------------------------------------- aliases


@pytest.mark.parametrize(
    ("text", "keys"),
    [
        ("Microsoft Excel", ("tx:microsoft-excel",)),
        ("  microsoft   EXCEL ", ("tx:microsoft-excel",)),
        ("Excel", ("tx:microsoft-excel",)),  # vendor-stripped
        ("SQL", ("tx:structured-query-language-sql",)),  # acronym
        ("Structured Query Language", ("tx:structured-query-language-sql",)),
        ("CRM", ("cm:43232311",)),  # acronym of a commodity
        ("Spreadsheet software", ("cm:43232110",)),
        ("Programming", ("el:2.B.3.e",)),
        ("c++", ("tx:c++",)),
        ("C", ()),  # must not fall through to C++ or C#
        ("nonsense", ()),
    ],
)
def test_lookup(onet_ir: OnetIR, text: str, keys: tuple[str, ...]) -> None:
    assert build(onet_ir).lookup(text) == keys


def test_ambiguous_name_splits_weight(onet_ir: OnetIR) -> None:
    # "Mathematics" is both a skill element and a knowledge element.
    assert build(onet_ir).resolve("Mathematics") == [("el:2.A.1.e", 0.5), ("el:2.C.4.a", 0.5)]


def test_canonical_name_beats_derived_alias(onet_ir: OnetIR) -> None:
    ir = with_tech_rows(
        onet_ir,
        [
            {
                "onet_soc_code": "15-1252.00",
                "example": "Oracle Java",
                "commodity_code": "43232405",
                "commodity_title": "Object or component oriented development software",
                "kind": "technology",
            }
        ],
    )
    o = build(ir)
    # "Oracle Java" derives the vendor-stripped alias "java", but "Java" is the actual
    # name of another node, so the canonical tier wins.
    assert o.lookup("Java") == ("tx:java",)
    assert o.lookup("Oracle Java") == ("tx:oracle-java",)


def test_curated_alias_takes_priority(onet_ir: OnetIR, tmp_path: Path) -> None:
    path = tmp_path / "aliases.csv"
    path.write_text("alias,target\npy,tx:python\nMathematics,el:2.C.4.a\n", encoding="utf-8")
    o = build(onet_ir, alias_file=path)
    assert o.lookup("py") == ("tx:python",)
    assert o.lookup("Mathematics") == ("el:2.C.4.a",)  # curated away the ambiguity


def test_curated_alias_with_unknown_target_is_rejected(onet_ir: OnetIR, tmp_path: Path) -> None:
    path = tmp_path / "aliases.csv"
    path.write_text("alias,target\npy,tx:pyhton\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not in catalogue"):
        build(onet_ir, alias_file=path)


def test_excluded_domains_are_unresolvable(onet_ir: OnetIR) -> None:
    o = build(onet_ir, domains=("skills", "knowledge"))
    assert o.resolve("Python") == []
    assert o.resolve("Programming") == [("el:2.B.3.e", 1.0)]


def test_save_writes_artifacts_with_config(onet_ir: OnetIR, tmp_path: Path) -> None:
    build(onet_ir).save(tmp_path)
    for name in ("vocabulary", "catalogue_nodes", "catalogue_links", "aliases"):
        assert (tmp_path / f"{name}.parquet").is_file()
    assert '"granularity": "two_level"' in (tmp_path / "ontology.json").read_text(encoding="utf-8")
