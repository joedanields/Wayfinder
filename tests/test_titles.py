from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from wayfinder.config import TitleConfig
from wayfinder.ingest.onet import OnetIR
from wayfinder.ontology.titles import TitleResolver


def resolver(ir: OnetIR, **kwargs) -> TitleResolver:
    return TitleResolver.from_ir(ir, TitleConfig(**kwargs))


@pytest.mark.parametrize(
    ("title", "method", "top"),
    [
        ("Software Engineer", "exact", "15-1252.00"),
        ("software  engineer.", "exact", "15-1252.00"),
        ("Software Developers", "exact", "15-1252.00"),  # canonical, plural
        ("RN", "exact", "29-1141.00"),  # short title
        ("Senior Software Engineer", "exact", "15-1252.00"),  # reported title
        ("Sr. Staff Accountant", "seniority_stripped", "13-2011.00"),
        ("Senior Data Scientist II", "seniority_stripped", "15-2051.00"),
        ("Associate, Strategy", "fuzzy", "13-1111.00"),  # word order differs from alias
        ("Nurse", "fuzzy", "29-1141.00"),
    ],
)
def test_resolution_cascade(onet_ir: OnetIR, title: str, method: str, top: str) -> None:
    res = resolver(onet_ir).resolve(title)
    assert res.method == method
    assert res.top is not None and res.top.onet_soc_code == top
    assert sum(m.weight for m in res.matches) == pytest.approx(1.0)


def test_unknown_words_resolve_to_nothing_rather_than_a_guess(onet_ir: OnetIR) -> None:
    res = resolver(onet_ir).resolve("Member of Technical Staff")
    assert res.method == "none"
    assert res.matches == ()
    # The near-miss is still reported, for debugging.
    assert res.matched_alias is not None
    assert res.coverage is not None and res.coverage < 0.5


def test_empty_title(onet_ir: OnetIR) -> None:
    res = resolver(onet_ir).resolve("  ,. ")
    assert res.method == "none" and res.matches == ()


def test_ambiguous_title_uniform(onet_ir: OnetIR) -> None:
    res = resolver(onet_ir).resolve("Analyst")
    assert {m.onet_soc_code: m.weight for m in res.matches} == {
        "13-1111.00": 0.5,
        "15-1211.00": 0.5,
    }


def test_ambiguous_title_alias_count(onet_ir: OnetIR) -> None:
    extra = pd.DataFrame(
        [{"onet_soc_code": "15-1211.00", "title": "Analyst", "source": "reported"}]
    )
    ir = replace(
        onet_ir,
        occupation_titles=pd.concat([onet_ir.occupation_titles, extra], ignore_index=True),
    )
    weights = {
        m.onet_soc_code: m.weight
        for m in resolver(ir, ambiguous="alias_count").resolve("Analyst").matches
    }
    assert weights == pytest.approx({"15-1211.00": 2 / 3, "13-1111.00": 1 / 3})
    assert resolver(ir).resolve("Analyst").matches[0].weight == 0.5


def test_fuzzy_can_be_disabled(onet_ir: OnetIR) -> None:
    assert resolver(onet_ir, fuzzy=False).resolve("Associate, Strategy").method == "none"


def test_seniority_stripping_can_be_disabled(onet_ir: OnetIR) -> None:
    res = resolver(onet_ir, strip_seniority=False).resolve("Sr. Staff Accountant")
    assert res.method != "seniority_stripped"


def test_sources_restrict_the_alias_table(onet_ir: OnetIR) -> None:
    r = resolver(onet_ir, sources=("canonical",))
    assert r.resolve("Software Developers").method == "exact"
    assert r.resolve("Software Engineer").method != "exact"


def test_fuzzy_top_n_bounds_the_spread(onet_ir: OnetIR) -> None:
    loose = dict(fuzzy_min_coverage=0.0, fuzzy_relative_cutoff=0.01)
    wide = resolver(onet_ir, fuzzy_top_n=3, **loose).resolve("Systems Consultant")
    narrow = resolver(onet_ir, fuzzy_top_n=1, **loose).resolve("Systems Consultant")
    assert wide.method == narrow.method == "fuzzy"
    assert {m.onet_soc_code for m in wide.matches} == {"13-1111.00", "15-1211.00"}
    assert len(narrow.matches) == 1 and narrow.matches[0].weight == 1.0
