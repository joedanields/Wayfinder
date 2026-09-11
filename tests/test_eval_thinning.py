from __future__ import annotations

import pandas as pd
import pytest

from eval.config import ThinningConfig
from eval.protocol import EvalCase, Query
from eval.thinning import bucket_label, bucket_order, thin_cases

EDGES = (0, 1, 2, 4, 6, 11, 21)


def case(pid: str, n_skills: int) -> EvalCase:
    skills = tuple(f"skill{i:02d}" for i in range(n_skills))
    q = Query(pid, pid, pd.Timestamp("2018-01-01"), "Title", "label", None, 100, (), skills,
              n_skills)  # fmt: skip
    return EvalCase(q, frozenset({"next"}))


@pytest.mark.parametrize(
    ("n", "label"),
    [(0, "0"), (1, "1"), (2, "2-3"), (3, "2-3"), (5, "4-5"), (10, "6-10"), (20, "11-20"),
     (21, "21+"), (99, "21+")],
)  # fmt: skip
def test_bucket_label(n: int, label: str) -> None:
    assert bucket_label(n, EDGES) == label


def test_bucket_order() -> None:
    assert bucket_order(EDGES) == ["0", "1", "2-3", "4-5", "6-10", "11-20", "21+"]


def by_id(cases: list[EvalCase]) -> dict[str, EvalCase]:
    return {c.query.query_id: c for c in cases}


def test_simulated_thinning_is_nested() -> None:
    out = by_id(thin_cases([case("p", 6)], ThinningConfig(levels=(0, 1, 3, 5))))
    assert set(out) == {"p@0", "p@1", "p@3", "p@5", "p@full"}
    s = {k: set(v.query.skills) for k, v in out.items()}
    assert s["p@0"] == set()
    assert s["p@0"] < s["p@1"] < s["p@3"] < s["p@5"] < s["p@full"]
    assert len(s["p@full"]) == 6
    assert all(v.truth == frozenset({"next"}) for v in out.values())
    assert all(v.query.full_n_skills == 6 for v in out.values())


def test_no_full_copy_when_full_equals_a_level() -> None:
    out = by_id(thin_cases([case("p", 5)], ThinningConfig(levels=(0, 5))))
    assert set(out) == {"p@0", "p@5"}


def test_common_population_uses_only_people_rich_enough_for_every_level() -> None:
    cases = [case("rich", 6), case("thin", 2)]
    common = thin_cases(cases, ThinningConfig(levels=(0, 1, 5), population="common"))
    assert {c.query.person_id for c in common} == {"rich"}
    eligible = by_id(thin_cases(cases, ThinningConfig(levels=(0, 1, 5), population="all_eligible")))
    assert {k for k in eligible if k.startswith("thin")} == {"thin@0", "thin@1", "thin@full"}


def test_thinning_is_deterministic_and_seeded() -> None:
    cfg = ThinningConfig(levels=(3,), include_full=False)
    first = thin_cases([case("p", 12)], cfg)[0].query.skills
    assert thin_cases([case("p", 12)], cfg)[0].query.skills == first
    other = thin_cases([case("p", 12)], ThinningConfig(levels=(3,), include_full=False, seed=7))
    assert other[0].query.skills != first


def test_natural_mode_leaves_cases_alone() -> None:
    cases = [case("a", 4), case("b", 0)]
    assert thin_cases(cases, ThinningConfig(mode="natural")) == cases


def test_invalid_edges_rejected() -> None:
    with pytest.raises(ValueError):
        ThinningConfig(bucket_edges=(1, 2))
    with pytest.raises(ValueError):
        ThinningConfig(bucket_edges=(0, 3, 3))
