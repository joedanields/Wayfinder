from __future__ import annotations

import math

import pandas as pd
import pytest

from eval.baselines import BASELINE_NAMES, BM25Titles, CosineSkills, DeptPopularity, make_baseline
from eval.config import BaselineConfig
from eval.protocol import Query, TrainData

SWE, SR_SWE, ACC = "software engineer", "senior software engineer", "accountant"


@pytest.fixture
def train() -> TrainData:
    positions = pd.DataFrame(
        {
            "person_id": ["p1", "p2", "p3", "p4"],
            "title": ["Software Engineer", "Senior Software Engineer", "Accountant", "Accountant"],
            "role": [SWE, SR_SWE, ACC, ACC],
        }
    )
    skills = pd.DataFrame(
        {
            "person_id": ["p1", "p1", "p2", "p3", "p4"],
            "skill": ["Python", "SQL", "python", "Excel", "Excel"],
        }
    )
    transitions = pd.DataFrame(
        {
            "from_department": ["Eng", "Eng", "Eng", "Fin", None],
            "to_role": [SR_SWE, SR_SWE, ACC, ACC, SWE],
        }
    )
    return TrainData(pd.Timestamp("2018-01-01"), positions, transitions, skills,
                     frozenset({SWE, SR_SWE, ACC}))  # fmt: skip


def query(title: str = "Engineer", skills: tuple[str, ...] = (), dept: str | None = None) -> Query:
    return Query("q", "q", pd.Timestamp("2018-01-01"), title, "z", dept, 10, (), skills,
                 len(skills))  # fmt: skip


def test_cosine_over_raw_strings(train: TrainData) -> None:
    m = CosineSkills()
    m.fit(train)
    recs = m.recommend(query(skills=(" PYTHON ",)), 10)
    # software engineer: python, sql (||v|| = sqrt 2); senior software engineer: python.
    assert [r.role for r in recs] == [SR_SWE, SWE]
    assert recs[0].score == pytest.approx(1.0)
    assert recs[1].score == pytest.approx(1 / math.sqrt(2))


def test_cosine_gives_nothing_to_a_profile_without_skills(train: TrainData) -> None:
    m = CosineSkills()
    m.fit(train)
    assert m.recommend(query(skills=()), 10) == []
    assert m.recommend(query(skills=("Knitting",)), 10) == []


def test_department_popularity(train: TrainData) -> None:
    m = DeptPopularity()
    m.fit(train)
    recs = m.recommend(query(dept="Eng"), 10)
    assert [(r.role, r.score) for r in recs] == [(SR_SWE, pytest.approx(2 / 3)),
                                                 (ACC, pytest.approx(1 / 3))]  # fmt: skip
    assert m.recommend(query(dept="Unknown"), 10) == []
    assert m.recommend(query(dept=None), 10) == []


def test_department_popularity_global_fallback(train: TrainData) -> None:
    m = DeptPopularity(fallback="global")
    m.fit(train)
    recs = m.recommend(query(dept=None), 2)
    assert [r.role for r in recs] == [ACC, SR_SWE]  # tie on 2 moves, broken by role id
    assert recs[0].score == pytest.approx(2 / 5)


def test_bm25_over_titles(train: TrainData) -> None:
    m = BM25Titles()
    m.fit(train)
    assert m.recommend(query(title="Software Engineer II"), 10)[0].role == SWE
    assert m.recommend(query(title="Sr. Accountant"), 10)[0].role == ACC
    assert m.recommend(query(title="Nurse"), 10) == []


def test_registry() -> None:
    for name in BASELINE_NAMES:
        assert make_baseline(name, BaselineConfig()).name == name
    with pytest.raises(ValueError):
        make_baseline("oracle", BaselineConfig())
