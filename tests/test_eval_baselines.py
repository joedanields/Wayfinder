from __future__ import annotations

import math

import pandas as pd
import pytest

from eval.baselines import BM25Titles, CosineSkills, DeptPopularity, make_baseline
from eval.config import BaselineConfig
from eval.protocol import Query, TrainData


@pytest.fixture
def train() -> TrainData:
    positions = pd.DataFrame(
        {
            "person_id": ["p1", "p2", "p3", "p4"],
            "title": ["Software Engineer", "Senior Software Engineer", "Accountant", "Accountant"],
            "label": ["A", "A", "B", "B"],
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
            "to_label": ["A", "A", "B", "B", "C"],
        }
    )
    return TrainData(pd.Timestamp("2018-01-01"), positions, transitions, skills,
                     frozenset({"A", "B", "C"}))  # fmt: skip


def query(title: str = "Engineer", skills: tuple[str, ...] = (), dept: str | None = None) -> Query:
    return Query("q", "q", pd.Timestamp("2018-01-01"), title, "Z", dept, 10, (), skills,
                 len(skills))  # fmt: skip


def test_cosine_over_raw_strings(train: TrainData) -> None:
    m = CosineSkills()
    m.fit(train)
    recs = m.recommend(query(skills=(" PYTHON ",)), 10)
    # Role A: python counted for 2 people, sql for 1 -> ||A|| = sqrt(5); query ||q|| = 1.
    assert [r.label for r in recs] == ["A"]
    assert recs[0].score == pytest.approx(2 / math.sqrt(5))


def test_cosine_gives_nothing_to_a_profile_without_skills(train: TrainData) -> None:
    m = CosineSkills()
    m.fit(train)
    assert m.recommend(query(skills=()), 10) == []
    assert m.recommend(query(skills=("Knitting",)), 10) == []


def test_department_popularity(train: TrainData) -> None:
    m = DeptPopularity()
    m.fit(train)
    recs = m.recommend(query(dept="Eng"), 10)
    assert [(r.label, r.score) for r in recs] == [("A", pytest.approx(2 / 3)),
                                                  ("B", pytest.approx(1 / 3))]  # fmt: skip
    assert m.recommend(query(dept="Unknown"), 10) == []
    assert m.recommend(query(dept=None), 10) == []


def test_department_popularity_global_fallback(train: TrainData) -> None:
    m = DeptPopularity(fallback="global")
    m.fit(train)
    recs = m.recommend(query(dept=None), 2)
    assert [r.label for r in recs] == ["A", "B"]  # A and B tie on 2 moves; ties by label
    assert recs[0].score == pytest.approx(2 / 5)


def test_bm25_over_titles(train: TrainData) -> None:
    m = BM25Titles()
    m.fit(train)
    assert m.recommend(query(title="Software Engineer II"), 10)[0].label == "A"
    assert m.recommend(query(title="Sr. Accountant"), 10)[0].label == "B"
    assert m.recommend(query(title="Nurse"), 10) == []


def test_registry() -> None:
    for name in BaselineConfig().methods:
        assert make_baseline(name, BaselineConfig()).name == name
    with pytest.raises(ValueError):
        make_baseline("oracle", BaselineConfig())
