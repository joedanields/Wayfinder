"""Temporal holdout. The property that matters most: nothing that starts at or after the
cutoff ever reaches training or a query."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from eval.config import SplitConfig
from eval.departments import DepartmentResolver
from eval.split import choose_cutoff, temporal_split
from wayfinder.ingest.transitions import CareerData, career_data_from_frames

CUTOFF = dt.date(2018, 1, 1)

ROWS = [
    # person, title, start, end, department, company
    ("a", "Software Engineer", "2010-01-01", "2014-12-31", "Eng", "x"),
    ("a", "Data Scientist", "2015-01-01", "2019-05-31", "Data", "x"),
    ("a", "Consultant", "2019-06-01", None, "Strategy", "y"),  # next role, 516 days after T
    ("b", "Accountant", "2012-01-01", "2018-02-28", "Fin", "x"),
    # Same title as the current role: kept here, dropped later per definition.
    ("b", "Accountant", "2018-03-01", None, "Fin", "x"),
    ("c", "Nurse", "2011-01-01", "2020-12-31", None, "z"),
    ("c", "Customer Service Representative", "2021-01-01", None, None, "z"),  # beyond horizon
    ("d", "Nurse", "2019-01-01", None, None, "z"),  # nothing before T
    ("e", "Marketing Manager", "2013-01-01", None, "Mkt", "x"),  # never moves
    ("f", "Software Engineer", "2016-01-01", "2017-05-31", "Eng", "x"),
    ("f", "Data Scientist", "2017-06-01", "2017-12-31", "Data", "x"),
    ("f", "Analyst", "2018-01-01", None, "Data", "x"),  # starts exactly at T -> test side
    ("g", "Analyst", "2014-01-01", "2017-12-31", "Data", "x"),
    ("g", "...", "2018-06-01", None, "Data", "x"),  # next title normalises to nothing
]


@pytest.fixture
def career() -> CareerData:
    pos = pd.DataFrame(
        ROWS, columns=["person_id", "title", "start_date", "end_date", "department", "company"]
    )
    skills = pd.DataFrame(
        [("a", "Python"), ("a", "SQL"), ("f", "Python"), ("b", "Excel")],
        columns=["person_id", "skill"],
    )
    return career_data_from_frames(pos, skills)


def split(career: CareerData, **kwargs):
    config = SplitConfig(cutoff_date=CUTOFF, **kwargs)
    return temporal_split(career, DepartmentResolver("field", None), config)


def test_training_sees_nothing_from_after_the_cutoff(career: CareerData) -> None:
    train, cases, _ = split(career)
    cutoff = pd.Timestamp(CUTOFF)
    assert train.cutoff == cutoff
    assert (train.positions["start_date"] < cutoff).all()
    assert (train.transitions["move_date"] < cutoff).all()
    assert "consultant" not in train.candidate_roles
    for case in cases:
        assert case.query.as_of == cutoff


def test_train_transitions_are_between_roles(career: CareerData) -> None:
    train, _, _ = split(career)
    pairs = set(zip(train.transitions["from_role"], train.transitions["to_role"], strict=True))
    assert pairs == {("software engineer", "data scientist")}
    assert len(train.transitions) == 2  # a and f
    assert set(train.transitions["from_department"]) == {"Eng"}


def test_test_cases_and_drop_reasons(career: CareerData) -> None:
    _, cases, stats = split(career)
    by_person = {c.query.person_id: c for c in cases}
    # Same-title moves (b) are kept here and dropped per correctness definition.
    assert set(by_person) == {"a", "b", "f"}
    assert by_person["a"].next_title == "Consultant"
    assert by_person["f"].next_title == "Analyst"
    assert stats["test_dropped"] == {
        "empty_title": 1,
        "move_beyond_horizon": 1,
        "no_move_after_cutoff": 1,
        "no_position_before_cutoff": 1,
    }


def test_query_contains_only_pre_cutoff_information(career: CareerData) -> None:
    _, cases, _ = split(career)
    q = next(c.query for c in cases if c.query.person_id == "a")
    assert q.current_title == "Data Scientist"
    assert q.current_role == "data scientist"
    assert q.history_titles == ("Software Engineer",)
    assert q.department == "Data"
    assert q.tenure_days == (pd.Timestamp(CUTOFF) - pd.Timestamp("2015-01-01")).days
    assert set(q.skills) == {"Python", "SQL"}
    assert q.full_n_skills == 2


def test_no_horizon_keeps_late_moves(career: CareerData) -> None:
    _, cases, _ = split(career, horizon_days=None)
    assert "c" in {c.query.person_id for c in cases}


def test_internal_moves_only(career: CareerData) -> None:
    train, cases, stats = split(career, internal_moves_only=True)
    # a moves from company x to y after the cutoff: not an internal move.
    assert {c.query.person_id for c in cases} == {"b", "f"}
    assert stats["test_dropped"]["not_internal"] == 1
    assert len(train.transitions) == 2  # both training moves are within company x


def test_cutoff_quantile_of_move_dates(career: CareerData) -> None:
    moves = pd.to_datetime(
        ["2015-01-01", "2019-06-01", "2018-03-01", "2021-01-01", "2017-06-01", "2018-01-01",
         "2018-06-01"]
    )  # fmt: skip
    expected = pd.Timestamp(pd.Series(moves).quantile(0.5)).normalize()
    assert choose_cutoff(career.positions, SplitConfig(cutoff_quantile=0.5)) == expected
