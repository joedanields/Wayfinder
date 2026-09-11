"""The contract between the harness and anything it evaluates.

A method sees ``TrainData`` (everything known before the cutoff) through ``fit``, and
one ``Query`` at a time through ``recommend``. Ground truth lives on ``EvalCase``,
never on ``Query``, so a method cannot see the answer even by accident. The harness,
not the method, applies the shared post-processing: dropping the current role,
applying the score threshold, and truncating. That way every method is judged on
identical terms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import pandas as pd


@dataclass(frozen=True)
class Query:
    query_id: str
    person_id: str
    as_of: pd.Timestamp
    current_title: str
    current_label: str
    department: str | None
    tenure_days: int
    history_titles: tuple[str, ...]  # before the current role, oldest first
    skills: tuple[str, ...]  # raw profile strings, after thinning
    full_n_skills: int  # before thinning

    @property
    def n_skills(self) -> int:
        return len(self.skills)


@dataclass(frozen=True)
class EvalCase:
    query: Query
    truth: frozenset[str]


@dataclass(frozen=True)
class TrainData:
    cutoff: pd.Timestamp
    # person_id, title, start_date, end_date, department, company, label, department_eff
    positions: pd.DataFrame
    # person_id, from_title, from_label, from_department, to_title, to_label, move_date
    transitions: pd.DataFrame
    # person_id, skill (snapshot; see DECISIONS.md D-017)
    person_skills: pd.DataFrame
    candidate_labels: frozenset[str]


@dataclass(frozen=True)
class Recommendation:
    label: str
    score: float


class Recommender(Protocol):
    name: str

    def fit(self, train: TrainData) -> None: ...

    def recommend(self, query: Query, k: int) -> list[Recommendation]: ...
