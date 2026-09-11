"""The contract between the harness and anything it evaluates.

A method sees ``TrainData`` (everything known before the cutoff) through ``fit``, and
one ``Query`` at a time through ``recommend``. It recommends *roles*: role ids from
``TrainData.candidate_roles``, i.e. frozen-normalised titles that existed before the
cutoff. The harness drops any other id and counts it as invalid.

The actual next title lives on ``EvalCase``, never on ``Query``, so a method cannot
see the answer. The harness, not the method, turns roles and the next title into
labels under each correctness definition. It also removes the current role, applies
thresholds and truncates. That way every method is judged on identical terms.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import pandas as pd


@dataclass(frozen=True)
class Query:
    query_id: str
    person_id: str
    as_of: pd.Timestamp
    current_title: str
    current_role: str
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
    next_title: str  # raw title of the actual next role; labelled per definition


@dataclass(frozen=True)
class TrainData:
    cutoff: pd.Timestamp
    # person_id, title, start_date, end_date, department, company, role, department_eff
    positions: pd.DataFrame
    # person_id, from_title, from_role, from_department, to_title, to_role, move_date
    transitions: pd.DataFrame
    # person_id, skill (snapshot; see DECISIONS.md D-017)
    person_skills: pd.DataFrame
    candidate_roles: frozenset[str]


@dataclass(frozen=True)
class Recommendation:
    role: str
    score: float
    # Which retrieval strategies surfaced it. Empty for methods that don't say.
    sources: frozenset[str] = field(default_factory=frozenset)


class Recommender(Protocol):
    name: str

    def fit(self, train: TrainData) -> None: ...

    def recommend(self, query: Query, k: int) -> list[Recommendation]: ...
