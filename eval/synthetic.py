"""A synthetic career world for exercising the harness end to end. It is NOT data.

It exists so `make eval-smoke` can prove the plumbing works before any real
career-transition dataset is chosen. Every number the harness computes on it is a
property of the rules below, not of the world, and must never be quoted as a result.
Reports produced from it carry a SYNTHETIC watermark.

The titles are chosen to resolve against the O*NET *fixture* (tests/fixtures/onet),
so occupation labels and the department proxy are exercised too. They include messy
variants ("Sr. Software Engineer", "Associate, Strategy") so the resolver's
seniority and fuzzy paths run. Skills are an undated snapshot accumulated over the
whole career, so they include skills from roles held after the cutoff. That
reproduces the real leak described in DECISIONS.md D-017, on purpose.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from eval.config import SyntheticConfig
from wayfinder.ingest.transitions import CareerData, career_data_from_frames


@dataclass(frozen=True)
class Role:
    titles: tuple[str, ...]
    department: str
    skills: tuple[str, ...]


ROLES: dict[str, Role] = {
    "swe": Role(
        ("Software Engineer", "Software Developer", "Sr. Software Engineer", "Application Developer"),
        "Engineering",
        ("Python", "Java", "Git", "SQL", "C++", "Code Review", "Agile", "Docker"),
    ),
    "ds": Role(
        ("Data Scientist", "Senior Data Scientist II", "Machine Learning Engineer"),
        "Data",
        ("Python", "SQL", "R", "Statistics", "Machine Learning", "Tableau", "Pandas"),
    ),
    "sa": Role(
        ("Systems Analyst", "Business Systems Analyst"),
        "IT",
        ("SQL", "Requirements Gathering", "Visio", "Systems Analysis", "Excel", "Jira"),
    ),
    "mc": Role(
        ("Management Consultant", "Strategy Consultant", "Associate, Strategy"),
        "Strategy",
        ("PowerPoint", "Excel", "Stakeholder Management", "Financial Modeling", "Tableau"),
    ),
    "mm": Role(
        ("Marketing Manager", "Brand Manager"),
        "Marketing",
        ("Salesforce CRM", "SEO", "Campaign Management", "Excel", "Copywriting", "Analytics"),
    ),
    "acc": Role(
        ("Staff Accountant", "Accountant", "Sr. Staff Accountant"),
        "Finance",
        ("Excel", "Intuit QuickBooks", "GAAP", "Reconciliation", "SAS", "Auditing"),
    ),
    "csr": Role(
        ("Customer Service Representative", "Call Center Agent", "Customer Care Specialist"),
        "Support",
        ("Salesforce CRM", "Communication", "Zendesk", "Ticketing", "Excel", "De-escalation"),
    ),
    "rn": Role(
        ("Registered Nurse", "Staff Nurse", "RN"),
        "Clinical",
        ("Epic Systems", "Patient Care", "Triage", "BLS", "Communication", "Charting"),
    ),
}  # fmt: skip

# Next-role probabilities; the diagonal is a same-role move (e.g. a promotion).
MOVES: dict[str, dict[str, float]] = {
    "swe": {"swe": 0.35, "ds": 0.25, "sa": 0.25, "mc": 0.15},
    "ds": {"ds": 0.3, "swe": 0.3, "mc": 0.2, "sa": 0.2},
    "sa": {"sa": 0.3, "swe": 0.25, "mc": 0.25, "ds": 0.2},
    "mc": {"mc": 0.3, "mm": 0.3, "acc": 0.2, "sa": 0.2},
    "mm": {"mm": 0.4, "mc": 0.4, "csr": 0.2},
    "acc": {"acc": 0.4, "mc": 0.4, "sa": 0.2},
    "csr": {"csr": 0.3, "mm": 0.4, "sa": 0.3},
    "rn": {"rn": 0.6, "csr": 0.4},
}
START = {
    "swe": 0.2,
    "ds": 0.05,
    "sa": 0.1,
    "mc": 0.1,
    "mm": 0.1,
    "acc": 0.15,
    "csr": 0.2,
    "rn": 0.1,
}
FIRST_START = (pd.Timestamp("2008-01-01"), pd.Timestamp("2016-12-31"))
TENURE_DAYS = (365, 1460)


def generate(config: SyntheticConfig) -> CareerData:
    rng = np.random.default_rng(config.seed)
    keys = list(ROLES)

    def pick(dist: dict[str, float]) -> str:
        names = list(dist)
        p = np.array([dist[n] for n in names])
        return names[rng.choice(len(names), p=p / p.sum())]

    span = (FIRST_START[1] - FIRST_START[0]).days
    positions, skills = [], []
    for i in range(config.n_people):
        pid = f"p{i:05d}"
        role = pick(START)
        start = FIRST_START[0] + pd.Timedelta(days=int(rng.integers(0, span)))
        company = f"co{int(rng.integers(0, 50))}"
        held = []
        for j in range(int(rng.integers(2, 6))):
            if j > 0:
                role = pick(MOVES[role])
                if rng.random() < 0.5:
                    company = f"co{int(rng.integers(0, 50))}"
            spec = ROLES[role]
            tenure = pd.Timedelta(days=int(rng.integers(*TENURE_DAYS)))
            dept = None if rng.random() < config.missing_department_rate else spec.department
            held.append([pid, spec.titles[rng.integers(len(spec.titles))], start, start + tenure,
                         dept, company])  # fmt: skip
            n_sk = int(rng.integers(3, 6))
            for s in rng.choice(len(spec.skills), size=min(n_sk, len(spec.skills)), replace=False):
                skills.append([pid, spec.skills[s]])
            start = start + tenure + pd.Timedelta(days=1)
        held[-1][3] = None  # current role has no end date
        positions.extend(held)
        if rng.random() < 0.3:
            skills.append([pid, "Microsoft Office"])
    assert set(keys) == set(MOVES)
    pos = pd.DataFrame(
        positions, columns=["person_id", "title", "start_date", "end_date", "department", "company"]
    )
    sk = pd.DataFrame(skills, columns=["person_id", "skill"])
    for col in ("start_date", "end_date"):
        # pandas has already turned None into NaT here, so test with isna, not `is None`.
        pos[col] = pos[col].map(lambda v: None if pd.isna(v) else v.date().isoformat())
    return career_data_from_frames(pos, sk)
