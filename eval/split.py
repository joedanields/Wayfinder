"""Temporal holdout (CLAUDE.md evaluation contract, D-012).

Cut every career at time T. Training sees only positions that *started* before T,
and only moves whose destination started before T. For each person, the test case is
the role held at T (the last one started before T) and the actual next role (the
first started at or after T, within ``horizon_days``).

No random splitting happens anywhere. The one thing that can still leak is the
undated skill snapshot (D-017), which is documented rather than hidden.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable

import pandas as pd

from eval.config import SplitConfig
from eval.labels import Labeler
from eval.protocol import EvalCase, Query, TrainData
from wayfinder.ingest.transitions import CareerData

DepartmentFn = Callable[[str | None, str], str | None]


def choose_cutoff(positions: pd.DataFrame, config: SplitConfig) -> pd.Timestamp:
    """``cutoff_date`` if set, otherwise the ``cutoff_quantile`` of move dates.

    A move date is the start of any position that is not a person's first.
    """
    if config.cutoff_date is not None:
        return pd.Timestamp(config.cutoff_date)
    first = positions.groupby("person_id")["start_date"].transform("min")
    moves = positions.loc[positions["start_date"] > first, "start_date"]
    if moves.empty:
        raise ValueError("no moves in the career data; cannot choose a temporal cutoff")
    return pd.Timestamp(moves.quantile(config.cutoff_quantile)).normalize()


def _same_company(a: object, b: object) -> bool:
    return isinstance(a, str) and isinstance(b, str) and a == b


def temporal_split(
    career: CareerData,
    labeler: Labeler,
    department: DepartmentFn,
    config: SplitConfig,
    drop_same_label: bool,
) -> tuple[TrainData, list[EvalCase], dict]:
    pos = career.positions.sort_values(["person_id", "start_date"], kind="stable").copy()
    pos["label"] = pos["title"].map(labeler.label).astype(object)
    pos["department_eff"] = [
        department(d if isinstance(d, str) else None, t)
        for d, t in zip(pos["department"], pos["title"], strict=True)
    ]
    cutoff = choose_cutoff(pos, config)
    before = pos[pos["start_date"] < cutoff]

    nxt = pos.groupby("person_id").shift(-1)
    pairs = pd.DataFrame(
        {
            "person_id": pos["person_id"],
            "from_title": pos["title"],
            "from_label": pos["label"],
            "from_department": pos["department_eff"],
            "from_company": pos["company"],
            "to_title": nxt["title"],
            "to_label": nxt["label"],
            "to_company": nxt["company"],
            "move_date": nxt["start_date"],
        }
    )
    pairs = pairs[pairs["move_date"].notna() & (pairs["move_date"] < cutoff)]
    labelled = pairs["from_label"].notna() & pairs["to_label"].notna()
    keep = labelled
    if config.internal_moves_only:
        companies = zip(pairs["from_company"], pairs["to_company"], strict=True)
        internal = [_same_company(a, b) for a, b in companies]
        keep = keep & pd.Series(internal, index=pairs.index)
    transitions = pairs[keep].drop(columns=["from_company", "to_company"]).reset_index(drop=True)

    train_people = set(before["person_id"])
    skills = career.person_skills
    train = TrainData(
        cutoff=cutoff,
        positions=before.reset_index(drop=True),
        transitions=transitions,
        person_skills=skills[skills["person_id"].isin(train_people)].reset_index(drop=True),
        candidate_labels=frozenset(before["label"].dropna()),
    )

    skills_by_person = skills.groupby("person_id")["skill"].agg(tuple).to_dict()
    dropped: Counter[str] = Counter()
    cases: list[EvalCase] = []
    for pid, group in pos.groupby("person_id", sort=True):
        hist = group[group["start_date"] < cutoff]
        future = group[group["start_date"] >= cutoff]
        if hist.empty:
            dropped["no_position_before_cutoff"] += 1
            continue
        if future.empty:
            dropped["no_move_after_cutoff"] += 1
            continue
        cur, nxt_row = hist.iloc[-1], future.iloc[0]
        if config.horizon_days and (nxt_row["start_date"] - cutoff).days > config.horizon_days:
            dropped["move_beyond_horizon"] += 1
            continue
        if pd.isna(cur["label"]) or pd.isna(nxt_row["label"]):
            dropped["unlabelled_title"] += 1
            continue
        if config.internal_moves_only and not _same_company(cur["company"], nxt_row["company"]):
            dropped["not_internal"] += 1
            continue
        if drop_same_label and cur["label"] == nxt_row["label"]:
            dropped["same_label_move"] += 1
            continue
        person_skills = tuple(dict.fromkeys(skills_by_person.get(pid, ())))
        query = Query(
            query_id=str(pid),
            person_id=str(pid),
            as_of=cutoff,
            current_title=cur["title"],
            current_label=cur["label"],
            department=cur["department_eff"],
            tenure_days=int((cutoff - cur["start_date"]).days),
            history_titles=tuple(hist["title"].iloc[:-1]),
            skills=person_skills,
            full_n_skills=len(person_skills),
        )
        cases.append(EvalCase(query, frozenset({nxt_row["label"]})))

    in_pool = sum(1 for c in cases if c.truth <= train.candidate_labels)
    stats = {
        "cutoff": cutoff.date().isoformat(),
        "people": int(pos["person_id"].nunique()),
        "positions": len(pos),
        "unlabelled_positions": int(pos["label"].isna().sum()),
        "train_positions": len(before),
        "train_transitions": len(transitions),
        "train_transitions_dropped_unlabelled": int((~labelled).sum()),
        "candidate_labels": len(train.candidate_labels),
        "test_cases": len(cases),
        "test_dropped": dict(sorted(dropped.items())),
        # Upper bound on recall for every method: a truth never seen in training
        # cannot be recommended by anything that only knows training labels.
        "truth_in_candidate_pool": in_pool / len(cases) if cases else None,
    }
    return train, cases, stats
