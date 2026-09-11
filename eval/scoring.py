"""Recommendations to per-definition outcomes.

Methods recommend roles. A correctness definition maps every recommended role, the
person's current title and the actual next title into its own label space. A
recommendation list is then scored in that space:

1. Canonical order: score descending, then role id. Every method's ties are broken
   the same way, so no method's internal tie-breaking can matter.
2. Scores <= 0 mean "no evidence" and are dropped.
3. Each role expands into its labels. A role whose title names two occupations under
   the frozen resolver expands into both, in code order.
4. Labels equal to one of the person's current labels are removed, because a move to
   where you already are is not a recommendation. A repeated label keeps its first,
   highest-scored position.
5. The list is truncated at ``k_max``.

The list is sorted by score, so "show only items scoring at least τ" is always a
prefix of it. That is why an ``Outcome`` of four numbers per query is enough to
compute the whole coverage-precision curve without re-ranking at each threshold.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from eval.protocol import EvalCase, Recommendation
from eval.thinning import bucket_label
from eval.truth import CorrectnessDefinition

LabelFn = Callable[[str], frozenset[str]]
Ranked = list[tuple[str, float, frozenset[str]]]


def canonical_order(recs: Sequence[Recommendation]) -> list[Recommendation]:
    return sorted(recs, key=lambda r: (-r.score, r.role))


def rank_labels(
    recs: Sequence[Recommendation], label_of: LabelFn, exclude: frozenset[str], k_max: int
) -> Ranked:
    out: Ranked = []
    seen: set[str] = set()
    for rec in canonical_order(recs):
        if not rec.score > 0:
            continue
        for label in sorted(label_of(rec.role)):
            if label in exclude or label in seen:
                continue
            seen.add(label)
            out.append((label, float(rec.score), rec.sources))
            if len(out) >= k_max:
                return out
    return out


@dataclass(frozen=True)
class Outcome:
    n_items: int
    top_score: float  # NaN when nothing is shown
    hit_rank: int  # 0-based rank of the first acceptable label; -1 if none within k_max
    hit_score: float  # NaN when there is no hit
    hit_sources: str  # "+"-joined retrieval sources of the hit, "" if none reported


def outcome(ranked: Ranked, truth: frozenset[str]) -> Outcome:
    top = ranked[0][1] if ranked else math.nan
    for i, (label, score, sources) in enumerate(ranked):
        if label in truth:
            return Outcome(len(ranked), top, i, score, "+".join(sorted(sources)))
    return Outcome(len(ranked), top, -1, math.nan, "")


@dataclass(frozen=True)
class LabelledCase:
    case: EvalCase
    truth: frozenset[str]
    current: frozenset[str]


def label_cases(
    cases: Sequence[EvalCase], definition: CorrectnessDefinition, drop_same_label: bool
) -> tuple[list[LabelledCase], dict[str, int]]:
    """Label every case under ``definition``. Drop counts are per person, not per query."""
    kept: list[LabelledCase] = []
    dropped: dict[str, set[str]] = {"no_truth_label": set(), "same_label_move": set()}
    for case in cases:
        truth = definition.label(case.next_title)
        current = definition.label(case.query.current_title)
        if not truth:
            dropped["no_truth_label"].add(case.query.person_id)
            continue
        if drop_same_label and truth & current:
            dropped["same_label_move"].add(case.query.person_id)
            continue
        kept.append(LabelledCase(case, truth, current))
    return kept, {reason: len(people) for reason, people in dropped.items()}


def score_definition(
    definition: CorrectnessDefinition,
    methods: Sequence[str],
    cases: Sequence[EvalCase],
    recs: Mapping[tuple[str, str], Sequence[Recommendation]],
    candidate_roles: frozenset[str],
    drop_same_label: bool,
    k_max: int,
    bucket_edges: Sequence[int],
) -> tuple[pd.DataFrame, dict]:
    labelled, dropped = label_cases(cases, definition, drop_same_label)
    pool: set[str] = set()
    for role in candidate_roles:
        pool |= definition.label(role)

    rows = []
    for method in methods:
        for lc in labelled:
            q = lc.case.query
            ranked = rank_labels(recs[(method, q.query_id)], definition.label, lc.current, k_max)
            o = outcome(ranked, lc.truth)
            rows.append(
                {
                    "definition": definition.name,
                    "method": method,
                    "query_id": q.query_id,
                    "person_id": q.person_id,
                    "n_skills": q.n_skills,
                    "full_n_skills": q.full_n_skills,
                    "bucket": bucket_label(q.n_skills, bucket_edges),
                    "n_items": o.n_items,
                    "top_score": o.top_score,
                    "hit_rank": o.hit_rank,
                    "hit_score": o.hit_score,
                    "hit_sources": o.hit_sources,
                    "truth_in_pool": bool(lc.truth & pool),
                }
            )
    by_person = {lc.case.query.person_id: bool(lc.truth & pool) for lc in labelled}
    stats = {
        "name": definition.name,
        "title": definition.title,
        "version": definition.version,
        "people": len(by_person),
        "queries": len(labelled),
        "dropped_people": dropped,
        # Upper bound on recall for every method: a truth label that no training role
        # maps to cannot be recommended by anything that recommends training roles.
        "truth_in_candidate_pool": (
            sum(by_person.values()) / len(by_person) if by_person else None
        ),
    }
    return pd.DataFrame(rows, columns=PER_QUERY_COLUMNS), stats


PER_QUERY_COLUMNS = [
    "definition", "method", "query_id", "person_id", "n_skills", "full_n_skills", "bucket",
    "n_items", "top_score", "hit_rank", "hit_score", "hit_sources", "truth_in_pool",
]  # fmt: skip
