"""Profile thinning and thinness buckets (D-014).

``simulated`` mode (the default) turns each test person into several queries: the
same person, the same truth, and k of their skills for each k in ``levels``. The
subsets are *nested*. One seeded permutation per person is taken, then its prefixes,
so the 3-skill profile contains the 1-skill profile. Differences between levels are
then purely about removing evidence, not about which random skills survived.

With ``population: common``, only people who have at least ``max(levels)`` skills are
used. Every bucket then contains the *same people*, so a difference between buckets
is caused by thinness rather than by who happens to be in each bucket.

``natural`` mode does no thinning and buckets people by the skills they actually have.
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from eval.config import ThinningConfig
from eval.protocol import EvalCase


def bucket_label(n: int, edges: Sequence[int]) -> str:
    """Bucket name for a skill count: edges (0, 1, 2, 4) give "0", "1", "2-3", "4+"."""
    if n < 0:
        raise ValueError("skill count must be >= 0")
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        if lo <= n < hi:
            return str(lo) if hi - lo == 1 else f"{lo}-{hi - 1}"
    return f"{edges[-1]}+"


def bucket_order(edges: Sequence[int]) -> list[str]:
    return [bucket_label(e, edges) for e in edges]


def _permuted(skills: Sequence[str], person_id: str, seed: int) -> list[str]:
    ordered = sorted(set(skills))
    rng = np.random.default_rng([seed, zlib.crc32(person_id.encode("utf-8"))])
    return [ordered[i] for i in rng.permutation(len(ordered))]


def thin_cases(cases: Sequence[EvalCase], config: ThinningConfig) -> list[EvalCase]:
    if config.mode == "natural":
        return list(cases)
    levels = list(config.levels)
    top = max(levels, default=0)
    pool = cases if config.population == "all_eligible" else [
        c for c in cases if c.query.full_n_skills >= top
    ]  # fmt: skip
    out: list[EvalCase] = []
    for case in pool:
        q = case.query
        order = _permuted(q.skills, q.person_id, config.seed)
        n = len(order)
        tagged = [(k, str(k)) for k in levels if k <= n]
        if config.include_full and n not in levels:
            tagged.append((n, "full"))
        for k, tag in tagged:
            thinned = replace(q, query_id=f"{q.person_id}@{tag}", skills=tuple(order[:k]))
            out.append(EvalCase(thinned, case.truth))
    return out
