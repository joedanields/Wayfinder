"""Baseline 1: cosine similarity over raw skill strings.

"Raw" means only case and whitespace are normalised. There is no ontology, no alias
resolution and no hierarchy. That is the point of the baseline: it measures what
skill *strings* alone can do.

A role is represented by counting, over every training person who held it, the skill
strings on their profile. A query is its (binary) set of skill strings, and its score
against a role is cosine similarity. A query with no skills gets no recommendations.
That is exactly the thin-profile failure this project exists to fix, so it must show
up as lost coverage rather than be papered over.
"""

from __future__ import annotations

import math
from collections import defaultdict

from eval.protocol import Query, Recommendation, TrainData


def raw_skill_key(skill: str) -> str:
    return " ".join(skill.casefold().split())


class CosineSkills:
    name = "cosine_skills"

    def fit(self, train: TrainData) -> None:
        holders = train.positions[["person_id", "role"]].dropna().drop_duplicates()
        skills = train.person_skills.assign(
            skill=train.person_skills["skill"].map(raw_skill_key)
        ).drop_duplicates()
        counts = holders.merge(skills, on="person_id").groupby(["role", "skill"]).size()
        self._index: dict[str, list[tuple[str, int]]] = defaultdict(list)
        sq: dict[str, float] = defaultdict(float)
        for (role, skill), n in counts.items():
            self._index[skill].append((role, int(n)))
            sq[role] += float(n) ** 2
        self._norm = {role: math.sqrt(v) for role, v in sq.items()}

    def recommend(self, query: Query, k: int) -> list[Recommendation]:
        q = {raw_skill_key(s) for s in query.skills}
        q.discard("")
        if not q:
            return []
        dot: dict[str, float] = defaultdict(float)
        for skill in q:
            for role, n in self._index.get(skill, ()):
                dot[role] += n
        q_norm = math.sqrt(len(q))
        scored = [(role, v / (q_norm * self._norm[role])) for role, v in dot.items()]
        scored.sort(key=lambda rs: (-rs[1], rs[0]))
        return [Recommendation(role, score) for role, score in scored[:k]]
