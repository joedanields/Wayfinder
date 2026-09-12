"""Parsing seniority out of a job title (D-025).

A title is split into a *function* (what the work is) and a *level* (how senior).
"Senior Software Engineer" is the function "software engineer" at level 3, and
"Software Engineer" is the same function at level 2. That is what lets retrieval
propose the obvious next step, which the transition graph cannot when its nodes are
occupations (D-019): the promotion is a self-move there.

The ladder is deliberately small and only contains modifiers with one reading in a
title. Words that name a different job rather than a rank ("manager", "director",
"head", "chief") are left out: they change the function, not the level, and the
function key keeps them.
"""

from __future__ import annotations

from wayfinder.text.normalize import normalize_title

DEFAULT_LEVEL = 2
SENIORITY_LADDER: dict[str, int] = {
    "intern": 0,
    "trainee": 0,
    "junior": 1,
    "entry": 1,
    "i": 2,
    "ii": 3,
    "senior": 3,
    "iii": 4,
    "iv": 4,
    "lead": 4,
    "principal": 4,
    "staff": 4,
}
# "level" only ever qualifies another marker ("entry level"), so it is dropped but
# never sets a level of its own.
FILLER = frozenset({"level"})


def parse_seniority(title: str) -> tuple[str, int]:
    """(function key, level). The function key is the title without rank words."""
    tokens = normalize_title(title).split()
    levels = [SENIORITY_LADDER[t] for t in tokens if t in SENIORITY_LADDER]
    function = [t for t in tokens if t not in SENIORITY_LADDER and t not in FILLER]
    # A title made only of rank words ("senior") keeps them: it has no other function.
    key = " ".join(function) if function else " ".join(tokens)
    return key, max(levels) if levels else DEFAULT_LEVEL
