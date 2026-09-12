"""Candidate generation: vector, transition-graph and seniority strategies, fused."""

from wayfinder.retrieval.candidates import (
    SENIORITY,
    STRATEGIES,
    TRANSITION,
    VECTOR,
    Candidate,
    CandidateGenerator,
    fuse,
    strategy_recall,
)
from wayfinder.retrieval.catalogue import Role, RoleCatalogue
from wayfinder.retrieval.seniority import SENIORITY_LADDER, parse_seniority

__all__ = [
    "SENIORITY",
    "SENIORITY_LADDER",
    "STRATEGIES",
    "TRANSITION",
    "VECTOR",
    "Candidate",
    "CandidateGenerator",
    "Role",
    "RoleCatalogue",
    "fuse",
    "parse_seniority",
    "strategy_recall",
]
