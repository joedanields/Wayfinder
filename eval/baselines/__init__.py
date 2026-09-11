"""The three baselines CLAUDE.md requires, always run and reported together."""

from __future__ import annotations

from eval.baselines.bm25_titles import BM25Titles
from eval.baselines.cosine_skills import CosineSkills
from eval.baselines.dept_popularity import DeptPopularity
from eval.config import BaselineConfig
from eval.protocol import Recommender

BASELINE_NAMES = ("cosine_skills", "dept_popularity", "bm25_titles")


def make_baseline(name: str, config: BaselineConfig) -> Recommender:
    if name == "cosine_skills":
        return CosineSkills()
    if name == "dept_popularity":
        return DeptPopularity(fallback=config.popularity_fallback)
    if name == "bm25_titles":
        return BM25Titles(k1=config.bm25_k1, b=config.bm25_b)
    raise ValueError(f"unknown baseline {name!r}")


__all__ = ["BASELINE_NAMES", "BM25Titles", "CosineSkills", "DeptPopularity", "make_baseline"]
