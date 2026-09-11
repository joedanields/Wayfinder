"""Evaluation config. Fields tagged D-### are author-owned decisions (DECISIONS.md)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

MethodName = Literal["cosine_skills", "dept_popularity", "bm25_titles"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SyntheticConfig(_Strict):
    n_people: int = Field(400, ge=10)
    seed: int = 0
    missing_department_rate: float = Field(0.1, ge=0.0, le=1.0)


class DataConfig(_Strict):
    source: Literal["files", "synthetic"] = "files"
    positions: Path = Path("data/raw/transitions/positions.csv")
    person_skills: Path = Path("data/raw/transitions/person_skills.csv")
    # Source column name -> schema column name, e.g. {"job_title": "title"}.
    column_map: dict[str, str] = Field(default_factory=dict)
    synthetic: SyntheticConfig = SyntheticConfig()


class SplitConfig(_Strict):
    # D-012: where the temporal cut falls and which moves count as test cases.
    cutoff_date: dt.date | None = None
    cutoff_quantile: float = Field(0.8, gt=0.0, lt=1.0)
    horizon_days: int | None = Field(730, ge=1)
    internal_moves_only: bool = False


class LabelConfig(_Strict):
    # D-013: what counts as a correct prediction.
    strategy: Literal["occupation", "normalized_title", "soc_major_group"] = "occupation"
    drop_same_label_moves: bool = True


class ThinningConfig(_Strict):
    # D-014: how sparse profiles are simulated and bucketed.
    mode: Literal["simulated", "natural"] = "simulated"
    levels: tuple[int, ...] = (0, 1, 3, 5, 10)
    include_full: bool = True
    population: Literal["common", "all_eligible"] = "common"
    seed: int = 0
    bucket_edges: tuple[int, ...] = (0, 1, 2, 4, 6, 11, 21)

    @field_validator("bucket_edges")
    @classmethod
    def _edges_increasing_from_zero(cls, v: tuple[int, ...]) -> tuple[int, ...]:
        if not v or v[0] != 0 or list(v) != sorted(set(v)):
            raise ValueError("bucket_edges must start at 0 and be strictly increasing")
        return v

    @field_validator("levels")
    @classmethod
    def _levels_non_negative(cls, v: tuple[int, ...]) -> tuple[int, ...]:
        if any(k < 0 for k in v):
            raise ValueError("thinning levels must be >= 0")
        return tuple(sorted(set(v)))


class MetricsConfig(_Strict):
    precision_k: int = Field(5, ge=1)
    recall_k: int = Field(10, ge=1)
    # Recommendations requested per query. MRR is computed over these.
    k_max: int = Field(100, ge=1)
    # D-015: a recommendation is shown, and so counts for coverage, iff score > min_score.
    min_score: float = 0.0
    min_score_overrides: dict[str, float] = Field(default_factory=dict)
    n_bootstrap: int = Field(1000, ge=0)
    ci_level: float = Field(0.95, gt=0.0, lt=1.0)
    seed: int = 0


class BaselineConfig(_Strict):
    methods: tuple[MethodName, ...] = ("cosine_skills", "dept_popularity", "bm25_titles")
    # D-016: baseline details that decide whether the comparison is fair.
    department_source: Literal["field", "soc_major_group", "auto"] = "auto"
    popularity_fallback: Literal["none", "global"] = "none"
    bm25_k1: float = Field(1.2, gt=0.0)
    bm25_b: float = Field(0.75, ge=0.0, le=1.0)


class EvalConfig(_Strict):
    # Wayfinder config supplying O*NET paths and title resolution (for occupation
    # labels and the department proxy). None means configs/default.yaml.
    wayfinder_config: Path | None = None
    output_dir: Path = Path("artifacts/eval")
    data: DataConfig = DataConfig()
    split: SplitConfig = SplitConfig()
    labels: LabelConfig = LabelConfig()
    thinning: ThinningConfig = ThinningConfig()
    metrics: MetricsConfig = MetricsConfig()
    baselines: BaselineConfig = BaselineConfig()


def load_eval_config(path: Path | None) -> EvalConfig:
    if path is None:
        return EvalConfig()
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return EvalConfig.model_validate(data)
