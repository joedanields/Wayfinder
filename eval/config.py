"""Evaluation config. Fields tagged D-### are author-owned decisions (DECISIONS.md)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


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


class TruthConfig(_Strict):
    # D-013. Both correctness definitions (strict title, frozen-resolver occupation)
    # are always computed and reported; there is no switch to turn either off. These
    # keys only set how edge cases are treated.
    drop_same_label_moves: bool = True
    occupation_ambiguous: Literal["accept_any", "drop"] = "accept_any"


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
    # Recommendations kept per query after labelling. MRR and the retrieval ceiling
    # are computed over these.
    k_max: int = Field(100, ge=1)
    # D-015: coverage is a curve over each method's own score thresholds. These keys
    # set how finely the curve is sampled and which points are tabulated. None of
    # them is a threshold on any method.
    curve_points: int = Field(21, ge=2)
    coverage_targets: tuple[float, ...] = (0.8, 0.5, 0.2)
    n_bootstrap: int = Field(1000, ge=0)
    ci_level: float = Field(0.95, gt=0.0, lt=1.0)
    seed: int = 0

    @field_validator("coverage_targets")
    @classmethod
    def _targets_in_unit_interval(cls, v: tuple[float, ...]) -> tuple[float, ...]:
        if any(not 0.0 < c <= 1.0 for c in v):
            raise ValueError("coverage_targets must be in (0, 1]")
        return tuple(sorted(set(v), reverse=True))


class BaselineConfig(_Strict):
    # All three baselines are always run (CLAUDE.md); there is no switch to drop one.
    # D-016: baseline details that decide whether the comparison is fair.
    department_source: Literal["field", "soc_major_group", "auto"] = "auto"
    popularity_fallback: Literal["none", "global"] = "none"
    bm25_k1: float = Field(1.2, gt=0.0)
    bm25_b: float = Field(0.75, ge=0.0, le=1.0)


class ModelConfig(_Strict):
    """Wayfinder itself, run alongside the three baselines."""

    # Empty tuple runs baselines only, which is the ablation.
    models: tuple[Literal["wayfinder"], ...] = ("wayfinder",)


class EvalConfig(_Strict):
    # Wayfinder config supplying O*NET paths (the frozen resolver reads the alias table
    # from the ingested IR). None means configs/default.yaml.
    wayfinder_config: Path | None = None
    output_dir: Path = Path("artifacts/eval")
    data: DataConfig = DataConfig()
    split: SplitConfig = SplitConfig()
    truth: TruthConfig = TruthConfig()
    thinning: ThinningConfig = ThinningConfig()
    metrics: MetricsConfig = MetricsConfig()
    baselines: BaselineConfig = BaselineConfig()
    wayfinder: ModelConfig = ModelConfig()


def load_eval_config(path: Path | None) -> EvalConfig:
    if path is None:
        return EvalConfig()
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return EvalConfig.model_validate(data)
