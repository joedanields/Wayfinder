"""Typed configuration loaded from YAML.

Unknown keys are rejected (``extra="forbid"``), so a typo in a config file fails loudly
instead of silently running the default. Fields tagged ``D-###`` are decisions the
author owns; see DECISIONS.md.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")

RatingDomain = Literal["skills", "knowledge", "abilities", "work_activities"]
SkillDomain = Literal["skills", "knowledge", "abilities", "work_activities", "technology", "tools"]
TitleSource = Literal["canonical", "alternate", "short", "reported"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsConfig(_Strict):
    onet_raw: Path = Path("data/raw/onet")
    onet_interim: Path = Path("data/interim/onet")
    artifacts: Path = Path("artifacts")


class OntologyConfig(_Strict):
    # D-001: how fine the skill vocabulary is.
    granularity: Literal["coarse", "fine", "two_level"] = "two_level"
    # D-002: which O*NET domains contribute skills.
    domains: tuple[SkillDomain, ...] = ("skills", "knowledge", "technology", "tools")
    # D-003: share of a specific tool's weight credited to its commodity (two_level only).
    parent_propagation: float = Field(1.0, ge=0.0, le=1.0)
    # D-004: examples O*NET lists under more than one commodity.
    commodity_conflict: Literal["mode", "split"] = "mode"
    # Optional CSV (alias,target) of hand-curated skill aliases; target is a catalogue key.
    alias_file: Path | None = None


class TitleConfig(_Strict):
    sources: tuple[TitleSource, ...] = ("canonical", "alternate", "short", "reported")
    strip_seniority: bool = True
    # D-005: how P(occupation | title) is split when one title names several occupations.
    ambiguous: Literal["uniform", "alias_count"] = "uniform"
    # D-006: fuzzy fallback for titles with no exact alias.
    fuzzy: bool = True
    fuzzy_top_n: int = Field(3, ge=1)
    fuzzy_relative_cutoff: float = Field(0.8, gt=0.0, le=1.0)
    fuzzy_min_coverage: float = Field(0.5, ge=0.0, le=1.0)
    bm25_k1: float = Field(1.2, gt=0.0)
    bm25_b: float = Field(0.75, ge=0.0, le=1.0)


class PriorConfig(_Strict):
    # D-010: rank by how much matched occupations use a skill, or by how much it
    # distinguishes them.
    weighting: Literal["frequency", "tfidf"] = "tfidf"
    # D-007: how an O*NET rating becomes a weight in [0, 1].
    rating_weight: Literal["importance", "importance_x_level", "binary"] = "importance"
    binary_threshold: float = Field(3.0, ge=1.0, le=5.0)
    drop_suppressed: bool = True
    # D-008: balance between rated elements and listed technologies/tools.
    domain_weights: dict[SkillDomain, Annotated[float, Field(ge=0.0)]] = Field(default_factory=dict)
    domain_balance: Literal["none", "equal_mass"] = "none"
    # D-009: combining several catalogue nodes that project onto one skill.
    aggregation: Literal["max", "sum"] = "max"
    # D-011: where P(skill | title) is estimated from. Postings are TBD (no data).
    source: Literal["onet"] = "onet"


class SkillGraphConfig(_Strict):
    # D-018: how skill co-occurrence is weighted and pruned.
    weighting: Literal["npmi", "cosine"] = "npmi"
    min_support: int = Field(2, ge=1)
    top_k: int = Field(20, ge=1)
    min_weight: float = Field(0.0, ge=-1.0, le=1.0)


class TransitionGraphConfig(_Strict):
    # D-019: what a node is, and the smallest edge worth keeping.
    node: Literal["occupation", "title"] = "occupation"
    min_count: int = Field(1, ge=1)


class GraphConfig(_Strict):
    skill: SkillGraphConfig = SkillGraphConfig()
    transition: TransitionGraphConfig = TransitionGraphConfig()


class WayfinderConfig(_Strict):
    paths: PathsConfig = PathsConfig()
    ontology: OntologyConfig = OntologyConfig()
    titles: TitleConfig = TitleConfig()
    priors: PriorConfig = PriorConfig()
    graph: GraphConfig = GraphConfig()


def load_config(path: Path | None = None) -> WayfinderConfig:
    """Load ``path``; with no path, use configs/default.yaml if present, else code defaults."""
    if path is None:
        if not DEFAULT_CONFIG_PATH.is_file():
            return WayfinderConfig()
        path = DEFAULT_CONFIG_PATH
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return WayfinderConfig.model_validate(data)


def config_digest(model: BaseModel) -> str:
    """Short stable hash of a config, for naming artefacts."""
    payload = json.dumps(model.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]
