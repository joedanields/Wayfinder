"""Typed configuration loaded from YAML.

Unknown keys are rejected (``extra="forbid"``), so a typo in a config file fails loudly
instead of silently running the default. Fields tagged ``D-###`` are decisions the
author owns; see DECISIONS.md.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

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


class WayfinderConfig(_Strict):
    paths: PathsConfig = PathsConfig()
    ontology: OntologyConfig = OntologyConfig()
    titles: TitleConfig = TitleConfig()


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
