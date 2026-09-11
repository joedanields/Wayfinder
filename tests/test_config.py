from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from wayfinder.config import WayfinderConfig, config_digest, load_config

REPO = Path(__file__).resolve().parents[1]


def test_default_yaml_matches_code_defaults() -> None:
    """configs/default.yaml documents the defaults; it must not drift from the code."""
    assert load_config(REPO / "configs" / "default.yaml") == WayfinderConfig()


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text("ontology:\n  granularty: coarse\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="granularty"):
        load_config(cfg)


def test_invalid_choice_is_rejected(tmp_path: Path) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text("ontology:\n  granularity: medium\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(cfg)


def test_partial_yaml_keeps_other_defaults(tmp_path: Path) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text("ontology:\n  granularity: coarse\n", encoding="utf-8")
    loaded = load_config(cfg)
    assert loaded.ontology.granularity == "coarse"
    assert loaded.titles == WayfinderConfig().titles


def test_digest_changes_with_config() -> None:
    a = WayfinderConfig()
    b = WayfinderConfig.model_validate({"ontology": {"granularity": "fine"}})
    assert config_digest(a) == config_digest(WayfinderConfig())
    assert config_digest(a) != config_digest(b)
