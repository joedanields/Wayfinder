from __future__ import annotations

from pathlib import Path

import pytest

from wayfinder.cli import main


@pytest.fixture
def fixture_config(tmp_path: Path, onet_fixture_dir: Path) -> Path:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "paths:\n"
        f"  onet_raw: {onet_fixture_dir.as_posix()}\n"
        f"  onet_interim: {(tmp_path / 'interim').as_posix()}\n",
        encoding="utf-8",
    )
    return cfg


def test_resolve_title(fixture_config: Path, capsys) -> None:
    assert main(["--config", str(fixture_config), "resolve-title", "Associate, Strategy"]) == 0
    out = capsys.readouterr().out
    assert "fuzzy" in out and "13-1111.00" in out


def test_resolve_skill(fixture_config: Path, capsys) -> None:
    assert main(["--config", str(fixture_config), "resolve-skill", "Excel"]) == 0
    out = capsys.readouterr().out
    assert "tx:microsoft-excel" in out and "two_level" in out


def test_ingest_uses_config_paths(fixture_config: Path, tmp_path: Path) -> None:
    assert main(["--config", str(fixture_config), "ingest"]) == 0
    assert (tmp_path / "interim" / "manifest.json").is_file()
