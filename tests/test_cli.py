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
        f"  onet_interim: {(tmp_path / 'interim').as_posix()}\n"
        f"  artifacts: {(tmp_path / 'artifacts').as_posix()}\n",
        encoding="utf-8",
    )
    return cfg


def test_prior_prints_ranked_distribution(fixture_config: Path, capsys) -> None:
    assert main(["--config", str(fixture_config), "prior", "Software Engineer", "--top", "5"]) == 0
    out = capsys.readouterr().out
    assert "exact [tfidf, two_level]" in out
    assert "    5. " in out and "    6. " not in out


def test_prior_unresolvable_title(fixture_config: Path, capsys) -> None:
    assert main(["--config", str(fixture_config), "prior", "Member of Technical Staff"]) == 0
    assert "did not resolve" in capsys.readouterr().out


def test_build_prior_writes_artifact(fixture_config: Path, tmp_path: Path) -> None:
    assert main(["--config", str(fixture_config), "build-prior"]) == 0
    written = list((tmp_path / "artifacts" / "priors").glob("*/config.json"))
    assert len(written) == 1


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
