"""End-to-end harness runs on synthetic data. These assert *structure*, never values:
numbers from the synthetic world are not results."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from eval.baselines import BASELINE_NAMES
from eval.config import EvalConfig, load_eval_config
from eval.methods import WayfinderV0
from eval.retrieval_strategies import STRATEGY_NAMES
from eval.run import build_methods, main, run

REPO = Path(__file__).resolve().parents[1]


def test_eval_yaml_matches_code_defaults() -> None:
    assert load_eval_config(REPO / "configs" / "eval.yaml") == EvalConfig()


def _wayfinder_yaml(tmp_path: Path, onet_raw: Path) -> Path:
    wf = tmp_path / "wayfinder.yaml"
    wf.write_text(
        "paths:\n"
        f"  onet_raw: {onet_raw.as_posix()}\n"
        f"  onet_interim: {(tmp_path / 'interim').as_posix()}\n"
        f"  artifacts: {(tmp_path / 'artifacts').as_posix()}\n",
        encoding="utf-8",
    )
    return wf


@pytest.fixture(scope="module")
def smoke_config(tmp_path_factory, onet_fixture_dir: Path) -> EvalConfig:
    tmp_path = tmp_path_factory.mktemp("smoke")
    base = load_eval_config(REPO / "configs" / "eval_smoke.yaml")
    return base.model_copy(
        update={
            "wayfinder_config": _wayfinder_yaml(tmp_path, onet_fixture_dir),
            "output_dir": tmp_path / "out",
            "metrics": base.metrics.model_copy(update={"n_bootstrap": 50}),
        }
    )


@pytest.fixture(scope="module")
def smoke_run(smoke_config: EvalConfig) -> Path:
    return run(smoke_config).parent


def test_smoke_run_writes_every_artefact(smoke_run: Path) -> None:
    for name in ("report.md", "per_query.parquet", "curves.csv", "operating_points.csv",
                 "ranking.csv", "provenance.csv", "header.json", "eval_config.json",
                 "wayfinder_config.json", "curves_strict_title.svg",
                 "curves_occupation.svg"):  # fmt: skip
        assert (smoke_run / name).is_file(), name
    assert (smoke_run / "curves_occupation.svg").read_text("utf-8").startswith("<svg")


def test_report_has_both_definitions_and_curves_not_a_coverage_point(smoke_run: Path) -> None:
    text = (smoke_run / "report.md").read_text("utf-8")
    assert "SYNTHETIC DATA: NOT A RESULT" in text
    assert "## Correctness: strict title match (title-norm-v1)" in text
    assert "## Correctness: occupation via frozen resolver (occupation-v1)" in text
    assert "![coverage-precision curves, occupation](curves_occupation.svg)" in text
    assert "\n## Coverage\n" not in text  # no stand-alone coverage number any more
    header = json.loads((smoke_run / "header.json").read_text("utf-8"))
    assert [d["name"] for d in header["definitions"]] == ["strict_title", "occupation"]
    assert header["synthetic"] is True
    assert all(n == 0 for n in header["invalid_recommendations"].values())


def test_curves_are_monotone_and_bounded(smoke_run: Path) -> None:
    curves = pd.read_csv(smoke_run / "curves.csv", dtype={"bucket": str})
    assert set(curves["definition"]) == {"strict_title", "occupation"}
    assert set(curves["method"]) == {*BASELINE_NAMES, "wayfinder"}
    for _, g in curves.groupby(["definition", "method", "bucket"]):
        cov = g.sort_values("threshold")["coverage"].to_numpy()
        assert (cov[:-1] >= cov[1:] - 1e-12).all()
    assert (curves["precision_covered"].dropna() <= 0.2 + 1e-9).all()


def test_zero_skill_bucket_structure(smoke_run: Path) -> None:
    """Structural, not a result: with zero skills, skill cosine cannot recommend anything,
    under either definition, at any threshold."""
    ops = pd.read_csv(smoke_run / "operating_points.csv", dtype={"bucket": str, "target": str})
    zero = ops[(ops["bucket"] == "0") & (ops["method"] == "cosine_skills") & ops["reachable"]]
    assert set(zero["definition"]) == {"strict_title", "occupation"}
    assert (zero["coverage"] == 0.0).all()


def test_both_definitions_cannot_be_switched_off() -> None:
    with pytest.raises(ValidationError):
        EvalConfig.model_validate({"truth": {"definitions": ["strict_title"]}})
    with pytest.raises(ValidationError):
        EvalConfig.model_validate({"labels": {"strategy": "occupation"}})


def test_missing_onet_exits_2_with_pointer(tmp_path: Path, capsys) -> None:
    cfg = tmp_path / "eval.yaml"
    wf = _wayfinder_yaml(tmp_path, tmp_path / "no_onet")
    cfg.write_text(f"wayfinder_config: {wf.as_posix()}\ndata:\n  source: synthetic\n", "utf-8")
    assert main(["--config", str(cfg)]) == 2
    assert "data/README.md" in capsys.readouterr().err


def test_missing_career_data_exits_2_with_pointer(
    tmp_path: Path, onet_fixture_dir: Path, capsys
) -> None:
    cfg = tmp_path / "eval.yaml"
    wf = _wayfinder_yaml(tmp_path, onet_fixture_dir)
    cfg.write_text(
        f"wayfinder_config: {wf.as_posix()}\n"
        "data:\n"
        f"  positions: {(tmp_path / 'p.csv').as_posix()}\n"
        f"  person_skills: {(tmp_path / 's.csv').as_posix()}\n",
        encoding="utf-8",
    )
    assert main(["--config", str(cfg)]) == 2
    assert "data/README.md" in capsys.readouterr().err


def test_wayfinder_runs_beside_the_baselines(smoke_run: Path) -> None:
    header = json.loads((smoke_run / "header.json").read_text("utf-8"))
    assert header["methods"] == [*BASELINE_NAMES, "wayfinder"]
    assert header["invalid_recommendations"]["wayfinder"] == 0


def test_wayfinder_covers_thin_profiles_that_skill_cosine_cannot(smoke_run: Path) -> None:
    """Structural, not a result: with zero skills recorded, a title-only profile still
    produces candidates, while a baseline that only knows skill strings cannot."""
    ops = pd.read_csv(smoke_run / "operating_points.csv", dtype={"bucket": str, "target": str})
    zero = ops[(ops["bucket"] == "0") & (ops["target"] == "max")].set_index(
        ["definition", "method"]
    )
    for definition in ("strict_title", "occupation"):
        assert zero.loc[(definition, "cosine_skills"), "coverage"] == 0.0
        assert zero.loc[(definition, "wayfinder"), "coverage"] > 0.0


def test_provenance_names_the_strategy_that_surfaced_each_hit(smoke_run: Path) -> None:
    provenance = pd.read_csv(smoke_run / "provenance.csv")
    assert set(provenance["method"]) == {"wayfinder"}
    assert set(provenance["strategy"]) <= set(STRATEGY_NAMES)
    assert provenance["share_of_hits"].between(0, 1).all()
    assert (smoke_run / "report.md").read_text("utf-8").count("### Retrieval provenance") == 2


def test_wayfinder_can_be_switched_off(smoke_config: EvalConfig) -> None:
    baselines_only = smoke_config.model_copy(
        update={"wayfinder": smoke_config.wayfinder.model_copy(update={"models": ()})}
    )
    assert [m.name for m in build_methods(baselines_only, None, None)] == list(BASELINE_NAMES)
    methods = build_methods(smoke_config, None, None)
    assert isinstance(methods[-1], WayfinderV0)


def test_report_template_matches_the_generated_structure(smoke_run: Path) -> None:
    """eval/REPORT_TEMPLATE.md must be the exact shape a real run fills in, so the
    template cannot drift away from the generator."""
    template = (REPO / "eval" / "REPORT_TEMPLATE.md").read_text("utf-8")
    generated = (smoke_run / "report.md").read_text("utf-8")
    headings = [line for line in template.splitlines() if line.startswith("#")]
    assert headings == [line for line in generated.splitlines() if line.startswith("#")]
    assert "TBD" in template
    assert "TEMPLATE, NOT A RESULT" in template
