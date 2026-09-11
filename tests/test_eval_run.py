"""End-to-end harness runs on synthetic data. These assert *structure*, never values:
numbers from the synthetic world are not results."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from eval.config import EvalConfig, load_eval_config
from eval.run import main, run

REPO = Path(__file__).resolve().parents[1]


def test_eval_yaml_matches_code_defaults() -> None:
    assert load_eval_config(REPO / "configs" / "eval.yaml") == EvalConfig()


@pytest.fixture
def smoke_config(tmp_path: Path, onet_fixture_dir: Path) -> EvalConfig:
    wf = tmp_path / "wayfinder.yaml"
    wf.write_text(
        "paths:\n"
        f"  onet_raw: {onet_fixture_dir.as_posix()}\n"
        f"  onet_interim: {(tmp_path / 'interim').as_posix()}\n",
        encoding="utf-8",
    )
    base = load_eval_config(REPO / "configs" / "eval_smoke.yaml")
    return base.model_copy(
        update={
            "wayfinder_config": wf,
            "output_dir": tmp_path / "out",
            "metrics": base.metrics.model_copy(update={"n_bootstrap": 50}),
        }
    )


def test_smoke_run_end_to_end(smoke_config: EvalConfig) -> None:
    report = run(smoke_config)
    out = report.parent
    for name in ("per_query.parquet", "summary.csv", "header.json", "eval_config.json",
                 "wayfinder_config.json"):  # fmt: skip
        assert (out / name).is_file(), name
    text = report.read_text(encoding="utf-8")
    assert "SYNTHETIC DATA: NOT A RESULT" in text
    assert "same `occupation` label" in text

    summary = pd.read_csv(out / "summary.csv")
    assert set(summary["method"]) == {"cosine_skills", "dept_popularity", "bm25_titles"}
    assert {"0", "all"} <= set(summary["bucket"].astype(str))
    for col in ("coverage", "precision", "recall", "mrr"):
        assert summary[col].between(0, 1).all()
    assert (summary["precision"] <= 1 / 5 + 1e-9).all()  # one truth per person

    # Structural, not a result: with zero skills, skill cosine cannot recommend anything,
    # while the title- and department-based baselines are unaffected by thinning.
    zero = summary[summary["bucket"].astype(str) == "0"].set_index("method")
    assert zero.loc["cosine_skills", "coverage"] == 0.0
    assert zero.loc["bm25_titles", "coverage"] > 0.0

    header = json.loads((out / "header.json").read_text(encoding="utf-8"))
    assert header["synthetic"] is True
    assert header["split"]["test_cases"] > 0


def test_title_labels_need_no_onet(smoke_config: EvalConfig, tmp_path: Path) -> None:
    missing = tmp_path / "no_onet.yaml"
    missing.write_text(f"paths:\n  onet_raw: {(tmp_path / 'none').as_posix()}\n", "utf-8")
    cfg = smoke_config.model_copy(
        update={
            "wayfinder_config": missing,
            "labels": smoke_config.labels.model_copy(update={"strategy": "normalized_title"}),
            "baselines": smoke_config.baselines.model_copy(update={"department_source": "field"}),
        }
    )
    assert "normalized_title" in run(cfg).read_text(encoding="utf-8")


def test_missing_real_data_exits_2_with_pointer(tmp_path: Path, capsys) -> None:
    cfg = tmp_path / "eval.yaml"
    cfg.write_text(
        "labels:\n  strategy: normalized_title\n"
        "baselines:\n  department_source: field\n"
        "data:\n"
        f"  positions: {(tmp_path / 'p.csv').as_posix()}\n"
        f"  person_skills: {(tmp_path / 's.csv').as_posix()}\n",
        encoding="utf-8",
    )
    assert main(["--config", str(cfg)]) == 2
    assert "data/README.md" in capsys.readouterr().err
