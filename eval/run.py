"""Run the evaluation harness end to end.

    python -m eval.run --config configs/eval.yaml         # real data (TBD: none yet)
    python -m eval.run --config configs/eval_smoke.yaml   # synthetic plumbing check

Steps:

1. Load O*NET, then the career data.
2. Temporal split, then thinning.
3. Fit each method and collect its recommended roles.
4. Label and score under *both* correctness definitions.
5. Write the report to ``output_dir/<timestamp>_<config digest>/``.

The O*NET alias table is required even for the strict definition, because both
definitions are always reported.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from eval.baselines import BASELINE_NAMES, make_baseline
from eval.config import EvalConfig, load_eval_config
from eval.departments import DepartmentResolver
from eval.methods import WayfinderV0
from eval.protocol import Recommendation, Recommender, TrainData
from eval.report import write_report
from eval.scoring import score_definition
from eval.split import temporal_split
from eval.synthetic import generate
from eval.thinning import bucket_order, thin_cases
from eval.truth import build_definitions
from wayfinder.config import config_digest, load_config
from wayfinder.ingest.onet import load_ir
from wayfinder.ingest.schema import SchemaError
from wayfinder.ingest.transitions import CareerData, load_career_data


def _career(cfg: EvalConfig) -> CareerData:
    if cfg.data.source == "synthetic":
        return generate(cfg.data.synthetic)
    return load_career_data(cfg.data.positions, cfg.data.person_skills, cfg.data.column_map)


def collect(
    methods: Sequence[Recommender], train: TrainData, queries: Sequence, k: int
) -> tuple[dict[tuple[str, str], list[Recommendation]], dict[str, int]]:
    """Fit each method, then ask it for ``k`` roles per query.

    Roles outside the training catalogue are dropped and counted per method.
    """
    recs: dict[tuple[str, str], list[Recommendation]] = {}
    invalid: dict[str, int] = {}
    for method in methods:
        method.fit(train)
        bad = 0
        for case in queries:
            raw = method.recommend(case.query, k)
            valid = [r for r in raw if r.role in train.candidate_roles]
            bad += len(raw) - len(valid)
            recs[(method.name, case.query.query_id)] = valid
        invalid[method.name] = bad
    return recs, invalid


def build_methods(cfg: EvalConfig, ir, wayfinder_config) -> list[Recommender]:
    """The three baselines always, plus Wayfinder itself unless it is switched off."""
    methods: list[Recommender] = [make_baseline(name, cfg.baselines) for name in BASELINE_NAMES]
    if "wayfinder" in cfg.wayfinder.models:
        methods.append(WayfinderV0(ir, wayfinder_config))
    return methods


def run(cfg: EvalConfig) -> Path:
    wf = load_config(cfg.wayfinder_config)
    ir = load_ir(wf.paths.onet_raw, wf.paths.onet_interim)
    truth = build_definitions(ir.occupation_titles, cfg.truth.occupation_ambiguous)
    department = DepartmentResolver(cfg.baselines.department_source, truth.occupation.resolver)

    career = _career(cfg)
    train, cases, split_stats = temporal_split(career, department, cfg.split)
    split_stats["data_warnings"] = career.warnings
    queries = thin_cases(cases, cfg.thinning)

    m = cfg.metrics
    methods = build_methods(cfg, ir, wf)
    names = [method.name for method in methods]
    # A few extra, because current-role labels are removed after expansion.
    recs, invalid = collect(methods, train, queries, m.k_max + 10)

    frames, definitions = [], []
    for definition in truth:
        frame, stats = score_definition(
            definition, names, queries, recs, train.candidate_roles,
            cfg.truth.drop_same_label_moves, m.k_max, cfg.thinning.bucket_edges,
        )  # fmt: skip
        frames.append(frame)
        definitions.append(stats)
    per_query = pd.concat(frames, ignore_index=True)

    now = dt.datetime.now(dt.UTC)
    run_id = f"{now:%Y%m%dT%H%M%SZ}_{config_digest(cfg)}"
    header = {
        "run_id": run_id,
        "created_at": now.isoformat(timespec="seconds"),
        "synthetic": cfg.data.source == "synthetic",
        "data_source": (
            f"synthetic (eval/synthetic.py, seed {cfg.data.synthetic.seed})"
            if cfg.data.source == "synthetic"
            else f"{cfg.data.positions} + {cfg.data.person_skills}"
        ),
        "definitions": definitions,
        "onet_alias_digest": truth.occupation.resolver.alias_digest,
        "onet_release": ir.manifest.get("onet_release"),
        "thinning": (
            f"{cfg.thinning.mode}, levels {list(cfg.thinning.levels)}, "
            f"population {cfg.thinning.population}"
        ),
        "methods": names,
        "n_queries": len(queries),
        "invalid_recommendations": invalid,
        "split": split_stats,
        "metrics": m.model_dump(mode="json"),
        "eval_config_digest": config_digest(cfg),
        "wayfinder_config_digest": config_digest(wf),
    }
    return write_report(
        Path(cfg.output_dir) / run_id,
        per_query,
        header,
        m,
        names,
        bucket_order(cfg.thinning.bucket_edges),
        cfg.model_dump(mode="json"),
        wf.model_dump(mode="json"),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.run", description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/eval.yaml"))
    args = parser.parse_args(argv)
    try:
        report = run(load_eval_config(args.config))
    except (FileNotFoundError, SchemaError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    # The report uses characters (≥, ·, —) a Windows console code page cannot encode.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(report.read_text(encoding="utf-8"))
    print(f"\nreport written to {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
