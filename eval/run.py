"""Run the evaluation harness end to end.

    python -m eval.run --config configs/eval.yaml         # real data (TBD: none yet)
    python -m eval.run --config configs/eval_smoke.yaml   # synthetic plumbing check

Steps: load career data, then label roles, then the temporal split, then thinning,
then fit and query each method, then score, then write the bucketed report to
``output_dir/<timestamp>_<config digest>/``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from eval.baselines import make_baseline
from eval.config import EvalConfig, load_eval_config
from eval.labels import NEEDS_RESOLVER, DepartmentResolver, make_labeler
from eval.metrics import score_query, shown
from eval.report import per_query_rows, summarize, write_report
from eval.split import temporal_split
from eval.synthetic import generate
from eval.thinning import thin_cases
from wayfinder.config import WayfinderConfig, config_digest, load_config
from wayfinder.ingest.schema import SchemaError
from wayfinder.ingest.transitions import CareerData, load_career_data


def _needs_resolver(cfg: EvalConfig) -> bool:
    return cfg.labels.strategy in NEEDS_RESOLVER or cfg.baselines.department_source != "field"


def _resolver(wf: WayfinderConfig):
    from wayfinder.ingest.onet import load_ir
    from wayfinder.ontology.titles import TitleResolver

    return TitleResolver.from_ir(load_ir(wf.paths.onet_raw, wf.paths.onet_interim), wf.titles)


def _career(cfg: EvalConfig) -> CareerData:
    if cfg.data.source == "synthetic":
        return generate(cfg.data.synthetic)
    return load_career_data(cfg.data.positions, cfg.data.person_skills, cfg.data.column_map)


def run(cfg: EvalConfig) -> Path:
    wf = load_config(cfg.wayfinder_config)
    resolver = _resolver(wf) if _needs_resolver(cfg) else None
    career = _career(cfg)
    labeler = make_labeler(cfg.labels.strategy, resolver)
    department = DepartmentResolver(cfg.baselines.department_source, resolver)
    train, cases, split_stats = temporal_split(
        career, labeler, department, cfg.split, cfg.labels.drop_same_label_moves
    )
    split_stats["data_warnings"] = career.warnings
    queries = thin_cases(cases, cfg.thinning)

    m = cfg.metrics
    edges = cfg.thinning.bucket_edges
    frames = []
    for name in cfg.baselines.methods:
        method = make_baseline(name, cfg.baselines)
        method.fit(train)
        min_score = m.min_score_overrides.get(name, m.min_score)
        scores = []
        for case in queries:
            q = case.query
            # One extra, because the harness removes the current role afterwards.
            ranked = shown(method.recommend(q, m.k_max + 1), q.current_label, min_score, m.k_max)
            scores.append(score_query(ranked, case.truth, m.precision_k, m.recall_k))
        frames.append(per_query_rows(name, queries, scores, edges, train.candidate_labels))
    per_query = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    summary = summarize(per_query, edges, m) if not per_query.empty else pd.DataFrame()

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
        "label_strategy": cfg.labels.strategy,
        "thinning": (
            f"{cfg.thinning.mode}, levels {list(cfg.thinning.levels)}, "
            f"population {cfg.thinning.population}"
        ),
        "methods": list(cfg.baselines.methods),
        "n_queries": len(queries),
        "split": split_stats,
        "metrics": m.model_dump(mode="json"),
        "eval_config_digest": config_digest(cfg),
        "wayfinder_config_digest": config_digest(wf),
    }
    out_dir = Path(cfg.output_dir) / run_id
    return write_report(
        out_dir,
        per_query,
        summary,
        header,
        cfg.baselines.methods,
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
    print(report.read_text(encoding="utf-8"))
    print(f"\nreport written to {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
