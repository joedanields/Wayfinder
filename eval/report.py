"""Thinness-bucketed report: the headline table of the project.

For each method and each thinness bucket, plus an ``all`` row, it reports n, coverage,
precision@k (over all queries, and over covered queries only), recall@k and MRR, each
with a percentile-bootstrap CI. Everything needed to redraw the table or the chart
(per-query rows, summary, both configs, split statistics) is written next to the
markdown, so no number in a report is ever detached from what produced it.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from eval.config import MetricsConfig
from eval.metrics import bootstrap_ci
from eval.protocol import EvalCase
from eval.thinning import bucket_label, bucket_order

# (summary column, per-query column, covered-only?)
METRICS: tuple[tuple[str, str, bool], ...] = (
    ("coverage", "covered", False),
    ("precision", "precision", False),
    ("precision_covered", "precision", True),
    ("recall", "recall", False),
    ("mrr", "rr", False),
)
SYNTHETIC_BANNER = (
    "> **SYNTHETIC DATA: NOT A RESULT.** These numbers come from `eval/synthetic.py`, a "
    "rule-generated career world used only to check that the harness runs end to end. "
    "They say nothing about any method and must never be quoted."
)


def per_query_rows(
    method: str, cases: Sequence[EvalCase], scores: Sequence, edges: Sequence[int],
    candidate_labels: frozenset[str],
) -> pd.DataFrame:  # fmt: skip
    return pd.DataFrame(
        {
            "method": method,
            "query_id": [c.query.query_id for c in cases],
            "person_id": [c.query.person_id for c in cases],
            "n_skills": [c.query.n_skills for c in cases],
            "full_n_skills": [c.query.full_n_skills for c in cases],
            "bucket": [bucket_label(c.query.n_skills, edges) for c in cases],
            "precision": [s.precision for s in scores],
            "recall": [s.recall for s in scores],
            "rr": [s.rr for s in scores],
            "covered": [float(s.covered) for s in scores],
            "truth_in_pool": [c.truth <= candidate_labels for c in cases],
        }
    )


def summarize(per_query: pd.DataFrame, edges: Sequence[int], cfg: MetricsConfig) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed)
    order = [*bucket_order(edges), "all"]
    rows = []
    groups = [(m, b, g) for (m, b), g in per_query.groupby(["method", "bucket"])]
    groups += [(m, "all", g) for m, g in per_query.groupby("method")]
    for method, bucket, g in groups:
        row: dict = {"method": method, "bucket": bucket, "n": len(g)}
        covered = g["covered"] > 0
        row["n_covered"] = int(covered.sum())
        for name, col, covered_only in METRICS:
            values = g.loc[covered, col] if covered_only else g[col]
            values = values.to_numpy(dtype=float)
            row[name] = float(values.mean()) if len(values) else float("nan")
            lo, hi = bootstrap_ci(values, cfg.n_bootstrap, cfg.ci_level, rng)
            row[f"{name}_lo"], row[f"{name}_hi"] = lo, hi
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["bucket"] = pd.Categorical(out["bucket"], categories=order, ordered=True)
    return out.sort_values(["bucket", "method"]).reset_index(drop=True)


def _cell(row: pd.Series, name: str) -> str:
    v, lo, hi = row[name], row[f"{name}_lo"], row[f"{name}_hi"]
    if pd.isna(v):
        return "n/a"
    ci = "" if pd.isna(lo) else f" [{lo:.3f}, {hi:.3f}]"
    return f"{v:.3f}{ci}"


def _table(summary: pd.DataFrame, name: str, methods: Sequence[str]) -> str:
    lines = ["| bucket (skills) | n | " + " | ".join(methods) + " |"]
    lines.append("|---|---|" + "---|" * len(methods))
    for bucket, g in summary.groupby("bucket", observed=True, sort=True):
        by_method = g.set_index("method")
        n = int(g["n"].iloc[0])
        cells = [_cell(by_method.loc[m], name) if m in by_method.index else "n/a" for m in methods]
        lines.append(f"| {bucket} | {n} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_markdown(summary: pd.DataFrame, header: dict, methods: Sequence[str]) -> str:
    cfg = header["metrics"]
    parts = ["# Evaluation report", ""]
    if header.get("synthetic"):
        parts += [SYNTHETIC_BANNER, ""]
    parts += [
        f"- run: `{header['run_id']}`",
        f"- data: {header['data_source']}",
        f"- temporal cutoff: {header['split']['cutoff']}",
        f"- correct prediction means: same `{header['label_strategy']}` label (D-013)",
        f"- thinning: {header['thinning']} (D-014)",
        f"- shown threshold: score > {cfg['min_score']} (D-015)",
        f"- test cases: {header['split']['test_cases']} people, {header['n_queries']} queries "
        f"after thinning",
        f"- truth reachable from training labels: {header['split']['truth_in_candidate_pool']}",
        f"- CIs: {int(cfg['ci_level'] * 100)}% percentile bootstrap over queries, "
        f"{cfg['n_bootstrap']} resamples",
        "",
        f"precision@{cfg['precision_k']} has a ceiling of {1 / cfg['precision_k']:.3f} with one "
        "true next role per person. Uncovered queries score 0 on every ranking metric "
        "except `precision_covered`.",
        "",
    ]
    if summary.empty:
        return "\n".join([*parts, "**No test cases.** Nothing to report; see split stats.", ""])
    sections = [
        ("Coverage", "coverage"),
        (f"Precision@{cfg['precision_k']}", "precision"),
        (f"Recall@{cfg['recall_k']}", "recall"),
        ("MRR", "mrr"),
        (f"Precision@{cfg['precision_k']}, covered queries only", "precision_covered"),
    ]
    for title, name in sections:
        parts += [f"## {title}", "", _table(summary, name, methods), ""]
    return "\n".join(parts)


def write_report(
    out_dir: Path,
    per_query: pd.DataFrame,
    summary: pd.DataFrame,
    header: dict,
    methods: Sequence[str],
    eval_config: dict,
    wayfinder_config: dict,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    per_query.to_parquet(out_dir / "per_query.parquet", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "header.json").write_text(json.dumps(header, indent=2, default=str), "utf-8")
    (out_dir / "eval_config.json").write_text(json.dumps(eval_config, indent=2), "utf-8")
    (out_dir / "wayfinder_config.json").write_text(json.dumps(wayfinder_config, indent=2), "utf-8")
    report = out_dir / "report.md"
    report.write_text(render_markdown(summary, header, methods), encoding="utf-8")
    return report
