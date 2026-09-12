"""The evaluation report: both correctness definitions, coverage as a curve.

For each correctness definition (D-013) it gives:

1. **Coverage-precision curves.** One panel per thinness bucket, one line per method,
   one point per threshold on the method's own score scale (``curves_<def>.svg``,
   ``curves.csv``).
2. **Operating points at matched overall coverage.** For each target coverage, each
   method's threshold is chosen on *all* queries: the strictest threshold that still
   covers at least that fraction. That one threshold is then applied to every bucket.
   This is how a product would run, with one threshold for everyone. It shows directly
   whether a method spends its coverage on rich profiles (``operating_points.csv``).
3. **Ranking quality at the loosest threshold**: MRR, recall@k and recall@k_max (the
   retrieval ceiling), with bootstrap CIs (``ranking.csv``).
4. **Retrieval provenance**: for methods that report which strategy surfaced each
   recommendation, the share of hits each strategy produced (``provenance.csv``).

Per-query outcomes, both configs and the split statistics are written alongside, so
nothing in a report is detached from what produced it.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from eval.config import MetricsConfig
from eval.metrics import bootstrap_ci, curve_thresholds, loosest, masks, point_at
from eval.plot import curves_svg

ALL = "all"
MAX_TARGET = "max"
SYNTHETIC_BANNER = (
    "> **SYNTHETIC DATA: NOT A RESULT.** These numbers come from `eval/synthetic.py`, a "
    "rule-generated career world used only to check that the harness runs end to end. "
    "They say nothing about any method and must never be quoted."
)


CAVEATS = """## Caveats to read with these numbers

- **Ground truth is independent of the resolver under test, but not of its data**
  (D-013). The frozen resolver and Wayfinder read the same O*NET alias table, so an
  error in that table is shared by both and can still count as a hit.
- **Coverage is a curve, not a number** (D-015). Any single operating-point row quoted
  on its own re-creates the problem that curve exists to remove.
- **Profile skills are an undated snapshot** (D-017), usually scraped after the cutoff,
  so every skill-based method is optimistic by an unknown amount, most of all in the
  rich-profile buckets.
- **The evidence-tier weights are untuned placeholders** (D-020), as are the priors'
  domain balance (D-008) and the fusion constant (D-026), which is doing the ranking
  until a reranker exists.
- **Thinning is simulated by removing skills at random** (D-014), which assumes they go
  missing at random. Real sparse profiles are not like that.
- **The eval measures where movers go, not who moves** (D-012). People who never move,
  or move after the horizon, are not in it.
- **No baseline or model here is tuned** (D-016). A gap that comes from tuning effort
  is not a gap in method.
"""


def _groups(g: pd.DataFrame, order: Sequence[str]) -> Iterator[tuple[str, pd.DataFrame]]:
    yield ALL, g
    for bucket in order:
        gb = g[g["bucket"] == bucket]
        if len(gb):
            yield bucket, gb


def _arrays(g: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        g["top_score"].to_numpy(dtype=float),
        g["hit_rank"].to_numpy(dtype=int),
        g["hit_score"].to_numpy(dtype=float),
    )


def curve_frame(per_query: pd.DataFrame, cfg: MetricsConfig, order: Sequence[str]) -> pd.DataFrame:
    rows = []
    for (definition, method), g in per_query.groupby(["definition", "method"], sort=False):
        taus = curve_thresholds(g["top_score"].to_numpy(dtype=float), cfg.curve_points)
        for bucket, gb in _groups(g, order):
            top, hr, hs = _arrays(gb)
            for i, tau in enumerate(taus):
                point = point_at(top, hr, hs, float(tau), cfg.precision_k, cfg.recall_k)
                rows.append(
                    {"definition": definition, "method": method, "bucket": bucket, "point": i,
                     "threshold": float(tau), **asdict(point)}
                )  # fmt: skip
    return pd.DataFrame(rows)


def _targets(cfg: MetricsConfig) -> list[tuple[str, float | None]]:
    return [(MAX_TARGET, None), *((f"{c:g}", c) for c in cfg.coverage_targets)]


def operating_frame(
    per_query: pd.DataFrame, curves: pd.DataFrame, cfg: MetricsConfig, order: Sequence[str]
) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed)
    k = cfg.precision_k
    rows = []
    for (definition, method), g in per_query.groupby(["definition", "method"], sort=False):
        overall = curves[
            (curves["definition"] == definition)
            & (curves["method"] == method)
            & (curves["bucket"] == ALL)
        ]
        for target, c in _targets(cfg):
            if c is None:
                tau, reachable = 0.0, True
            else:
                ok = overall[overall["coverage"] >= c]
                reachable = not ok.empty
                tau = float(ok["threshold"].max()) if reachable else float("nan")
            for bucket, gb in _groups(g, order):
                row = {
                    "definition": definition,
                    "method": method,
                    "target": target,
                    "reachable": reachable,
                    "threshold": tau,
                    "bucket": bucket,
                    "n": len(gb),
                }
                if reachable:
                    top, hr, hs = _arrays(gb)
                    covered, hit = masks(top, hr, hs, tau, k)
                    values = hit[covered] / k
                    lo, hi = bootstrap_ci(values, cfg.n_bootstrap, cfg.ci_level, rng)
                    row |= {
                        "n_covered": int(covered.sum()),
                        "coverage": float(covered.mean()),
                        "precision_covered": float(values.mean()) if len(values) else np.nan,
                        "precision_lo": lo,
                        "precision_hi": hi,
                    }
                else:
                    row |= dict.fromkeys(
                        ["n_covered", "coverage", "precision_covered", "precision_lo",
                         "precision_hi"], np.nan
                    )  # fmt: skip
                rows.append(row)
    return pd.DataFrame(rows)


def ranking_frame(
    per_query: pd.DataFrame, cfg: MetricsConfig, order: Sequence[str]
) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed + 1)
    rows = []
    for (definition, method), g in per_query.groupby(["definition", "method"], sort=False):
        for bucket, gb in _groups(g, order):
            metrics = loosest(gb["hit_rank"].to_numpy(dtype=int), cfg.recall_k)
            row = {"definition": definition, "method": method, "bucket": bucket, "n": len(gb)}
            for name, values in metrics.items():
                lo, hi = bootstrap_ci(values, cfg.n_bootstrap, cfg.ci_level, rng)
                row |= {name: float(values.mean()), f"{name}_lo": lo, f"{name}_hi": hi}
            rows.append(row)
    return pd.DataFrame(rows)


def provenance_frame(per_query: pd.DataFrame) -> pd.DataFrame:
    hits = per_query[(per_query["hit_rank"] >= 0) & (per_query["hit_sources"] != "")]
    rows = []
    for (definition, method), g in hits.groupby(["definition", "method"], sort=False):
        sets = [set(s.split("+")) for s in g["hit_sources"]]
        for strategy in sorted(set().union(*sets)):
            only = sum(1 for s in sets if s == {strategy})
            rows.append(
                {"definition": definition, "method": method, "strategy": strategy,
                 "hits": len(sets), "share_of_hits": sum(strategy in s for s in sets) / len(sets),
                 "share_only_this": only / len(sets)}
            )  # fmt: skip
    return pd.DataFrame(
        rows,
        columns=["definition", "method", "strategy", "hits", "share_of_hits", "share_only_this"],
    )


# ------------------------------------------------------------------ markdown


def _num(v: float, digits: int = 3) -> str:
    return "—" if v is None or pd.isna(v) else f"{v:.{digits}f}"


def _ci(lo: float, hi: float) -> str:
    return "" if pd.isna(lo) else f" [{lo:.3f}, {hi:.3f}]"


def _bucket_rows(frame: pd.DataFrame, order: Sequence[str]) -> list[str]:
    present = set(frame["bucket"])
    return [b for b in [ALL, *order] if b in present]


def _op_table(ops: pd.DataFrame, methods: Sequence[str], order: Sequence[str], k: int) -> str:
    lines = ["| bucket (skills) | n | " + " | ".join(methods) + " |",
             "|---|---|" + "---|" * len(methods)]  # fmt: skip
    for bucket in _bucket_rows(ops, order):
        g = ops[ops["bucket"] == bucket].set_index("method")
        cells = []
        for m in methods:
            if m not in g.index:
                cells.append("—")
                continue
            r = g.loc[m]
            if not r["reachable"]:
                cells.append("unreachable")
            else:
                p = _num(r["precision_covered"]) + _ci(r["precision_lo"], r["precision_hi"])
                cells.append(f"cov {_num(r['coverage'], 2)} · P@{k} {p}")
        lines.append(f"| {bucket} | {int(g['n'].iloc[0])} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _rank_table(
    rank: pd.DataFrame, metric: str, methods: Sequence[str], order: Sequence[str]
) -> str:
    lines = ["| bucket (skills) | n | " + " | ".join(methods) + " |",
             "|---|---|" + "---|" * len(methods)]  # fmt: skip
    for bucket in _bucket_rows(rank, order):
        g = rank[rank["bucket"] == bucket].set_index("method")
        cells = [
            _num(g.loc[m, metric]) + _ci(g.loc[m, f"{metric}_lo"], g.loc[m, f"{metric}_hi"])
            if m in g.index else "—"
            for m in methods
        ]  # fmt: skip
        lines.append(f"| {bucket} | {int(g['n'].iloc[0])} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _prov_table(prov: pd.DataFrame) -> str:
    if prov.empty:
        return "No method in this run reports retrieval sources."
    lines = ["| method | strategy | hits | share of hits | share surfaced only by it |",
             "|---|---|---|---|---|"]  # fmt: skip
    for r in prov.itertuples(index=False):
        lines.append(
            f"| {r.method} | {r.strategy} | {r.hits} | {r.share_of_hits:.3f} | "
            f"{r.share_only_this:.3f} |"
        )
    return "\n".join(lines)


def render_markdown(
    header: dict,
    ops: pd.DataFrame,
    ranking: pd.DataFrame,
    provenance: pd.DataFrame,
    methods: Sequence[str],
    order: Sequence[str],
    svg_names: dict[str, str],
) -> str:
    cfg = header["metrics"]
    k, rk, kmax = cfg["precision_k"], cfg["recall_k"], cfg["k_max"]
    parts = ["# Evaluation report", ""]
    if header.get("synthetic"):
        parts += [SYNTHETIC_BANNER, ""]
    defs = ", ".join(f"`{d['name']}` ({d['version']})" for d in header["definitions"])
    parts += [
        f"- run: `{header['run_id']}`",
        f"- data: {header['data_source']}",
        f"- temporal cutoff: {header['split']['cutoff']}",
        f"- correctness definitions, both always reported: {defs} (D-013)",
        f"- frozen resolver alias data: `{header['onet_alias_digest']}`",
        f"- thinning: {header['thinning']} (D-014)",
        f"- methods: {', '.join(methods)}",
        f"- test cases before labelling: {header['split']['test_cases']} people, "
        f"{header['n_queries']} queries after thinning",
        f"- invalid recommendations dropped: {header['invalid_recommendations']}",
        f"- CIs: {int(cfg['ci_level'] * 100)}% percentile bootstrap over queries, "
        f"{cfg['n_bootstrap']} resamples",
        "",
        "## How to read this report",
        "",
        "Every result appears twice, once per correctness definition. The two are "
        "independent of the resolver under test (D-013). Coverage is a curve, not a "
        "number: each method is swept over thresholds on its own score scale, and "
        "methods are compared at matched coverage (D-015). "
        f"precision@{k} is computed among covered queries; its ceiling is {1 / k:.3f} "
        "because there is one true next role per person. Operating points choose one "
        "threshold per method on *all* queries and apply it to every bucket. "
        "The full curves are in `curves.csv`.",
        "",
    ]
    for d in header["definitions"]:
        name = d["name"]
        dropped = ", ".join(f"{r}: {n}" for r, n in d["dropped_people"].items())
        parts += [
            f"## Correctness: {d['title']} ({d['version']})",
            "",
            f"- people: {d['people']}, queries: {d['queries']}",
            f"- people dropped under this definition: {dropped}",
            f"- truth reachable from training roles: {_num(d['truth_in_candidate_pool'])}",
            "",
            "### Coverage-precision curves",
            "",
            f"![coverage-precision curves, {name}]({svg_names[name]})",
            "",
            "### Operating points at matched overall coverage",
            "",
        ]
        dops = ops[ops["definition"] == name]
        for target in dops["target"].drop_duplicates():
            heading = (
                "#### Loosest threshold (maximum coverage)"
                if target == MAX_TARGET
                else f"#### Overall coverage ≥ {target}"
            )
            parts += [heading, "", _op_table(dops[dops["target"] == target], methods, order, k), ""]
        drank = ranking[ranking["definition"] == name]
        parts += [
            "### Ranking quality at the loosest threshold",
            "",
            "#### MRR",
            "",
            _rank_table(drank, "rr", methods, order),
            "",
            f"#### Recall@{rk}",
            "",
            _rank_table(drank, "recall", methods, order),
            "",
            f"#### Recall@{kmax} (retrieval ceiling)",
            "",
            _rank_table(drank, "recall_kmax", methods, order),
            "",
            "### Retrieval provenance",
            "",
            _prov_table(provenance[provenance["definition"] == name]),
            "",
        ]
    parts += [CAVEATS, ""]
    return "\n".join(parts)


def write_report(
    out_dir: Path,
    per_query: pd.DataFrame,
    header: dict,
    cfg: MetricsConfig,
    methods: Sequence[str],
    order: Sequence[str],
    eval_config: dict,
    wayfinder_config: dict,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    curves = curve_frame(per_query, cfg, order)
    ops = operating_frame(per_query, curves, cfg, order)
    ranking = ranking_frame(per_query, cfg, order)
    provenance = provenance_frame(per_query)

    per_query.to_parquet(out_dir / "per_query.parquet", index=False)
    curves.to_csv(out_dir / "curves.csv", index=False)
    ops.to_csv(out_dir / "operating_points.csv", index=False)
    ranking.to_csv(out_dir / "ranking.csv", index=False)
    provenance.to_csv(out_dir / "provenance.csv", index=False)
    (out_dir / "header.json").write_text(json.dumps(header, indent=2, default=str), "utf-8")
    (out_dir / "eval_config.json").write_text(json.dumps(eval_config, indent=2), "utf-8")
    (out_dir / "wayfinder_config.json").write_text(json.dumps(wayfinder_config, indent=2), "utf-8")

    svg_names = {}
    for d in header["definitions"]:
        name = d["name"]
        svg_names[name] = f"curves_{name}.svg"
        panels = [b for b in [ALL, *order] if b in set(curves["bucket"])]
        svg = curves_svg(
            curves[curves["definition"] == name],
            methods,
            panels,
            y_max=1.0 / cfg.precision_k,
            title=f"Coverage-precision, {d['title']} ({d['version']})",
            y_label=f"precision@{cfg.precision_k} | covered",
        )
        (out_dir / svg_names[name]).write_text(svg, encoding="utf-8")

    report = out_dir / "report.md"
    report.write_text(
        render_markdown(header, ops, ranking, provenance, methods, order, svg_names),
        encoding="utf-8",
    )
    return report
