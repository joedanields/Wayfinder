"""Coverage-precision curves as a standalone SVG (no plotting dependency).

One panel per thinness bucket (plus ``all``) and one line per method. The x-axis is
coverage of that bucket; the y-axis is precision@k among covered queries, from 0 to
its ceiling 1/k. Each point is one threshold on the method's own score scale.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from html import escape

import pandas as pd

# Okabe-Ito: distinguishable under the common forms of colour blindness.
PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000")
PANEL_W, PANEL_H = 230, 180
PAD_L, PAD_R, PAD_T, PAD_B = 44, 12, 26, 32
LEGEND_H, TITLE_H = 26, 26


def curves_svg(
    curves: pd.DataFrame,
    methods: Sequence[str],
    panels: Sequence[str],
    y_max: float,
    title: str,
    y_label: str,
) -> str:
    cols = max(1, min(4, len(panels)))
    rows = math.ceil(len(panels) / cols)
    width, height = cols * PANEL_W, TITLE_H + LEGEND_H + rows * PANEL_H
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="system-ui, sans-serif" font-size="11">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="8" y="17" font-size="13" font-weight="600" fill="#111">{escape(title)}</text>',
    ]
    for i, method in enumerate(methods):
        x = 8 + i * 150
        colour = PALETTE[i % len(PALETTE)]
        out.append(f'<rect x="{x}" y="{TITLE_H + 6}" width="14" height="3" fill="{colour}"/>')
        out.append(f'<text x="{x + 18}" y="{TITLE_H + 11}" fill="#333">{escape(method)}</text>')

    for p, bucket in enumerate(panels):
        ox = (p % cols) * PANEL_W
        oy = TITLE_H + LEGEND_H + (p // cols) * PANEL_H
        x0, x1 = ox + PAD_L, ox + PANEL_W - PAD_R
        y0, y1 = oy + PANEL_H - PAD_B, oy + PAD_T

        def sx(v: float, x0: float = x0, x1: float = x1) -> float:
            return x0 + (x1 - x0) * v

        def sy(v: float, y0: float = y0, y1: float = y1) -> float:
            return y0 - (y0 - y1) * min(max(v / y_max, 0.0), 1.0)

        sub = curves[curves["bucket"] == bucket]
        n = int(sub["n"].max()) if len(sub) else 0
        label = "all queries" if bucket == "all" else f"{bucket} skills"
        out.append(
            f'<text x="{x0}" y="{oy + 16}" font-weight="600" fill="#111">'
            f"{escape(label)} (n={n})</text>"
        )
        out.append(f'<path d="M{x0},{y1} L{x0},{y0} L{x1},{y0}" fill="none" stroke="#888"/>')
        for v in (0.0, 0.5, 1.0):
            out.append(
                f'<text x="{sx(v)}" y="{y0 + 13}" text-anchor="middle" fill="#555">{v:g}</text>'
            )
        for v in (0.0, y_max / 2, y_max):
            out.append(
                f'<text x="{x0 - 4}" y="{sy(v) + 4}" text-anchor="end" fill="#555">{v:.2f}</text>'
            )
        out.append(
            f'<text x="{(x0 + x1) / 2}" y="{y0 + 26}" text-anchor="middle" fill="#555">'
            "coverage</text>"
        )
        if p % cols == 0:
            out.append(
                f'<text x="{ox + 10}" y="{(y0 + y1) / 2}" fill="#555" text-anchor="middle" '
                f'transform="rotate(-90 {ox + 10} {(y0 + y1) / 2})">{escape(y_label)}</text>'
            )
        for i, method in enumerate(methods):
            pts = sub[(sub["method"] == method) & sub["precision_covered"].notna()]
            pts = pts.sort_values("coverage")
            if pts.empty:
                continue
            colour = PALETTE[i % len(PALETTE)]
            xy = [
                (sx(c), sy(v))
                for c, v in zip(pts["coverage"], pts["precision_covered"], strict=True)
            ]
            path = " ".join(f"{x:.1f},{y:.1f}" for x, y in xy)
            out.append(
                f'<polyline points="{path}" fill="none" stroke="{colour}" stroke-width="1.6"/>'
            )
            out.extend(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2" fill="{colour}"/>' for x, y in xy)
    out.append("</svg>")
    return "\n".join(out)
