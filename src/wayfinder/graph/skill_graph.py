"""Skill co-occurrence graph, built from the ontology's occupation profiles.

Nodes are the active vocabulary. An edge means "the same occupations use both of
these skills", weighted by how surprising that overlap is (D-018).

Co-occurrence is computed over the occupation profiles the priors build, so it
inherits their choices (D-007..D-009). A profile weight is in [0, 1] per
(occupation, skill), and the soft counts below reduce to ordinary counts when the
weights are 0/1.

- ``npmi`` (default): normalised pointwise mutual information over soft counts.
  p(i) = sum_o w(i,o) / N and p(i,j) = sum_o w(i,o) w(j,o) / N, then
  npmi = ln(p(i,j) / (p(i) p(j))) / -ln p(i,j), which lies in [-1, 1]. Only positive
  edges are kept: a negative npmi means the pair co-occurs *less* than chance.
- ``cosine``: cosine similarity of the two occupation-weight vectors, in [0, 1].

Sparsification, all D-018: an edge needs ``min_support`` occupations where both
skills appear, a weight above ``min_weight``, and a place in the ``top_k`` neighbours
of at least one of its two skills.

The hierarchy (example -> commodity) is deliberately not an edge kind here. The
granularity strategy already applies those links when it projects evidence, so an
edge for them would count the same relation twice.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from wayfinder.config import SkillGraphConfig
from wayfinder.frames import with_object_strings

NODE_COLUMNS = ["skill_id", "name", "kind", "domain", "granule"]
EDGE_COLUMNS = ["source", "target", "weight", "support"]
GRAPH_KIND = "skill_cooccurrence"


def occupation_matrix(profiles: pd.DataFrame, skills: list[str]) -> tuple[np.ndarray, list[str]]:
    """Dense occupations x skills weight matrix, clipped to [0, 1]. Pure."""
    occupations = sorted(set(profiles["onet_soc_code"]))
    row_of = {o: i for i, o in enumerate(occupations)}
    col_of = {s: i for i, s in enumerate(skills)}
    cols = profiles["skill_id"].map(col_of)
    keep = cols.notna()
    matrix = np.zeros((len(occupations), len(skills)), dtype=float)
    if keep.any():
        rows = profiles.loc[keep, "onet_soc_code"].map(row_of).to_numpy(dtype=int)
        matrix[rows, cols[keep].to_numpy(dtype=int)] = np.minimum(
            profiles.loc[keep, "tf"].to_numpy(dtype=float), 1.0
        )
    return matrix, occupations


def _pair_weights(
    weighting: str,
    co: np.ndarray,
    marginal_block: np.ndarray,
    marginal: np.ndarray,
    norms_block: np.ndarray,
    norms: np.ndarray,
    n_occupations: int,
) -> np.ndarray:
    if weighting == "cosine":
        denominator = np.outer(norms_block, norms)
        with np.errstate(divide="ignore", invalid="ignore"):
            weights = np.where(denominator > 0, co / denominator, 0.0)
        return np.where(np.isfinite(weights), weights, 0.0)
    if weighting != "npmi":
        raise ValueError(f"unknown skill graph weighting {weighting!r}")
    p_ij = co / n_occupations
    p_i = (marginal_block / n_occupations)[:, None]
    p_j = (marginal / n_occupations)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log(p_ij) - np.log(p_i) - np.log(p_j)
        weights = pmi / -np.log(p_ij)
    # p(i,j) == 1 means the pair is everywhere: perfectly associated, and -ln p = 0.
    weights = np.where(p_ij >= 1.0, 1.0, weights)
    return np.where(np.isfinite(weights), weights, 0.0)


def cooccurrence_edges(
    profiles: pd.DataFrame, skills: list[str], config: SkillGraphConfig
) -> pd.DataFrame:
    """Sparsified, de-duplicated undirected edges. Pure."""
    weight_matrix, occupations = occupation_matrix(profiles, skills)
    n_occupations = len(occupations)
    present = (weight_matrix > 0).astype(float)
    marginal = weight_matrix.sum(axis=0)
    norms = np.sqrt((weight_matrix**2).sum(axis=0))
    n_skills = len(skills)
    rows: list[tuple[str, str, float, int]] = []
    # Blocked, so the pair matrix stays a few million cells whatever the vocabulary size.
    block = max(1, 4_000_000 // max(n_skills, 1))
    for start in range(0, n_skills, block):
        stop = min(n_skills, start + block)
        co = weight_matrix[:, start:stop].T @ weight_matrix
        support = present[:, start:stop].T @ present
        weights = _pair_weights(
            config.weighting,
            co,
            marginal[start:stop],
            marginal,
            norms[start:stop],
            norms,
            n_occupations,
        )
        for local in range(stop - start):
            i = start + local
            w = weights[local]
            keep = (support[local] >= config.min_support) & (w > config.min_weight)
            keep[i] = False
            candidates = np.flatnonzero(keep)
            if candidates.size == 0:
                continue
            best = candidates[np.argsort(-w[candidates], kind="stable")][: config.top_k]
            rows.extend((skills[i], skills[j], float(w[j]), int(support[local, j])) for j in best)

    edges = pd.DataFrame(rows, columns=EDGE_COLUMNS)
    if edges.empty:
        return edges
    source = edges["source"].to_numpy(dtype=str)
    target = edges["target"].to_numpy(dtype=str)
    first = source <= target
    edges = edges.assign(
        source=np.where(first, source, target), target=np.where(first, target, source)
    )
    edges = edges.sort_values("weight", ascending=False).drop_duplicates(["source", "target"])
    return with_object_strings(edges.sort_values(["source", "target"]).reset_index(drop=True))


@dataclass
class SkillGraph:
    graph: nx.Graph
    meta: dict = field(default_factory=dict)

    @classmethod
    def build(
        cls,
        profiles: pd.DataFrame,
        vocabulary: pd.DataFrame,
        config: SkillGraphConfig,
        source: dict | None = None,
    ) -> SkillGraph:
        skills = list(vocabulary["skill_id"])
        edges = cooccurrence_edges(profiles, skills, config)
        graph = nx.Graph()
        for row in vocabulary[NODE_COLUMNS].itertuples(index=False):
            graph.add_node(row.skill_id, **{c: getattr(row, c) for c in NODE_COLUMNS[1:]})
        for edge in edges.itertuples(index=False):
            graph.add_edge(edge.source, edge.target, weight=edge.weight, support=edge.support)
        meta = {
            "kind": GRAPH_KIND,
            "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "config": config.model_dump(mode="json"),
            "n_nodes": graph.number_of_nodes(),
            "n_edges": graph.number_of_edges(),
            "n_occupations": int(profiles["onet_soc_code"].nunique()),
            "isolated_nodes": int(sum(1 for _, d in graph.degree() if d == 0)),
            "source": source or {},
        }
        return cls(graph, meta)

    def neighbours(self, skill_id: str, k: int | None = None) -> list[tuple[str, float]]:
        """Neighbours by descending weight, ties by skill id. Unknown skill -> []."""
        if skill_id not in self.graph:
            return []
        items = [(n, float(d["weight"])) for n, d in self.graph[skill_id].items()]
        items.sort(key=lambda pair: (-pair[1], pair[0]))
        return items[:k] if k is not None else items

    def to_frames(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        nodes = pd.DataFrame(
            [{"skill_id": n, **self.graph.nodes[n]} for n in self.graph.nodes],
            columns=NODE_COLUMNS,
        )
        edges = pd.DataFrame(
            [
                {"source": u, "target": v, "weight": d["weight"], "support": d["support"]}
                for u, v, d in self.graph.edges(data=True)
            ],
            columns=EDGE_COLUMNS,
        )
        return (
            with_object_strings(nodes.sort_values("skill_id").reset_index(drop=True)),
            with_object_strings(edges.sort_values(["source", "target"]).reset_index(drop=True)),
        )

    def save(self, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        nodes, edges = self.to_frames()
        nodes.to_parquet(out_dir / "nodes.parquet", index=False)
        edges.to_parquet(out_dir / "edges.parquet", index=False)
        (out_dir / "graph.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, in_dir: Path) -> SkillGraph:
        in_dir = Path(in_dir)
        meta = json.loads((in_dir / "graph.json").read_text(encoding="utf-8"))
        nodes = with_object_strings(pd.read_parquet(in_dir / "nodes.parquet"))
        edges = with_object_strings(pd.read_parquet(in_dir / "edges.parquet"))
        graph = nx.Graph()
        for row in nodes.itertuples(index=False):
            graph.add_node(row.skill_id, **{c: getattr(row, c) for c in NODE_COLUMNS[1:]})
        for edge in edges.itertuples(index=False):
            graph.add_edge(edge.source, edge.target, weight=edge.weight, support=edge.support)
        return cls(graph, meta)
