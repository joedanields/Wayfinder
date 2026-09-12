"""Role transition graph from career histories.

A directed graph whose nodes are roles and whose edges are observed moves, weighted
by count and by P(next | current) over the moves kept.

Two things are deliberate:

- **The cutoff is enforced here, not by the caller.** ``build`` raises if handed a
  move that starts at or after the cutoff. This graph feeds a recommender, so a leak
  here is a leak into every metric.
- **Self-moves are counted but are not edges.** A move that stays in the same node (a
  promotion inside one occupation) is recorded on the node as ``self_moves``.
  P(next | current) is normalised over moves that actually change role, because that
  is what retrieval is asked for (D-019).

Node granularity is ``graph.transition.node`` (D-019): the O*NET occupation via the
live resolver (default), or the normalised title. This is Wayfinder's own model, so
the live resolver belongs here; it is ground truth that must stay independent (D-013).
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx
import pandas as pd

from wayfinder.config import TransitionGraphConfig
from wayfinder.frames import with_object_strings
from wayfinder.text.normalize import normalize_title

NodeFn = Callable[[str], str | None]

NODE_COLUMNS = ["node", "out_moves", "in_moves", "self_moves", "n_titles"]
EDGE_COLUMNS = ["source", "target", "count", "people", "probability"]
MOVE_COLUMNS = ["person_id", "from_title", "to_title", "move_date"]
GRAPH_KIND = "role_transition"


def moves_from_positions(positions: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Consecutive positions per person whose *destination* started before the cutoff."""
    pos = positions.sort_values(["person_id", "start_date"], kind="stable")
    nxt = pos.groupby("person_id").shift(-1)
    moves = pd.DataFrame(
        {
            "person_id": pos["person_id"],
            "from_title": pos["title"],
            "to_title": nxt["title"],
            "move_date": nxt["start_date"],
        }
    )
    moves = moves[moves["move_date"].notna() & (moves["move_date"] < pd.Timestamp(cutoff))]
    return moves[MOVE_COLUMNS].reset_index(drop=True)


def title_node(title: str) -> str | None:
    return normalize_title(title) or None


def occupation_node(resolver) -> NodeFn:
    cache: dict[str, str | None] = {}

    def node_of(title: str) -> str | None:
        if title not in cache:
            top = resolver.resolve(title).top
            cache[title] = top.onet_soc_code if top else None
        return cache[title]

    return node_of


def make_node_fn(config: TransitionGraphConfig, resolver=None) -> NodeFn:
    if config.node == "title":
        return title_node
    if resolver is None:
        raise ValueError("transition graph node 'occupation' needs a title resolver")
    return occupation_node(resolver)


@dataclass
class TransitionGraph:
    graph: nx.DiGraph
    meta: dict = field(default_factory=dict)

    @classmethod
    def build(
        cls,
        moves: pd.DataFrame,
        node_of: NodeFn,
        cutoff: pd.Timestamp,
        config: TransitionGraphConfig,
        source: dict | None = None,
    ) -> TransitionGraph:
        cutoff = pd.Timestamp(cutoff)
        late = moves["move_date"].notna() & (moves["move_date"] >= cutoff)
        if late.any():
            raise ValueError(
                f"{int(late.sum())} move(s) start at or after the cutoff "
                f"{cutoff.date().isoformat()}; a transition graph must never see them"
            )
        src = moves["from_title"].map(node_of)
        dst = moves["to_title"].map(node_of)
        resolved = src.notna() & dst.notna()
        frame = pd.DataFrame(
            {
                "source": src[resolved],
                "target": dst[resolved],
                "person_id": moves.loc[resolved, "person_id"],
            }
        )
        titles = pd.DataFrame(
            {
                "node": pd.concat([src[resolved], dst[resolved]], ignore_index=True),
                "title": pd.concat(
                    [moves.loc[resolved, "from_title"], moves.loc[resolved, "to_title"]],
                    ignore_index=True,
                ),
            }
        )
        n_titles = titles.groupby("node")["title"].nunique()

        is_self = frame["source"] == frame["target"]
        self_moves = frame[is_self].groupby("source").size()
        pairs = (
            frame[~is_self]
            .groupby(["source", "target"])
            .agg(count=("person_id", "size"), people=("person_id", "nunique"))
            .reset_index()
        )
        below_min = int((pairs["count"] < config.min_count).sum()) if not pairs.empty else 0
        pairs = pairs[pairs["count"] >= config.min_count].copy() if not pairs.empty else pairs
        if not pairs.empty:
            totals = pairs.groupby("source")["count"].transform("sum")
            pairs["probability"] = pairs["count"] / totals
            out_moves = pairs.groupby("source")["count"].sum()
            in_moves = pairs.groupby("target")["count"].sum()
        else:
            out_moves = in_moves = pd.Series(dtype=int)

        graph = nx.DiGraph()
        for node in sorted(set(n_titles.index)):
            graph.add_node(
                node,
                out_moves=int(out_moves.get(node, 0)),
                in_moves=int(in_moves.get(node, 0)),
                self_moves=int(self_moves.get(node, 0)),
                n_titles=int(n_titles.get(node, 0)),
            )
        for row in pairs.itertuples(index=False):
            graph.add_edge(
                row.source,
                row.target,
                count=int(row.count),
                people=int(row.people),
                probability=float(row.probability),
            )
        meta = {
            "kind": GRAPH_KIND,
            "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "cutoff": cutoff.date().isoformat(),
            "config": config.model_dump(mode="json"),
            "n_nodes": graph.number_of_nodes(),
            "n_edges": graph.number_of_edges(),
            "moves": len(moves),
            "moves_unresolved": int((~resolved).sum()),
            "moves_within_one_node": int(is_self.sum()),
            "edges_below_min_count": below_min,
            "source": source or {},
        }
        return cls(graph, meta)

    def successors(self, node: str, k: int | None = None) -> list[tuple[str, float]]:
        """Next roles by descending P(next | current), ties by node. Unknown node -> []."""
        if node not in self.graph:
            return []
        items = [(t, float(d["probability"])) for t, d in self.graph.succ[node].items()]
        items.sort(key=lambda pair: (-pair[1], pair[0]))
        return items[:k] if k is not None else items

    def probability(self, source: str, target: str) -> float:
        edge = self.graph.get_edge_data(source, target)
        return float(edge["probability"]) if edge else 0.0

    def to_frames(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        nodes = pd.DataFrame(
            [{"node": n, **self.graph.nodes[n]} for n in self.graph.nodes], columns=NODE_COLUMNS
        )
        edges = pd.DataFrame(
            [
                {"source": u, "target": v, **{c: d[c] for c in EDGE_COLUMNS[2:]}}
                for u, v, d in self.graph.edges(data=True)
            ],
            columns=EDGE_COLUMNS,
        )
        return (
            with_object_strings(nodes.sort_values("node").reset_index(drop=True)),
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
    def load(cls, in_dir: Path) -> TransitionGraph:
        in_dir = Path(in_dir)
        meta = json.loads((in_dir / "graph.json").read_text(encoding="utf-8"))
        nodes = with_object_strings(pd.read_parquet(in_dir / "nodes.parquet"))
        edges = with_object_strings(pd.read_parquet(in_dir / "edges.parquet"))
        graph = nx.DiGraph()
        for row in nodes.itertuples(index=False):
            graph.add_node(row.node, **{c: getattr(row, c) for c in NODE_COLUMNS[1:]})
        for edge in edges.itertuples(index=False):
            graph.add_edge(
                edge.source,
                edge.target,
                count=edge.count,
                people=edge.people,
                probability=edge.probability,
            )
        return cls(graph, meta)
