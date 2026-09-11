"""The full skill catalogue: every candidate skill node, before a granularity is chosen.

Node kinds and canonical keys:

- ``element``: an O*NET rated element (skill, knowledge, ...). Key ``el:<element id>``,
  e.g. ``el:2.B.3.e``.
- ``commodity``: a UNSPSC commodity that groups technology/tool examples. Key
  ``cm:<code>``, e.g. ``cm:43232405`` ("Object or component oriented development
  software").
- ``example``: a specific technology or tool as O*NET lists it, which is the level at
  which job postings name things. Key ``tx:<normalised name, spaces as hyphens>``, e.g.
  ``tx:c++``, ``tx:microsoft-excel``.

Keys are derived from O*NET identifiers or normalised names, so they are stable across
rebuilds and readable in logs. Links connect each example to its commodity. A
granularity strategy (``granularity.py``) then decides which nodes become skills.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import pandas as pd

from wayfinder.ingest.onet import OnetIR
from wayfinder.text.normalize import normalize_text

TECH_KIND_TO_DOMAIN = {"technology": "technology", "tool": "tools"}


def element_key(element_id: str) -> str:
    return f"el:{element_id}"


def commodity_key(code: str) -> str:
    return f"cm:{code}"


def example_key(example: str) -> str:
    return "tx:" + normalize_text(example).replace(" ", "-")


@dataclass(frozen=True)
class Catalogue:
    nodes: pd.DataFrame  # key, name, kind, domain, source_id
    links: pd.DataFrame  # child_key, parent_key, weight
    stats: dict = field(default_factory=dict)

    def keys_of_kind(self, *kinds: str) -> list[str]:
        return self.nodes.loc[self.nodes["kind"].isin(kinds), "key"].tolist()


def _first_by_count(df: pd.DataFrame, group: str, value: str, count: str) -> pd.DataFrame:
    """Per ``group``, the ``value`` with the highest ``count``; ties go to the smallest value."""
    ordered = df.sort_values([group, count, value], ascending=[True, False, True])
    return ordered.drop_duplicates(group)


def _domain_rollup(df: pd.DataFrame, key: str) -> pd.Series:
    """'technology' if any row is technology, else 'tools'."""
    return df.groupby(key)["domain"].agg(
        lambda s: "technology" if (s == "technology").any() else "tools"
    )


def build_catalogue(
    ir: OnetIR, domains: Iterable[str], commodity_conflict: str = "mode"
) -> Catalogue:
    """Pure: IR plus config in, catalogue out."""
    domains = set(domains)
    if commodity_conflict not in ("mode", "split"):
        raise ValueError(f"unknown commodity_conflict {commodity_conflict!r}")

    el = ir.elements.loc[ir.elements["domain"].isin(domains)]
    el_nodes = pd.DataFrame(
        {
            "key": el["element_id"].map(element_key),
            "name": el["name"],
            "kind": "element",
            "domain": el["domain"],
            "source_id": el["element_id"],
        }
    )

    kinds = [k for k, d in TECH_KIND_TO_DOMAIN.items() if d in domains]
    tech = ir.technology.loc[ir.technology["kind"].isin(kinds)].copy()
    tech["key"] = tech["example"].map(example_key)
    tech["domain"] = tech["kind"].map(TECH_KIND_TO_DOMAIN)

    # One node per normalised example. Its display name is the most frequent raw
    # spelling across occupations.
    spellings = tech.groupby(["key", "example"]).size().reset_index(name="n")
    names = _first_by_count(spellings, "key", "example", "n").set_index("key")["example"]
    ex_domain = _domain_rollup(tech, "key")
    ex_nodes = pd.DataFrame(
        {
            "key": names.index,
            "name": names.to_numpy(),
            "kind": "example",
            "domain": ex_domain.reindex(names.index).to_numpy(),
            "source_id": names.to_numpy(),
        }
    )

    # Example -> commodity links, weighted by how many occupations list that pairing.
    pairs = (
        tech.groupby(["key", "commodity_code"])["onet_soc_code"]
        .nunique()
        .reset_index(name="n_occupations")
    )
    n_parents = pairs.groupby("key")["commodity_code"].transform("size")
    if commodity_conflict == "mode":
        chosen = _first_by_count(pairs, "key", "commodity_code", "n_occupations").assign(weight=1.0)
    else:
        chosen = pairs.assign(weight=1.0 / n_parents)
    links = pd.DataFrame(
        {
            "child_key": chosen["key"].to_numpy(),
            "parent_key": chosen["commodity_code"].map(commodity_key).to_numpy(),
            "weight": chosen["weight"].to_numpy(dtype=float),
        }
    )

    used_codes = sorted(chosen["commodity_code"].unique())
    ref_titles = ir.commodities.set_index("commodity_code")["commodity_title"]
    tech_titles = tech.drop_duplicates("commodity_code").set_index("commodity_code")[
        "commodity_title"
    ]
    cm_domain = _domain_rollup(tech, "commodity_code")
    cm_nodes = pd.DataFrame(
        {
            "key": [commodity_key(c) for c in used_codes],
            "name": [ref_titles.get(c) or tech_titles[c] for c in used_codes],
            "kind": "commodity",
            "domain": [cm_domain[c] for c in used_codes],
            "source_id": used_codes,
        }
    )

    nodes = pd.concat([el_nodes, cm_nodes, ex_nodes], ignore_index=True)
    nodes = nodes.astype(object).sort_values("key").reset_index(drop=True)
    stats = {
        "elements": len(el_nodes),
        "commodities": len(cm_nodes),
        "examples": len(ex_nodes),
        "examples_with_several_commodities": int((pairs.groupby("key").size() > 1).sum()),
        "example_spellings_merged": int(len(spellings) - len(ex_nodes)),
    }
    return Catalogue(
        nodes=nodes,
        links=links.sort_values(["child_key", "parent_key"]).reset_index(drop=True),
        stats=stats,
    )
