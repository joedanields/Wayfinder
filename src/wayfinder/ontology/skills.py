"""Skill ontology: catalogue + granularity strategy + alias resolution.

``SkillOntology.resolve("Excel")`` returns weighted vocabulary skill ids. Resolution is
exact on normalised strings, with no fuzzy skill matching. A wrong skill match is
silent wrongness inside the evidence vector, whereas an unresolved string is visible
and countable.

Aliases come in three tiers. When a string hits several tiers, the highest-priority
tier wins:

1. ``curated``: a hand-maintained CSV (``ontology.alias_file``).
2. ``canonical``: normalised O*NET names, including every raw spelling of an example.
3. ``derived``: generated variants: the acronym form ("SQL" for "Structured query
   language SQL"), the long form without the acronym, and the name without a vendor
   prefix ("Excel" for "Microsoft Excel").

So a derived alias can never hijack a string that is some other node's actual name.
Within the winning tier, a string that names several nodes (e.g. "Mathematics", a
skill element and a knowledge element) splits its weight evenly across them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from wayfinder.config import OntologyConfig
from wayfinder.ingest.onet import OnetIR
from wayfinder.ontology.catalogue import Catalogue, build_catalogue, example_key
from wayfinder.ontology.granularity import GranularityStrategy, Projection, make_strategy
from wayfinder.text.normalize import acronym_aliases, normalize_text, vendor_alias

ALIAS_TIERS = ("curated", "canonical", "derived")


def build_alias_table(
    catalogue: Catalogue, technology: pd.DataFrame, curated: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Rows of (alias, key, tier). Pure."""
    rows: list[tuple[str, str, str]] = []
    for key, name in zip(catalogue.nodes["key"], catalogue.nodes["name"], strict=True):
        rows.append((normalize_text(name), key, "canonical"))
        rows.extend((a, key, "derived") for a in acronym_aliases(name))
        v = vendor_alias(normalize_text(name))
        if v:
            rows.append((v, key, "derived"))
    known = set(catalogue.nodes["key"])
    for raw in technology["example"].drop_duplicates():
        key = example_key(raw)
        if key in known:
            rows.append((normalize_text(raw), key, "canonical"))
            rows.extend((a, key, "derived") for a in acronym_aliases(raw))
    if curated is not None:
        rows.extend((normalize_text(a), k, "curated") for a, k in curated.itertuples(index=False))

    table = pd.DataFrame(rows, columns=["alias", "key", "tier"])
    table = table[table["alias"] != ""]
    table["rank"] = table["tier"].map(ALIAS_TIERS.index)
    table = table.sort_values(["alias", "key", "rank"]).drop_duplicates(["alias", "key"])
    return table.drop(columns="rank").reset_index(drop=True).astype(object)


def load_curated_aliases(path: Path | None, catalogue: Catalogue) -> pd.DataFrame | None:
    if path is None:
        return None
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(df.columns) != ["alias", "target"]:
        raise ValueError(f"{path}: expected columns ['alias', 'target'], got {list(df.columns)}")
    unknown = sorted(set(df["target"]) - set(catalogue.nodes["key"]))
    if unknown:
        raise ValueError(f"{path}: {len(unknown)} target(s) not in catalogue, e.g. {unknown[:3]}")
    return df


@dataclass
class SkillOntology:
    catalogue: Catalogue
    strategy: GranularityStrategy
    vocabulary: pd.DataFrame
    aliases: pd.DataFrame
    config: OntologyConfig

    def __post_init__(self) -> None:
        ranked = self.aliases.assign(rank=self.aliases["tier"].map(ALIAS_TIERS.index))
        best = ranked.groupby("alias")["rank"].transform("min")
        winners = ranked[ranked["rank"] == best]
        self._index: dict[str, tuple[str, ...]] = {
            alias: tuple(sorted(group["key"])) for alias, group in winners.groupby("alias")
        }
        self._names: dict[str, str] = dict(
            zip(self.vocabulary["skill_id"], self.vocabulary["name"], strict=True)
        )

    @classmethod
    def build(cls, ir: OnetIR, config: OntologyConfig) -> SkillOntology:
        catalogue = build_catalogue(ir, config.domains, config.commodity_conflict)
        strategy = make_strategy(config.granularity, catalogue, config.parent_propagation)
        curated = load_curated_aliases(config.alias_file, catalogue)
        return cls(
            catalogue=catalogue,
            strategy=strategy,
            vocabulary=strategy.vocabulary(),
            aliases=build_alias_table(catalogue, ir.technology, curated),
            config=config,
        )

    def lookup(self, text: str) -> tuple[str, ...]:
        """Catalogue keys a raw string names (empty if unknown)."""
        return self._index.get(normalize_text(text), ())

    def project(self, key: str) -> Projection:
        return self.strategy.project(key)

    def resolve(self, text: str) -> Projection:
        """Weighted vocabulary skills for a raw skill string, best first."""
        keys = self.lookup(text)
        if not keys:
            return []
        acc: dict[str, float] = {}
        for key in keys:
            for skill_id, w in self.project(key):
                acc[skill_id] = acc.get(skill_id, 0.0) + w / len(keys)
        return sorted(acc.items(), key=lambda kv: (-kv[1], kv[0]))

    def name(self, skill_id: str) -> str:
        return self._names[skill_id]

    def save(self, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.vocabulary.to_parquet(out_dir / "vocabulary.parquet", index=False)
        self.catalogue.nodes.to_parquet(out_dir / "catalogue_nodes.parquet", index=False)
        self.catalogue.links.to_parquet(out_dir / "catalogue_links.parquet", index=False)
        self.aliases.to_parquet(out_dir / "aliases.parquet", index=False)
        meta = {"config": self.config.model_dump(mode="json"), "stats": self.catalogue.stats}
        (out_dir / "ontology.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
