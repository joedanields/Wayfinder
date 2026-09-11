"""Occupation skill profiles: the documents the title prior is estimated from.

Each O*NET occupation becomes one document. Its term frequencies are skill weights in
the active vocabulary:

1. **Catalogue-level evidence.** A rated element contributes a weight derived from its
   ratings (``priors.rating_weight``, D-007). A listed technology or tool contributes
   presence 1.0. Each is multiplied by its domain weight and optionally rebalanced so
   every domain carries equal mass (``priors.domain_weights`` /
   ``priors.domain_balance``, D-008).
2. **Projection.** Each catalogue node is projected through the granularity strategy
   into vocabulary skills (D-001, D-003).
3. **Aggregation.** When several nodes land on one skill (four OO languages all
   crediting the same commodity), they are combined with ``max`` or ``sum``
   (``priors.aggregation``, D-009).

Everything here is pure: IR, ontology and config in, a frame out.
"""

from __future__ import annotations

import pandas as pd

from wayfinder.config import PriorConfig
from wayfinder.frames import with_object_strings
from wayfinder.ingest.onet import OnetIR
from wayfinder.ontology.catalogue import TECH_KIND_TO_DOMAIN, element_key, example_key
from wayfinder.ontology.skills import SkillOntology

IM_RANGE = (1.0, 5.0)
LV_MAX = 7.0


def element_weights(ratings: pd.DataFrame, config: PriorConfig) -> pd.Series:
    """One weight in [0, 1] per rating row; NaN where the rating should not be used.

    - ``importance``: (IM - 1) / 4, which maps O*NET's 1-5 importance onto [0, 1].
    - ``importance_x_level``: the above times LV / 7.
    - ``binary``: 1 if IM >= ``binary_threshold`` else 0.

    Ratings O*NET flags "Recommend Suppress" are dropped when ``drop_suppressed`` is
    on, but only if the flagged scale is one the weight actually uses. A level flagged
    "Not Relevant" forces the weight to 0 whatever the importance: O*NET is saying the
    occupation does not use the element.
    """
    lo, hi = IM_RANGE
    importance = ratings["importance"].astype(float)
    im = (importance - lo) / (hi - lo)
    if config.rating_weight == "importance":
        weight = im
    elif config.rating_weight == "importance_x_level":
        weight = im * (ratings["level"].astype(float) / LV_MAX)
    else:  # binary
        weight = (importance >= config.binary_threshold).astype(float).where(importance.notna())

    def flag(col: str) -> pd.Series:
        return ratings[col].astype("boolean").fillna(False).astype(bool)

    if config.drop_suppressed:
        bad = flag("importance_suppressed")
        if config.rating_weight == "importance_x_level":
            bad |= flag("level_suppressed")
        weight = weight.where(~bad)
    weight = weight.mask(flag("level_not_relevant") & weight.notna(), 0.0)
    return weight.clip(0.0, 1.0)


def catalogue_evidence(ir: OnetIR, ontology: SkillOntology, config: PriorConfig) -> pd.DataFrame:
    """Rows of (onet_soc_code, key, domain, tf) at catalogue level, before projection."""
    known = set(ontology.catalogue.nodes["key"])
    r = ir.element_ratings
    rated = pd.DataFrame(
        {
            "onet_soc_code": r["onet_soc_code"],
            "key": r["element_id"].map(element_key),
            "domain": r["domain"],
            "tf": element_weights(r, config),
        }
    )
    t = ir.technology
    tech = pd.DataFrame(
        {
            "onet_soc_code": t["onet_soc_code"],
            "key": t["example"].map(example_key),
            "domain": t["kind"].map(TECH_KIND_TO_DOMAIN),
            "tf": 1.0,
        }
    )
    ev = pd.concat([rated, tech], ignore_index=True)
    ev = ev[ev["key"].isin(known) & ev["tf"].notna()]
    # An example can be listed twice for one occupation (under two commodities).
    ev = ev.groupby(["onet_soc_code", "key", "domain"], as_index=False)["tf"].max()

    ev["tf"] = ev["tf"] * ev["domain"].map(lambda d: config.domain_weights.get(d, 1.0))
    if config.domain_balance == "equal_mass":
        mass = ev.groupby(["onet_soc_code", "domain"])["tf"].transform("sum")
        ev["tf"] = ev["tf"] / mass.where(mass > 0)
    return ev[ev["tf"] > 0].reset_index(drop=True)


def projection_table(ontology: SkillOntology) -> pd.DataFrame:
    """Rows of (key, skill_id, weight): every catalogue node's projection."""
    rows = [
        (key, skill_id, weight)
        for key in ontology.catalogue.nodes["key"]
        for skill_id, weight in ontology.project(key)
    ]
    return pd.DataFrame(rows, columns=["key", "skill_id", "weight"])


def occupation_profiles(ir: OnetIR, ontology: SkillOntology, config: PriorConfig) -> pd.DataFrame:
    """Rows of (onet_soc_code, skill_id, tf) in the ontology's vocabulary.

    Occupations with no usable evidence (O*NET lists some occupations with no ratings
    and no technology) do not appear.
    """
    ev = catalogue_evidence(ir, ontology, config)
    merged = ev.merge(projection_table(ontology), on="key", how="inner")
    merged["tf"] = merged["tf"] * merged["weight"]
    out = merged.groupby(["onet_soc_code", "skill_id"], as_index=False)["tf"].agg(
        config.aggregation
    )
    out = out[out["tf"] > 0].sort_values(["onet_soc_code", "skill_id"])
    return with_object_strings(out.reset_index(drop=True))
