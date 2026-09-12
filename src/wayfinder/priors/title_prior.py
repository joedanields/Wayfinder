"""Title prior: ``skill_distribution(title)`` returns a ranked skill distribution.

    P(skill | title) ∝ Σ_occ P(occ | title) · tf(skill, occ) · idf(skill)^[tfidf]

``P(occ | title)`` comes from the title resolver and ``tf`` from the occupation
profiles. The weighting (``priors.weighting``, D-010) chooses between:

- ``frequency``: rank by how strongly the matched occupations use a skill. Skills
  every occupation needs ("Reading Comprehension", "Microsoft Excel") rank high.
- ``tfidf``: multiply by a smoothed inverse document frequency over occupations, so
  skills that *distinguish* the occupation rank high.

Document frequency is *soft*: Σ_occ min(tf, 1). Rated elements are present in every
occupation with some weight, so hard presence counts would give every element idf 0.
With 0/1 weights the soft count equals the usual count.

    idf(s) = ln((1 + N) / (1 + df(s))) + 1

This is sklearn's smoothed form. The ``+ 1`` keeps ubiquitous skills in the
distribution at a lower weight instead of deleting them. N is the number of
occupations that have a profile.

Scores are normalised to shares of the whole distribution. The raw score is kept
alongside, because shares hide how much evidence there was. Evidence is empty when
the title does not resolve.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from wayfinder.config import PriorConfig, WayfinderConfig
from wayfinder.ingest.onet import OnetIR
from wayfinder.ontology.skills import SkillOntology
from wayfinder.ontology.titles import TitleResolution, TitleResolver
from wayfinder.priors.profiles import occupation_profiles


@dataclass(frozen=True)
class ScoredSkill:
    skill_id: str
    name: str
    share: float  # fraction of the whole distribution (all skills, not just the top k)
    score: float  # unnormalised: mixture tf, or tf-idf


@dataclass(frozen=True)
class SkillDistribution:
    title: str
    resolution: TitleResolution
    weighting: str
    skills: tuple[ScoredSkill, ...]


class TitlePrior:
    def __init__(
        self,
        profiles: pd.DataFrame,
        ontology: SkillOntology,
        resolver: TitleResolver,
        config: PriorConfig,
    ) -> None:
        self.profiles = profiles
        self.ontology = ontology
        self.resolver = resolver
        self.config = config
        self.full_config: WayfinderConfig | None = None
        self.source_manifest: dict = {}

        self.skill_ids: list[str] = sorted(profiles["skill_id"].unique())
        col = {s: i for i, s in enumerate(self.skill_ids)}
        self._rows: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for code, group in profiles.groupby("onet_soc_code"):
            idx = group["skill_id"].map(col).to_numpy(dtype=np.int64)
            self._rows[code] = (idx, group["tf"].to_numpy(dtype=float))

        df_soft = np.zeros(len(self.skill_ids))
        for idx, tf in self._rows.values():
            np.add.at(df_soft, idx, np.minimum(tf, 1.0))
        self.n_occupations = len(self._rows)
        self.df_soft = df_soft
        self.idf = np.log((1.0 + self.n_occupations) / (1.0 + df_soft)) + 1.0

    @classmethod
    def build(cls, ir: OnetIR, config: WayfinderConfig) -> TitlePrior:
        ontology = SkillOntology.build(ir, config.ontology)
        resolver = TitleResolver.from_ir(ir, config.titles)
        profiles = occupation_profiles(ir, ontology, config.priors)
        prior = cls(profiles, ontology, resolver, config.priors)
        prior.full_config = config
        prior.source_manifest = ir.manifest
        return prior

    def from_occupations(
        self,
        weights: Mapping[str, float],
        top_k: int | None = None,
        weighting: str | None = None,
    ) -> tuple[ScoredSkill, ...]:
        """Skill distribution for a known mixture of occupations.

        ``weighting`` overrides ``priors.weighting`` for this call, because the prior
        has two consumers that want opposite things: profile building wants frequency
        (what the person probably has) and matching wants tf-idf (what distinguishes
        the role). See D-010.
        """
        acc = np.zeros(len(self.skill_ids))
        for code, w in weights.items():
            if code in self._rows and w > 0:
                idx, tf = self._rows[code]
                acc[idx] += w * tf
        if (weighting or self.config.weighting) == "tfidf":
            acc = acc * self.idf
        total = acc.sum()
        if total <= 0:
            return ()
        nz = np.flatnonzero(acc > 0)
        ids = np.array(self.skill_ids, dtype=object)[nz]
        order = np.lexsort((ids, -acc[nz]))
        if top_k is not None:
            order = order[:top_k]
        return tuple(
            ScoredSkill(
                skill_id=str(ids[i]),
                name=self.ontology.name(str(ids[i])),
                share=float(acc[nz[i]] / total),
                score=float(acc[nz[i]]),
            )
            for i in order
        )

    def skill_distribution(
        self, title: str, top_k: int | None = None, weighting: str | None = None
    ) -> SkillDistribution:
        resolution = self.resolver.resolve(title)
        weights = {m.onet_soc_code: m.weight for m in resolution.matches}
        skills = self.from_occupations(weights, top_k, weighting)
        used = weighting or self.config.weighting
        return SkillDistribution(title, resolution, used, skills)

    def idf_table(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "skill_id": self.skill_ids,
                "name": [self.ontology.name(s) for s in self.skill_ids],
                "df_soft": self.df_soft,
                "idf": self.idf,
            }
        )

    def save(self, out_dir: Path) -> None:
        """Write the artefact with the config that produced it (CLAUDE.md convention)."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.profiles.to_parquet(out_dir / "profiles.parquet", index=False)
        self.idf_table().to_parquet(out_dir / "idf.parquet", index=False)
        self.ontology.save(out_dir / "ontology")
        config = self.full_config.model_dump(mode="json") if self.full_config else None
        (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        manifest = {
            "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "onet_release": self.source_manifest.get("onet_release"),
            "onet_source_files": self.source_manifest.get("source_files"),
            "n_occupations": self.n_occupations,
            "n_skills": len(self.skill_ids),
            "weighting": self.config.weighting,
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
