"""Career-history loader: positions and profile skills, validated to a fixed schema.

No dataset has been chosen yet (see data/README.md). This module fixes the schema any
chosen dataset must be mapped onto (with ``column_map``), so the evaluation harness
can be built and tested before the data arrives.

``positions``: person_id, title, start_date, end_date (nullable), department
(nullable), company (nullable).
``person_skills``: person_id, skill (a raw string, exactly as it appears on the
profile).

Profile skills carry no dates. They are a snapshot taken whenever the profile was
scraped, which is usually *after* any evaluation cutoff. That is a leak the harness
cannot remove; see DECISIONS.md D-017.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from wayfinder.frames import with_object_strings
from wayfinder.ingest.schema import Column, TableSpec, coerce

DATA_README = "data/README.md"

POSITIONS = TableSpec(
    "positions",
    ("positions",),
    columns=(
        Column("person_id", "person_id"),
        Column("title", "title"),
        Column("start_date", "start_date", kind="date"),
        Column("end_date", "end_date", kind="date", required=False, nullable=True),
        Column("department", "department", required=False, nullable=True),
        Column("company", "company", required=False, nullable=True),
    ),
)
PERSON_SKILLS = TableSpec(
    "person_skills",
    ("person_skills",),
    columns=(Column("person_id", "person_id"), Column("skill", "skill")),
)


@dataclass
class CareerData:
    positions: pd.DataFrame
    person_skills: pd.DataFrame
    warnings: list[str] = field(default_factory=list)


def _read_any(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"career data file not found: {path}. No career-transition dataset has been "
            f"chosen yet; see {DATA_README}. `make eval-smoke` runs the harness on "
            f"synthetic data instead."
        )
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
        return df.astype(object).where(df.notna(), None)
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def clean_positions(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Drop impossible and duplicate rows (with warnings) and sort. Pure."""
    warnings: list[str] = []
    backwards = df["end_date"].notna() & (df["end_date"] < df["start_date"])
    if backwards.any():
        warnings.append(f"positions: dropped {int(backwards.sum())} row(s) ending before start")
        df = df[~backwards]
    dup = df.duplicated(["person_id", "title", "start_date"])
    if dup.any():
        warnings.append(f"positions: dropped {int(dup.sum())} duplicate row(s)")
        df = df[~dup]
    df = df.sort_values(["person_id", "start_date", "end_date"], na_position="last")
    return with_object_strings(df.reset_index(drop=True)), warnings


def clean_skills(df: pd.DataFrame, people: set[str]) -> tuple[pd.DataFrame, list[str]]:
    """Trim, de-duplicate per person, and drop skills of people with no positions. Pure."""
    warnings: list[str] = []
    df = df.assign(skill=df["skill"].astype(str).str.strip())
    df = df[df["skill"] != ""]
    dup = df.duplicated(["person_id", "skill"])
    if dup.any():
        warnings.append(f"person_skills: dropped {int(dup.sum())} duplicate row(s)")
        df = df[~dup]
    orphan = ~df["person_id"].isin(people)
    if orphan.any():
        warnings.append(
            f"person_skills: dropped {int(orphan.sum())} row(s) for people with no positions"
        )
        df = df[~orphan]
    return with_object_strings(df.reset_index(drop=True)), warnings


def career_data_from_frames(positions: pd.DataFrame, person_skills: pd.DataFrame) -> CareerData:
    """Validate already-loaded frames (e.g. synthetic ones) exactly as files are validated."""
    pos = coerce(positions.astype(object).where(positions.notna(), None), POSITIONS, "positions")
    pos, w1 = clean_positions(pos)
    sk = coerce(person_skills.astype(object), PERSON_SKILLS, "person_skills")
    sk, w2 = clean_skills(sk, set(pos["person_id"]))
    return CareerData(pos, sk, w1 + w2)


def load_career_data(
    positions_path: Path, skills_path: Path, column_map: Mapping[str, str] | None = None
) -> CareerData:
    """Load and validate career histories. ``column_map`` renames source -> schema columns."""
    rename = dict(column_map or {})
    positions = _read_any(positions_path).rename(columns=rename)
    skills = _read_any(skills_path).rename(columns=rename)
    pos = coerce(positions, POSITIONS, str(positions_path))
    pos, w1 = clean_positions(pos)
    sk = coerce(skills, PERSON_SKILLS, str(skills_path))
    sk, w2 = clean_skills(sk, set(pos["person_id"]))
    return CareerData(pos, sk, w1 + w2)


def load_positions(path: Path, column_map: Mapping[str, str] | None = None) -> pd.DataFrame:
    """Positions only, validated and cleaned. For tools that need no profile skills."""
    frame = _read_any(Path(path)).rename(columns=dict(column_map or {}))
    positions, _ = clean_positions(coerce(frame, POSITIONS, str(path)))
    return positions
