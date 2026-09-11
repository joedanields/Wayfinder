"""Declarative column specs and validation shared by the ingest loaders.

Raw files are read with every value as a string, then ``coerce`` renames columns to
snake_case, converts types and collects every problem it finds before raising. The
point of collecting is that a bad download should produce one error listing all its
problems, not a fix-rerun-fix loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

Kind = Literal["str", "float", "int", "flag", "date"]

SOC_CODE_PATTERN = r"\d{2}-\d{4}\.\d{2}"
ELEMENT_ID_PATTERN = r"[0-9A-Za-z]+(\.[0-9A-Za-z]+)*"
DIGITS_PATTERN = r"\d+"

# O*NET writes "n/a" for missing values. Deliberately narrow: "NA" or "None" could be a
# real title or skill string.
NA_TOKENS: frozenset[str] = frozenset({"", "n/a", "N/A"})
FLAG_VALUES: dict[str, bool] = {"Y": True, "N": False}
MAX_EXAMPLES = 5


@dataclass(frozen=True)
class Column:
    source: str
    name: str
    kind: Kind = "str"
    required: bool = True
    nullable: bool = False
    pattern: str | None = None


@dataclass(frozen=True)
class TableSpec:
    key: str
    filenames: tuple[str, ...]
    columns: tuple[Column, ...]
    required: bool = True
    unique: tuple[str, ...] = ()

    @property
    def target_columns(self) -> list[str]:
        return [c.name for c in self.columns]


class SchemaError(ValueError):
    """Raised when a source file does not match its spec. Lists every problem found."""

    def __init__(self, source: str, problems: list[str]) -> None:
        self.source = source
        self.problems = problems
        body = "\n".join(f"  - {p}" for p in problems)
        super().__init__(f"{source}: {len(problems)} schema problem(s)\n{body}")


def _line_numbers(mask: pd.Series) -> str:
    # +2: one for the header row, one for 1-based line numbering.
    rows = (mask[mask].index[:MAX_EXAMPLES] + 2).tolist()
    return ", ".join(str(r) for r in rows)


def empty_frame(spec: TableSpec) -> pd.DataFrame:
    """A zero-row frame with the spec's target columns and dtypes."""
    return pd.DataFrame({c.name: pd.Series(dtype=_dtype(c.kind)) for c in spec.columns})


def _dtype(kind: Kind) -> str:
    return {
        "str": "object",
        "float": "float64",
        "int": "Int64",
        "flag": "boolean",
        "date": "datetime64[ns]",
    }[kind]


def coerce(raw: pd.DataFrame, spec: TableSpec, source: str) -> pd.DataFrame:
    """Validate and type-convert an all-string frame against ``spec``.

    Returns a frame with exactly ``spec.target_columns`` in order. Optional columns
    missing from the file are filled with nulls. Raises ``SchemaError`` listing every
    problem found.
    """
    problems: list[str] = []
    present = set(raw.columns)
    missing = [c.source for c in spec.columns if c.required and c.source not in present]
    if missing:
        problems.append(f"missing required column(s) {missing}; found {sorted(present)}")
        raise SchemaError(source, problems)

    out: dict[str, pd.Series] = {}
    for col in spec.columns:
        if col.source not in present:
            out[col.name] = pd.Series([pd.NA] * len(raw), dtype=_dtype(col.kind))
            continue
        values = raw[col.source].astype("string").str.strip()
        is_na = values.isna() | values.isin(NA_TOKENS)
        if not col.nullable and is_na.any():
            problems.append(
                f"column {col.source!r}: {int(is_na.sum())} missing value(s) "
                f"(lines {_line_numbers(is_na)})"
            )
        present_vals = values.where(~is_na)
        if col.pattern is not None:
            bad = ~is_na & ~present_vals.fillna("").str.fullmatch(col.pattern)
            if bad.any():
                example = present_vals[bad].iloc[0]
                problems.append(
                    f"column {col.source!r}: {int(bad.sum())} value(s) do not match "
                    f"/{col.pattern}/, e.g. {example!r} (lines {_line_numbers(bad)})"
                )
        out[col.name] = _convert(present_vals, is_na, col, problems)

    frame = pd.DataFrame(out)
    if spec.unique:
        dup = frame.duplicated(subset=list(spec.unique), keep=False)
        if dup.any():
            problems.append(
                f"{int(dup.sum())} row(s) duplicate the key {list(spec.unique)} "
                f"(lines {_line_numbers(dup)})"
            )
    if problems:
        raise SchemaError(source, problems)
    return frame


def _convert(values: pd.Series, is_na: pd.Series, col: Column, problems: list[str]) -> pd.Series:
    if col.kind == "str":
        return values.astype(object).where(~is_na, None)
    if col.kind in ("float", "int"):
        num = pd.to_numeric(values, errors="coerce")
        bad = ~is_na & num.isna()
        if col.kind == "int":
            bad |= ~is_na & num.notna() & (num % 1 != 0)
        if bad.any():
            problems.append(
                f"column {col.source!r}: {int(bad.sum())} non-numeric value(s), "
                f"e.g. {values[bad].iloc[0]!r} (lines {_line_numbers(bad)})"
            )
            num = num.where(~bad)
        return num.astype("float64") if col.kind == "float" else num.round().astype("Int64")
    if col.kind == "flag":
        mapped = values.map(FLAG_VALUES, na_action="ignore")
        bad = ~is_na & mapped.isna()
        if bad.any():
            problems.append(
                f"column {col.source!r}: {int(bad.sum())} value(s) not in {sorted(FLAG_VALUES)}, "
                f"e.g. {values[bad].iloc[0]!r} (lines {_line_numbers(bad)})"
            )
        return mapped.astype("boolean")
    if col.kind == "date":
        parsed = pd.to_datetime(values, errors="coerce")
        bad = ~is_na & parsed.isna()
        if bad.any():
            problems.append(
                f"column {col.source!r}: {int(bad.sum())} unparseable date(s), "
                f"e.g. {values[bad].iloc[0]!r} (lines {_line_numbers(bad)})"
            )
        return parsed.astype("datetime64[ns]")
    raise ValueError(f"unknown column kind {col.kind!r}")  # pragma: no cover
