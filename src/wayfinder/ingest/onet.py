"""O*NET text-distribution loader and normalised intermediate representation (IR).

Pipeline: locate the release directory, read each tab-delimited file as strings,
validate and type it against a ``TableSpec``, assemble tidy IR tables, and cache them
to parquet with a manifest of source hashes. Text normalisation of titles and skill
names is deliberately *not* done here. The IR keeps O*NET's strings verbatim, and
``wayfinder.ontology`` owns normalisation. So "normalised" here means schema-normalised:
tidy, typed, snake_case.

IR tables (all pandas DataFrames):

- ``occupations``: onet_soc_code, title, description, soc_major_group, job_zone
- ``occupation_titles``: onet_soc_code, title, source (canonical|alternate|short|reported)
- ``elements``: element_id, name, description, parent_id, depth, domain
- ``element_ratings``: onet_soc_code, element_id, domain, importance, importance_n,
  importance_se, importance_suppressed, level, level_n, level_se, level_suppressed,
  level_not_relevant
- ``technology``: onet_soc_code, example, commodity_code, commodity_title, kind
  (technology|tool), hot_technology, in_demand
- ``commodities``: commodity_code, commodity_title, class_code, class_title,
  family_code, family_title, segment_code, segment_title
- ``related_occupations``: onet_soc_code, related_code, relatedness_tier, rank
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from wayfinder.ingest.schema import (
    DIGITS_PATTERN,
    ELEMENT_ID_PATTERN,
    SOC_CODE_PATTERN,
    Column,
    SchemaError,
    TableSpec,
    coerce,
    empty_frame,
)

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
ANCHOR_FILE = "Occupation Data.txt"
DATA_README = "data/README.md"

_CODE = Column("O*NET-SOC Code", "onet_soc_code", pattern=SOC_CODE_PATTERN)
_TITLE_OPT = Column("Title", "occupation_title", required=False, nullable=True)


def _ratings_spec(key: str, filename: str, required: bool) -> TableSpec:
    return TableSpec(
        key=key,
        filenames=(filename,),
        required=required,
        unique=("onet_soc_code", "element_id", "scale_id"),
        columns=(
            _CODE,
            Column("Element ID", "element_id", pattern=ELEMENT_ID_PATTERN),
            Column("Element Name", "element_name"),
            Column("Scale ID", "scale_id"),
            Column("Data Value", "value", kind="float"),
            Column("N", "n", kind="float", required=False, nullable=True),
            Column("Standard Error", "se", kind="float", required=False, nullable=True),
            Column("Recommend Suppress", "suppress", "flag", required=False, nullable=True),
            Column("Not Relevant", "not_relevant", "flag", required=False, nullable=True),
        ),
    )


SPECS: dict[str, TableSpec] = {
    s.key: s
    for s in (
        TableSpec(
            "occupation_data",
            (ANCHOR_FILE,),
            unique=("onet_soc_code",),
            columns=(
                _CODE,
                Column("Title", "title"),
                Column("Description", "description", nullable=True),
            ),
        ),
        TableSpec(
            "alternate_titles",
            ("Alternate Titles.txt",),
            columns=(
                _CODE,
                _TITLE_OPT,
                Column("Alternate Title", "alternate_title"),
                Column("Short Title", "short_title", required=False, nullable=True),
                Column("Source(s)", "sources", required=False, nullable=True),
            ),
        ),
        TableSpec(
            "reported_titles",
            ("Sample of Reported Titles.txt",),
            required=False,
            columns=(
                _CODE,
                _TITLE_OPT,
                Column("Reported Job Title", "reported_title"),
                Column(
                    "Shown in My Next Move", "shown_in_mnm", "flag", required=False, nullable=True
                ),
            ),
        ),
        TableSpec(
            "content_model",
            ("Content Model Reference.txt",),
            unique=("element_id",),
            columns=(
                Column("Element ID", "element_id", pattern=ELEMENT_ID_PATTERN),
                Column("Element Name", "name"),
                Column("Description", "description", nullable=True, required=False),
            ),
        ),
        _ratings_spec("skills", "Skills.txt", required=True),
        _ratings_spec("knowledge", "Knowledge.txt", required=True),
        _ratings_spec("abilities", "Abilities.txt", required=False),
        _ratings_spec("work_activities", "Work Activities.txt", required=False),
        TableSpec(
            "technology_skills",
            ("Technology Skills.txt",),
            columns=(
                _CODE,
                _TITLE_OPT,
                Column("Example", "example"),
                Column("Commodity Code", "commodity_code", pattern=DIGITS_PATTERN),
                Column("Commodity Title", "commodity_title"),
                Column("Hot Technology", "hot_technology", "flag", required=False, nullable=True),
                Column("In Demand", "in_demand", "flag", required=False, nullable=True),
            ),
        ),
        TableSpec(
            "tools_used",
            ("Tools Used.txt",),
            required=False,
            columns=(
                _CODE,
                _TITLE_OPT,
                Column("Example", "example"),
                Column("Commodity Code", "commodity_code", pattern=DIGITS_PATTERN),
                Column("Commodity Title", "commodity_title"),
            ),
        ),
        TableSpec(
            "job_zones",
            ("Job Zones.txt",),
            required=False,
            unique=("onet_soc_code",),
            columns=(_CODE, _TITLE_OPT, Column("Job Zone", "job_zone", kind="int")),
        ),
        TableSpec(
            "related_occupations",
            ("Related Occupations.txt",),
            required=False,
            columns=(
                _CODE,
                _TITLE_OPT,
                Column("Related O*NET-SOC Code", "related_code", pattern=SOC_CODE_PATTERN),
                Column("Relatedness Tier", "relatedness_tier", required=False, nullable=True),
                Column("Index", "rank", kind="int", required=False, nullable=True),
            ),
        ),
        TableSpec(
            "unspsc",
            ("UNSPSC Reference.txt",),
            required=False,
            unique=("commodity_code",),
            columns=(
                Column("Commodity Code", "commodity_code", pattern=DIGITS_PATTERN),
                Column("Commodity Title", "commodity_title"),
                Column("Class Code", "class_code", required=False, nullable=True),
                Column("Class Title", "class_title", required=False, nullable=True),
                Column("Family Code", "family_code", required=False, nullable=True),
                Column("Family Title", "family_title", required=False, nullable=True),
                Column("Segment Code", "segment_code", required=False, nullable=True),
                Column("Segment Title", "segment_title", required=False, nullable=True),
            ),
        ),
    )
}

RATING_DOMAINS = ("skills", "knowledge", "abilities", "work_activities")
SCALE_RANGES = {"IM": (1.0, 5.0), "LV": (0.0, 7.0)}
JOB_ZONE_RANGE = (1, 5)

IR_TABLES = (
    "occupations",
    "occupation_titles",
    "elements",
    "element_ratings",
    "technology",
    "commodities",
    "related_occupations",
)


@dataclass
class OnetIR:
    occupations: pd.DataFrame
    occupation_titles: pd.DataFrame
    elements: pd.DataFrame
    element_ratings: pd.DataFrame
    technology: pd.DataFrame
    commodities: pd.DataFrame
    related_occupations: pd.DataFrame
    manifest: dict = field(default_factory=dict)

    def tables(self) -> dict[str, pd.DataFrame]:
        return {name: getattr(self, name) for name in IR_TABLES}


# --------------------------------------------------------------------------- I/O edge


def locate_onet_dir(raw_dir: Path) -> Path:
    """Return the directory holding the O*NET text files.

    Accepts ``raw_dir`` itself or a single nesting level (the zip unpacks into
    ``db_XX_X_text/``). If several nested releases exist, the lexically last one wins,
    and the release chosen is logged.
    """
    raw_dir = Path(raw_dir)
    if (raw_dir / ANCHOR_FILE).is_file():
        return raw_dir
    if raw_dir.is_dir():
        nested = sorted(p.parent for p in raw_dir.glob(f"*/{ANCHOR_FILE}"))
        if nested:
            if len(nested) > 1:
                log.warning("several O*NET releases under %s; using %s", raw_dir, nested[-1])
            return nested[-1]
    raise FileNotFoundError(
        f"No O*NET text distribution found under {raw_dir} (looked for {ANCHOR_FILE!r} "
        f"there and one level down). See {DATA_README} for what to download."
    )


def detect_release(onet_dir: Path) -> str | None:
    match = re.search(r"db_(\d+)_(\d+)", onet_dir.name)
    return f"{match.group(1)}.{match.group(2)}" if match else None


def _find_file(onet_dir: Path, spec: TableSpec) -> Path | None:
    for name in spec.filenames:
        path = onet_dir / name
        if path.is_file():
            return path
    return None


def read_text_table(path: Path, warnings: list[str]) -> pd.DataFrame:
    """Read an O*NET tab-delimited file with every value as a string."""
    kwargs = dict(sep="\t", dtype=str, keep_default_na=False, quoting=3)  # 3 = QUOTE_NONE
    try:
        return pd.read_csv(path, encoding="utf-8-sig", **kwargs)
    except UnicodeDecodeError:
        warnings.append(f"{path.name}: not valid UTF-8; decoded as cp1252")
        return pd.read_csv(path, encoding="cp1252", **kwargs)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(onet_dir: Path) -> dict[str, str]:
    """sha256 of every spec'd file present, keyed by filename."""
    out = {}
    for spec in SPECS.values():
        path = _find_file(onet_dir, spec)
        if path is not None:
            out[path.name] = sha256_file(path)
    return out


def load_raw_tables(onet_dir: Path) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Read and validate every spec'd file. Missing optional files become empty frames.

    All schema problems across all files are gathered and raised together.
    """
    warnings: list[str] = []
    tables: dict[str, pd.DataFrame] = {}
    errors: list[str] = []
    for key, spec in SPECS.items():
        path = _find_file(onet_dir, spec)
        if path is None:
            if spec.required:
                errors.append(f"required file missing: {' or '.join(spec.filenames)}")
            tables[key] = empty_frame(spec)
            continue
        try:
            tables[key] = coerce(read_text_table(path, warnings), spec, path.name)
        except SchemaError as exc:
            errors.extend(f"{exc.source}: {p}" for p in exc.problems)
    if errors:
        raise SchemaError(str(onet_dir), errors)
    return tables, warnings


# ------------------------------------------------------------------------- pure core


def build_ir(raw: dict[str, pd.DataFrame], warnings: list[str] | None = None) -> OnetIR:
    """Assemble IR tables from validated raw tables. Pure: no file access.

    Soft problems (orphan codes, unknown scales) are dropped and recorded in
    ``warnings``. Hard problems (out-of-range ratings) raise ``SchemaError``.
    """
    warnings = [] if warnings is None else warnings
    occ_raw = raw["occupation_data"]
    known = set(occ_raw["onet_soc_code"])

    def drop_orphans(df: pd.DataFrame, name: str, col: str = "onet_soc_code") -> pd.DataFrame:
        mask = ~df[col].isin(known)
        if mask.any():
            warnings.append(
                f"{name}: dropped {int(mask.sum())} row(s) whose {col} is not in "
                f"Occupation Data, e.g. {df.loc[mask, col].iloc[0]!r}"
            )
        return df.loc[~mask].reset_index(drop=True)

    occupations = _build_occupations(occ_raw, drop_orphans(raw["job_zones"], "Job Zones"))
    titles = _build_titles(
        occ_raw,
        drop_orphans(raw["alternate_titles"], "Alternate Titles"),
        drop_orphans(raw["reported_titles"], "Sample of Reported Titles"),
    )
    ratings = _build_ratings({d: drop_orphans(raw[d], d) for d in RATING_DOMAINS}, warnings)
    elements = _build_elements(raw["content_model"], ratings, raw, warnings)
    technology = _build_technology(
        drop_orphans(raw["technology_skills"], "Technology Skills"),
        drop_orphans(raw["tools_used"], "Tools Used"),
    )
    commodities = _build_commodities(raw["unspsc"], technology, warnings)
    related = drop_orphans(raw["related_occupations"], "Related Occupations")
    related = drop_orphans(related, "Related Occupations", col="related_code")
    related = related[["onet_soc_code", "related_code", "relatedness_tier", "rank"]]

    ir = OnetIR(
        occupations=occupations,
        occupation_titles=titles,
        elements=elements,
        element_ratings=ratings,
        technology=technology,
        commodities=commodities,
        related_occupations=related.reset_index(drop=True),
    )
    for name, df in ir.tables().items():
        setattr(ir, name, _restore_object_strings(df))
    return ir


def _build_occupations(occ: pd.DataFrame, zones: pd.DataFrame) -> pd.DataFrame:
    lo, hi = JOB_ZONE_RANGE
    bad = zones["job_zone"].notna() & ~zones["job_zone"].between(lo, hi)
    if bad.any():
        raise SchemaError("Job Zones.txt", [f"{int(bad.sum())} job zone(s) outside [{lo}, {hi}]"])
    out = occ[["onet_soc_code", "title", "description"]].merge(
        zones[["onet_soc_code", "job_zone"]], on="onet_soc_code", how="left"
    )
    out["job_zone"] = out["job_zone"].astype("Int64")
    out.insert(3, "soc_major_group", out["onet_soc_code"].str[:2])
    return out.sort_values("onet_soc_code").reset_index(drop=True)


def _build_titles(occ: pd.DataFrame, alt: pd.DataFrame, reported: pd.DataFrame) -> pd.DataFrame:
    parts = [
        occ[["onet_soc_code", "title"]].assign(source="canonical"),
        alt[["onet_soc_code", "alternate_title"]]
        .rename(columns={"alternate_title": "title"})
        .assign(source="alternate"),
        alt.loc[alt["short_title"].notna(), ["onet_soc_code", "short_title"]]
        .rename(columns={"short_title": "title"})
        .assign(source="short"),
        reported[["onet_soc_code", "reported_title"]]
        .rename(columns={"reported_title": "title"})
        .assign(source="reported"),
    ]
    out = pd.concat(parts, ignore_index=True)
    out = out.drop_duplicates(subset=["onet_soc_code", "title", "source"])
    return out.sort_values(["onet_soc_code", "source", "title"]).reset_index(drop=True)


def _build_ratings(by_domain: dict[str, pd.DataFrame], warnings: list[str]) -> pd.DataFrame:
    frames = []
    for domain, df in by_domain.items():
        if df.empty:
            continue
        unknown = ~df["scale_id"].isin(SCALE_RANGES)
        if unknown.any():
            warnings.append(
                f"{domain}: dropped {int(unknown.sum())} row(s) with scale(s) "
                f"{sorted(df.loc[unknown, 'scale_id'].unique())}; only IM and LV are used"
            )
            df = df.loc[~unknown]
        problems = []
        for scale, (lo, hi) in SCALE_RANGES.items():
            sel = df["scale_id"] == scale
            bad = sel & ~df["value"].between(lo, hi)
            if bad.any():
                problems.append(
                    f"{int(bad.sum())} {scale} value(s) outside [{lo}, {hi}], "
                    f"e.g. {df.loc[bad, 'value'].iloc[0]}"
                )
        if problems:
            raise SchemaError(f"{domain} ratings", problems)

        key = ["onet_soc_code", "element_id"]
        im = df.loc[df["scale_id"] == "IM", [*key, "value", "n", "se", "suppress"]].rename(
            columns={
                "value": "importance",
                "n": "importance_n",
                "se": "importance_se",
                "suppress": "importance_suppressed",
            }
        )
        lv = df.loc[
            df["scale_id"] == "LV", [*key, "value", "n", "se", "suppress", "not_relevant"]
        ].rename(
            columns={
                "value": "level",
                "n": "level_n",
                "se": "level_se",
                "suppress": "level_suppressed",
                "not_relevant": "level_not_relevant",
            }
        )
        wide = im.merge(lv, on=key, how="outer")
        wide.insert(2, "domain", domain)
        frames.append(wide)

    columns = [
        "onet_soc_code", "element_id", "domain",
        "importance", "importance_n", "importance_se", "importance_suppressed",
        "level", "level_n", "level_se", "level_suppressed", "level_not_relevant",
    ]  # fmt: skip
    if not frames:
        return pd.DataFrame(columns=columns)
    out = pd.concat(frames, ignore_index=True)[columns]
    for col in ("importance_suppressed", "level_suppressed", "level_not_relevant"):
        # Absent flag means "not flagged": O*NET only marks the positive case.
        out[col] = out[col].astype("boolean").fillna(False)
    return out.sort_values(["domain", "onet_soc_code", "element_id"]).reset_index(drop=True)


def _parent_id(element_id: str) -> str | None:
    return element_id.rsplit(".", 1)[0] if "." in element_id else None


def _build_elements(
    content_model: pd.DataFrame,
    ratings: pd.DataFrame,
    raw: dict[str, pd.DataFrame],
    warnings: list[str],
) -> pd.DataFrame:
    elements = content_model[["element_id", "name", "description"]].copy()
    rated = ratings[["element_id", "domain"]].drop_duplicates()
    multi = rated["element_id"].duplicated(keep=False)
    if multi.any():
        warnings.append(
            f"{int(multi.sum())} element(s) rated in more than one domain; first domain kept"
        )
        rated = rated.drop_duplicates("element_id")
    unknown = sorted(set(rated["element_id"]) - set(elements["element_id"]))
    if unknown:
        warnings.append(
            f"{len(unknown)} rated element(s) missing from Content Model Reference, e.g. "
            f"{unknown[0]!r}; names taken from the ratings files"
        )
        names = pd.concat([raw[d][["element_id", "element_name"]] for d in RATING_DOMAINS])
        names = names.drop_duplicates("element_id").set_index("element_id")["element_name"]
        extra = pd.DataFrame(
            {"element_id": unknown, "name": [names[e] for e in unknown], "description": None}
        )
        elements = pd.concat([elements, extra], ignore_index=True)
    elements["parent_id"] = elements["element_id"].map(_parent_id)
    elements["depth"] = elements["element_id"].str.count(r"\.") + 1
    elements = elements.merge(rated, on="element_id", how="left")
    elements["domain"] = elements["domain"].astype(object).where(elements["domain"].notna(), None)
    return elements.sort_values("element_id").reset_index(drop=True)


def _build_technology(tech: pd.DataFrame, tools: pd.DataFrame) -> pd.DataFrame:
    cols = ["onet_soc_code", "example", "commodity_code", "commodity_title"]
    parts = [
        tech[[*cols, "hot_technology", "in_demand"]].assign(kind="technology"),
        tools[cols].assign(
            kind="tool",
            hot_technology=pd.array([pd.NA] * len(tools), dtype="boolean"),
            in_demand=pd.array([pd.NA] * len(tools), dtype="boolean"),
        ),
    ]
    out = pd.concat(parts, ignore_index=True)
    out = out[[*cols, "kind", "hot_technology", "in_demand"]]
    out = out.drop_duplicates(subset=["onet_soc_code", "example", "commodity_code", "kind"])
    for col in ("hot_technology", "in_demand"):
        out[col] = out[col].astype("boolean")
    return out.sort_values(["onet_soc_code", "kind", "example"]).reset_index(drop=True)


_COMMODITY_COLUMNS = [
    "commodity_code", "commodity_title", "class_code", "class_title",
    "family_code", "family_title", "segment_code", "segment_title",
]  # fmt: skip


def _build_commodities(
    unspsc: pd.DataFrame, technology: pd.DataFrame, warnings: list[str]
) -> pd.DataFrame:
    used = technology[["commodity_code", "commodity_title"]].drop_duplicates("commodity_code")
    ref = unspsc[_COMMODITY_COLUMNS]
    if not unspsc.empty:
        missing = used.loc[~used["commodity_code"].isin(ref["commodity_code"])]
        if not missing.empty:
            warnings.append(
                f"{len(missing)} commodity code(s) used in technology/tools are absent from "
                f"UNSPSC Reference; kept without class/family"
            )
        extra = missing
    else:
        extra = used
    extra = extra.reindex(columns=_COMMODITY_COLUMNS).astype(object)
    frames = [f for f in (ref.astype(object), extra) if not f.empty]
    out = pd.concat(frames, ignore_index=True) if frames else ref.astype(object)
    out = out.where(out.notna(), None)
    return out.sort_values("commodity_code").reset_index(drop=True)


# ----------------------------------------------------------------- cache (I/O edge)


def write_ir(ir: OnetIR, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in ir.tables().items():
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
    (out_dir / "manifest.json").write_text(json.dumps(ir.manifest, indent=2), encoding="utf-8")


def _restore_object_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Parquet readers may return pandas' StringDtype; the IR uses object + None."""
    for col in df.columns:
        if isinstance(df[col].dtype, pd.StringDtype):
            values = df[col].astype(object)
            df[col] = values.where(values.notna(), None)
    return df


def read_ir(cache_dir: Path) -> OnetIR:
    cache_dir = Path(cache_dir)
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    tables = {
        name: _restore_object_strings(pd.read_parquet(cache_dir / f"{name}.parquet"))
        for name in IR_TABLES
    }
    return OnetIR(**tables, manifest=manifest)


def ingest(raw_dir: Path, out_dir: Path | None = None) -> OnetIR:
    """Read, validate and assemble the IR. Writes the parquet cache if ``out_dir`` is set."""
    onet_dir = locate_onet_dir(raw_dir)
    raw, warnings = load_raw_tables(onet_dir)
    ir = build_ir(raw, warnings)
    ir.manifest = {
        "schema_version": SCHEMA_VERSION,
        "source_dir": str(onet_dir),
        "onet_release": detect_release(onet_dir),
        "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "source_files": fingerprint(onet_dir),
        "row_counts": {name: len(df) for name, df in ir.tables().items()},
        "warnings": warnings,
    }
    for w in warnings:
        log.warning(w)
    if out_dir is not None:
        write_ir(ir, out_dir)
    return ir


def load_ir(raw_dir: Path, cache_dir: Path, force: bool = False) -> OnetIR:
    """Load the IR from cache, rebuilding if the raw files changed or ``force`` is set.

    If the raw directory is gone but a cache exists, the cache is used as is.
    """
    cache_dir = Path(cache_dir)
    manifest_path = cache_dir / "manifest.json"
    try:
        onet_dir = locate_onet_dir(raw_dir)
    except FileNotFoundError:
        if manifest_path.is_file() and not force:
            log.info("raw O*NET not found; using cached IR at %s", cache_dir)
            return read_ir(cache_dir)
        raise
    if manifest_path.is_file() and not force:
        cached = json.loads(manifest_path.read_text(encoding="utf-8"))
        if cached.get("schema_version") == SCHEMA_VERSION and cached.get(
            "source_files"
        ) == fingerprint(onet_dir):
            return read_ir(cache_dir)
        log.info("O*NET cache at %s is stale; rebuilding", cache_dir)
    return ingest(onet_dir, cache_dir)
