from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from wayfinder.ingest.schema import SchemaError
from wayfinder.ingest.transitions import load_career_data


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, Path]:
    positions = _write(
        tmp_path / "positions.csv",
        "pid,job_title,start,end,dept\n"
        "a,Software Engineer,2015-01-01,2017-12-31,Eng\n"
        "a,Data Scientist,2018-01-01,,Data\n"
        "b,Accountant,2016-05-01,2015-01-01,Fin\n"  # ends before it starts
        "c,Nurse,2014-01-01,,\n"
        "c,Nurse,2014-01-01,,\n",  # duplicate
    )
    skills = _write(
        tmp_path / "skills.csv",
        "pid,skill\na,Python\na,Python\na, SQL \nc,Triage\nz,Orphan\n",
    )
    return positions, skills


COLUMN_MAP = {"pid": "person_id", "job_title": "title", "start": "start_date", "end": "end_date",
              "dept": "department"}  # fmt: skip


def test_load_with_column_map_and_cleaning(files: tuple[Path, Path]) -> None:
    data = load_career_data(*files, column_map=COLUMN_MAP)
    pos = data.positions
    assert list(pos.columns) == [
        "person_id", "title", "start_date", "end_date", "department", "company",
    ]  # fmt: skip
    assert pos["start_date"].dtype == "datetime64[ns]"
    assert len(pos) == 3  # backwards row and duplicate dropped
    assert pd.isna(pos.loc[pos["person_id"] == "c", "department"]).all()
    assert pos["company"].isna().all()  # optional column absent from the file
    assert set(zip(data.person_skills["person_id"], data.person_skills["skill"], strict=True)) == {
        ("a", "Python"),
        ("a", "SQL"),
        ("c", "Triage"),
    }
    text = " ".join(data.warnings)
    assert "ending before start" in text and "duplicate" in text and "no positions" in text


def test_missing_column_is_a_schema_error(files: tuple[Path, Path]) -> None:
    with pytest.raises(SchemaError, match="start_date"):
        load_career_data(*files, column_map={"pid": "person_id", "job_title": "title"})


def test_missing_file_points_at_data_readme(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"data/README\.md"):
        load_career_data(tmp_path / "nope.csv", tmp_path / "nope2.csv")


def test_parquet_input(tmp_path: Path) -> None:
    pd.DataFrame(
        {
            "person_id": ["a", "a"],
            "title": ["Analyst", "Manager"],
            "start_date": pd.to_datetime(["2015-01-01", "2018-01-01"]),
            "end_date": pd.to_datetime(["2017-12-31", None]),
        }
    ).to_parquet(tmp_path / "p.parquet")
    pd.DataFrame({"person_id": ["a"], "skill": ["Excel"]}).to_parquet(tmp_path / "s.parquet")
    data = load_career_data(tmp_path / "p.parquet", tmp_path / "s.parquet")
    assert len(data.positions) == 2
    assert data.positions["end_date"].isna().sum() == 1
