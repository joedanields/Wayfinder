from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import pytest

from wayfinder.cli import main as cli_main
from wayfinder.ingest import onet
from wayfinder.ingest.schema import Column, SchemaError, TableSpec, coerce


def _edit(path: Path, old: str, new: str, count: int = 1) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{old!r} not in {path.name}"
    path.write_text(text.replace(old, new, count), encoding="utf-8")


# ------------------------------------------------------------------ locating files


def test_locate_flat_dir(onet_fixture_dir: Path) -> None:
    assert onet.locate_onet_dir(onet_fixture_dir) == onet_fixture_dir


def test_locate_nested_release_dir(tmp_path: Path, onet_fixture_dir: Path) -> None:
    nested = tmp_path / "db_29_1_text"
    shutil.copytree(onet_fixture_dir, nested)
    found = onet.locate_onet_dir(tmp_path)
    assert found == nested
    assert onet.detect_release(found) == "29.1"


def test_locate_missing_points_at_data_readme(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"data/README\.md"):
        onet.locate_onet_dir(tmp_path)


# ------------------------------------------------------------------- IR contents


def test_ir_tables_present_with_expected_columns(onet_ir: onet.OnetIR) -> None:
    tables = onet_ir.tables()
    assert set(tables) == set(onet.IR_TABLES)
    assert list(onet_ir.occupations.columns) == [
        "onet_soc_code", "title", "description", "soc_major_group", "job_zone",
    ]  # fmt: skip
    assert {"importance", "level", "level_not_relevant"} <= set(onet_ir.element_ratings.columns)


def test_occupations_include_unrated_occupation_with_null_job_zone(onet_ir: onet.OnetIR) -> None:
    occ = onet_ir.occupations.set_index("onet_soc_code")
    assert len(occ) == 9
    assert pd.isna(occ.loc["11-9199.00", "job_zone"])
    assert occ.loc["15-1252.00", "job_zone"] == 4
    assert occ.loc["15-1252.00", "soc_major_group"] == "15"


def test_titles_have_all_sources(onet_ir: onet.OnetIR) -> None:
    t = onet_ir.occupation_titles
    assert set(t["source"]) == {"canonical", "alternate", "short", "reported"}
    rn = t[t["onet_soc_code"] == "29-1141.00"]
    assert ("RN", "short") in set(zip(rn["title"], rn["source"], strict=True))
    # "Analyst" is shared by two occupations and must survive for both.
    analyst = t[(t["title"] == "Analyst") & (t["source"] == "alternate")]
    assert set(analyst["onet_soc_code"]) == {"13-1111.00", "15-1211.00"}


def test_ratings_pivot_im_and_lv_into_one_row(onet_ir: onet.OnetIR) -> None:
    r = onet_ir.element_ratings.set_index(["onet_soc_code", "element_id"])
    row = r.loc[("15-1252.00", "2.B.3.e")]
    assert row["domain"] == "skills"
    assert row["importance"] == pytest.approx(4.6)
    assert row["level"] == pytest.approx(6.4)
    assert row["importance_se"] == pytest.approx(0.21)
    # 8 rated occupations x (12 skills + 7 knowledge) elements
    assert len(r) == 8 * 19


def test_suppress_and_not_relevant_flags(onet_ir: onet.OnetIR) -> None:
    r = onet_ir.element_ratings.set_index(["onet_soc_code", "element_id"])
    csr = r.loc[("43-4051.00", "2.B.3.e")]
    assert bool(csr["level_suppressed"]) is True
    assert bool(csr["importance_suppressed"]) is False
    rn = r.loc[("29-1141.00", "2.B.3.e")]
    assert bool(rn["level_not_relevant"]) is True
    assert rn["level"] == 0.0
    assert r["importance_suppressed"].dtype == "boolean"
    assert not r["level_not_relevant"].isna().any()


def test_elements_hierarchy_and_domain(onet_ir: onet.OnetIR) -> None:
    e = onet_ir.elements.set_index("element_id")
    assert e.loc["2.B.3.e", "parent_id"] == "2.B.3"
    assert e.loc["2.B.3.e", "depth"] == 4
    assert pd.isna(e.loc["2", "parent_id"])
    assert e.loc["2.A.1.e", "domain"] == "skills"
    assert e.loc["2.C.4.a", "domain"] == "knowledge"
    assert e.loc["2.C.4", "domain"] is None  # category node, not rated
    # Same name in two domains is kept as two elements.
    assert (e["name"] == "Mathematics").sum() == 2


def test_technology_and_tools_combined(onet_ir: onet.OnetIR) -> None:
    tech = onet_ir.technology
    assert set(tech["kind"]) == {"technology", "tool"}
    assert tech.loc[tech["kind"] == "tool", "hot_technology"].isna().all()
    py = tech[(tech["example"] == "Python") & (tech["onet_soc_code"] == "15-1252.00")]
    assert len(py) == 1
    assert bool(py["hot_technology"].iloc[0]) and bool(py["in_demand"].iloc[0])
    # Punctuation that carries meaning is preserved verbatim in the IR.
    assert {"C++", "C#", "Node.js", "Microsoft .NET Framework"} <= set(tech["example"])
    # SAS appears under two commodities; the IR keeps both rows.
    assert tech.loc[tech["example"] == "SAS", "commodity_code"].nunique() == 2


def test_commodities_from_unspsc_reference(onet_ir: onet.OnetIR) -> None:
    c = onet_ir.commodities.set_index("commodity_code")
    assert c.loc["43232405", "class_title"] == "Development software"
    assert set(onet_ir.technology["commodity_code"]) <= set(c.index)


def test_commodities_derived_when_unspsc_absent(onet_copy: Path) -> None:
    (onet_copy / "UNSPSC Reference.txt").unlink()
    ir = onet.ingest(onet_copy)
    assert set(ir.commodities["commodity_code"]) == set(ir.technology["commodity_code"])
    assert ir.commodities["class_code"].isna().all()


def test_optional_files_absent_give_empty_tables(onet_copy: Path) -> None:
    for name in ("Tools Used.txt", "Related Occupations.txt", "Sample of Reported Titles.txt"):
        (onet_copy / name).unlink()
    ir = onet.ingest(onet_copy)
    assert ir.related_occupations.empty
    assert list(ir.related_occupations.columns) == [
        "onet_soc_code", "related_code", "relatedness_tier", "rank",
    ]  # fmt: skip
    assert set(ir.technology["kind"]) == {"technology"}
    assert "reported" not in set(ir.occupation_titles["source"])


# ------------------------------------------------------------------- validation


def test_missing_required_file(onet_copy: Path) -> None:
    (onet_copy / "Skills.txt").unlink()
    with pytest.raises(SchemaError, match=r"required file missing: Skills\.txt"):
        onet.ingest(onet_copy)


def test_missing_required_column(onet_copy: Path) -> None:
    _edit(onet_copy / "Alternate Titles.txt", "Alternate Title\t", "Alt\t")
    with pytest.raises(SchemaError, match=r"missing required column\(s\) \['Alternate Title'\]"):
        onet.ingest(onet_copy)


def test_bad_soc_code_reports_line(onet_copy: Path) -> None:
    _edit(onet_copy / "Occupation Data.txt", "15-1252.00", "15-1252")
    with pytest.raises(SchemaError, match=r"'15-1252'.*lines \d"):
        onet.ingest(onet_copy)


def test_out_of_range_importance(onet_copy: Path) -> None:
    _edit(onet_copy / "Skills.txt", "IM\tImportance\t4.6", "IM\tImportance\t6.1")
    with pytest.raises(SchemaError, match=r"IM value\(s\) outside \[1\.0, 5\.0\]"):
        onet.ingest(onet_copy)


def test_non_numeric_value(onet_copy: Path) -> None:
    _edit(onet_copy / "Knowledge.txt", "IM\tImportance\t4.7", "IM\tImportance\thigh")
    with pytest.raises(SchemaError, match=r"non-numeric.*'high'"):
        onet.ingest(onet_copy)


def test_duplicate_rating_key(onet_copy: Path) -> None:
    path = onet_copy / "Skills.txt"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join([*lines, lines[1]]) + "\n", encoding="utf-8")
    with pytest.raises(SchemaError, match=r"duplicate the key"):
        onet.ingest(onet_copy)


def test_problems_from_several_files_reported_together(onet_copy: Path) -> None:
    (onet_copy / "Knowledge.txt").unlink()
    _edit(onet_copy / "Occupation Data.txt", "15-1252.00", "bad-code")
    with pytest.raises(SchemaError) as exc:
        onet.ingest(onet_copy)
    text = str(exc.value)
    assert "Knowledge.txt" in text and "bad-code" in text


def test_orphan_rows_dropped_with_warning(onet_copy: Path) -> None:
    with (onet_copy / "Alternate Titles.txt").open("a", encoding="utf-8") as fh:
        fh.write("99-9999.00\tGhost\tGhost Title\tn/a\t08\n")
    ir = onet.ingest(onet_copy)
    assert "Ghost Title" not in set(ir.occupation_titles["title"])
    assert any("99-9999.00" in w for w in ir.manifest["warnings"])


def test_unknown_scale_dropped_with_warning(onet_copy: Path) -> None:
    with (onet_copy / "Skills.txt").open("a", encoding="utf-8") as fh:
        fh.write(
            "15-1252.00\tSoftware Developers\t2.B.3.e\tProgramming\tXX\tOther\t1\t"
            "n/a\tn/a\tn/a\tn/a\tN\tn/a\t08/2023\tAnalyst\n"
        )
    ir = onet.ingest(onet_copy)
    assert any("XX" in w for w in ir.manifest["warnings"])


def test_rated_element_missing_from_content_model(onet_copy: Path) -> None:
    _edit(onet_copy / "Content Model Reference.txt", "2.B.3.e\tProgramming", "2.B.3.z\tOther")
    ir = onet.ingest(onet_copy)
    e = ir.elements.set_index("element_id")
    assert e.loc["2.B.3.e", "name"] == "Programming"
    assert any("missing from Content Model Reference" in w for w in ir.manifest["warnings"])


def test_cp1252_fallback(onet_copy: Path) -> None:
    path = onet_copy / "Occupation Data.txt"
    text = path.read_text(encoding="utf-8").replace("Marketing Managers", "Marketing Managers—X")
    path.write_bytes(text.encode("cp1252"))
    ir = onet.ingest(onet_copy)
    assert "Marketing Managers—X" in set(ir.occupations["title"])
    assert any("cp1252" in w for w in ir.manifest["warnings"])


def test_utf8_bom_is_stripped(onet_copy: Path) -> None:
    path = onet_copy / "Occupation Data.txt"
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    ir = onet.ingest(onet_copy)
    assert len(ir.occupations) == 9


def test_coerce_optional_column_filled_and_na_tokens() -> None:
    spec = TableSpec(
        "t",
        ("t.txt",),
        columns=(
            Column("A", "a"),
            Column("B", "b", kind="float", nullable=True),
            Column("C", "c", kind="flag", required=False, nullable=True),
        ),
    )
    raw = pd.DataFrame({"A": [" x ", "y"], "B": ["1.5", "n/a"]})
    out = coerce(raw, spec, "t.txt")
    assert out["a"].tolist() == ["x", "y"]
    assert out["b"].iloc[0] == 1.5 and pd.isna(out["b"].iloc[1])
    assert out["c"].isna().all() and out["c"].dtype == "boolean"


def test_coerce_rejects_null_in_non_nullable() -> None:
    spec = TableSpec("t", ("t.txt",), columns=(Column("A", "a"),))
    with pytest.raises(SchemaError, match=r"1 missing value\(s\) \(lines 3\)"):
        coerce(pd.DataFrame({"A": ["x", "n/a"]}), spec, "t.txt")


# ---------------------------------------------------------------------- caching


def test_parquet_roundtrip_is_lossless(onet_ir: onet.OnetIR, tmp_path: Path) -> None:
    onet.write_ir(onet_ir, tmp_path)
    back = onet.read_ir(tmp_path)
    for name in onet.IR_TABLES:
        pd.testing.assert_frame_equal(getattr(back, name), getattr(onet_ir, name), obj=name)
    assert back.manifest == onet_ir.manifest


def test_load_ir_uses_cache_until_source_changes(onet_copy: Path, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    first = onet.load_ir(onet_copy, cache)
    stamp = first.manifest["created_at"]
    assert onet.load_ir(onet_copy, cache).manifest["created_at"] == stamp
    assert first.manifest["source_files"]["Skills.txt"]

    with (onet_copy / "Alternate Titles.txt").open("a", encoding="utf-8") as fh:
        fh.write("15-1252.00\tSoftware Developers\tCoder\tn/a\t08\n")
    rebuilt = onet.load_ir(onet_copy, cache)
    assert "Coder" in set(rebuilt.occupation_titles["title"])


def test_load_ir_falls_back_to_cache_without_raw(onet_copy: Path, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    onet.load_ir(onet_copy, cache)
    shutil.rmtree(onet_copy)
    assert len(onet.load_ir(onet_copy, cache).occupations) == 9


def test_cli_ingest_writes_cache(onet_fixture_dir: Path, tmp_path: Path, capsys) -> None:
    out = tmp_path / "interim"
    assert cli_main(["ingest", "--raw", str(onet_fixture_dir), "--out", str(out)]) == 0
    assert (out / "manifest.json").is_file()
    assert (out / "element_ratings.parquet").is_file()
    assert "occupations" in capsys.readouterr().out


def test_cli_ingest_missing_raw_exits_2(tmp_path: Path, capsys) -> None:
    code = cli_main(["ingest", "--raw", str(tmp_path / "nope"), "--out", str(tmp_path / "o")])
    assert code == 2
    assert "data/README.md" in capsys.readouterr().err
