"""Normalisation is where silent wrongness hides: every case here is a merge or split
that would corrupt a skill vector without raising anything."""

from __future__ import annotations

import pytest

from wayfinder.text.normalize import (
    acronym_aliases,
    light_stem,
    normalize_text,
    normalize_title,
    strip_seniority,
    vendor_alias,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # Punctuation that distinguishes skills must survive.
        ("C++", "c++"),
        ("C#", "c#"),
        ("C", "c"),
        ("Node.js", "node.js"),
        ("Microsoft .NET Framework", "microsoft .net framework"),
        # Punctuation that does not must go.
        ("Associate, Strategy", "associate strategy"),
        ("Sr. Software Engineer", "sr software engineer"),
        ("UI/UX Designer", "ui ux designer"),
        ("e-commerce", "e commerce"),
        ("front_end", "front end"),
        ("Certified Public Accountant (CPA)", "certified public accountant cpa"),
        ("A + B", "a b"),
        ("Acme Inc.", "acme inc"),
        # Case, whitespace, symbols, unicode.
        ("  Data   SCIENTIST ", "data scientist"),
        ("Excel®", "excel"),
        ("Women" + chr(0x2019) + "s Health Nurse", "womens health nurse"),  # curly apostrophe
        ("R&D Manager", "r and d manager"),
        ("ﬁnance", "finance"),  # NFKC ligature
        ("Café Manager", "café manager"),
        ("Sales — Lead", "sales lead"),
        ("", ""),
        ("...", ""),
    ],
)
def test_normalize_text(raw: str, expected: str) -> None:
    assert normalize_text(raw) == expected


def test_normalize_text_is_idempotent() -> None:
    for s in ["C++ / Node.js", "Sr. V.P., Sales & Ops", "Microsoft .NET Framework"]:
        once = normalize_text(s)
        assert normalize_text(once) == once


def test_distinct_languages_stay_distinct() -> None:
    forms = {normalize_text(s) for s in ["C", "C++", "C#", "R", ".NET", "NET"]}
    assert len(forms) == 6


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Sr. Software Engineer", "senior software engineer"),
        ("Asst. Mgr, Mktg", "assistant manager marketing"),
        ("VP Ops", "vice president operations"),
        ("HR Business Partner", "human resources business partner"),
        # Ambiguous abbreviations are deliberately left alone.
        ("Dev Eng", "dev eng"),
    ],
)
def test_normalize_title_expands_unambiguous_abbreviations(raw: str, expected: str) -> None:
    assert normalize_title(raw) == expected


@pytest.mark.parametrize(
    ("normalized", "expected"),
    [
        ("senior software engineer ii", "software engineer"),
        ("lead data scientist", "data scientist"),
        ("staff accountant", "staff accountant"),  # "staff" is part of the occupation
        ("strategy associate", "strategy associate"),
        ("senior", "senior"),  # never strip to nothing
    ],
)
def test_strip_seniority(normalized: str, expected: str) -> None:
    assert strip_seniority(normalized) == expected


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("developers", "developer"),
        ("analysts", "analyst"),
        ("technologies", "technology"),
        ("business", "business"),
        ("analysis", "analysis"),
        ("status", "status"),
        ("gas", "gas"),  # too short to fold
    ],
)
def test_light_stem(token: str, expected: str) -> None:
    assert light_stem(token) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Structured query language SQL", ["sql", "structured query language"]),
        (
            "Customer relationship management CRM software",
            ["crm", "customer relationship management software"],
        ),
        ("Microsoft SQL Server", []),  # SQL does not abbreviate "Microsoft"
        ("Python", []),
        ("SAS", []),  # all-caps but nothing precedes it
    ],
)
def test_acronym_aliases(raw: str, expected: list[str]) -> None:
    assert acronym_aliases(raw) == expected


@pytest.mark.parametrize(
    ("normalized", "expected"),
    [
        ("microsoft excel", "excel"),
        ("intuit quickbooks", "quickbooks"),
        ("salesforce crm", None),
        ("microsoft", None),
    ],
)
def test_vendor_alias(normalized: str, expected: str | None) -> None:
    assert vendor_alias(normalized) == expected
