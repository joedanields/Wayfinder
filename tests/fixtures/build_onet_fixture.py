"""Regenerate the miniature O*NET fixture in tests/fixtures/onet/.

The fixture follows the real O*NET text-distribution *format* (file names, columns,
"n/a" conventions, IM/LV scales). Its *values* (ratings, commodity codes, which
titles and tools belong to which occupation) are hand-written test values. They are
not O*NET data and must not be read as such.

It deliberately contains edge cases the loader and ontology must handle:

- an occupation with no ratings and no job zone (11-9199.00)
- a title ("Analyst") shared by two occupations
- a name ("Mathematics") that is both a skill element and a knowledge element
- a technology example ("SAS") listed under two different commodities
- a Recommend Suppress = Y row and a Not Relevant = Y row
- examples whose punctuation carries meaning: C++, C#, Node.js, Microsoft .NET Framework

Run: python tests/fixtures/build_onet_fixture.py
"""

from __future__ import annotations

from pathlib import Path

OUT = Path(__file__).parent / "onet"

OCCUPATIONS = [
    ("11-2021.00", "Marketing Managers", "Plan, direct, or coordinate marketing policies.", 4),
    ("11-9199.00", "Managers, All Other", "All managers not listed separately.", None),
    ("13-1111.00", "Management Analysts", "Conduct organizational studies and evaluations.", 4),
    ("13-2011.00", "Accountants and Auditors", "Examine and interpret accounting records.", 4),
    ("15-1211.00", "Computer Systems Analysts", "Analyze data processing problems.", 4),
    ("15-1252.00", "Software Developers", "Research, design, and develop software.", 4),
    ("15-2051.00", "Data Scientists", "Transform raw data into meaningful information.", 5),
    ("29-1141.00", "Registered Nurses", "Assess patient health problems and needs.", 3),
    ("43-4051.00", "Customer Service Representatives", "Interact with customers.", 2),
]
TITLE = {code: title for code, title, _, _ in OCCUPATIONS}

CONTENT_MODEL = [
    ("2", "Worker Requirements"),
    ("2.A", "Basic Skills"),
    ("2.A.1", "Content"),
    ("2.A.1.a", "Reading Comprehension"),
    ("2.A.1.b", "Active Listening"),
    ("2.A.1.c", "Writing"),
    ("2.A.1.d", "Speaking"),
    ("2.A.1.e", "Mathematics"),
    ("2.A.2", "Process"),
    ("2.A.2.a", "Critical Thinking"),
    ("2.B", "Cross-Functional Skills"),
    ("2.B.1", "Social Skills"),
    ("2.B.1.a", "Social Perceptiveness"),
    ("2.B.1.c", "Persuasion"),
    ("2.B.1.f", "Service Orientation"),
    ("2.B.3", "Technical Skills"),
    ("2.B.3.e", "Programming"),
    ("2.B.4", "Systems Skills"),
    ("2.B.4.g", "Systems Analysis"),
    ("2.B.5", "Resource Management Skills"),
    ("2.B.5.d", "Management of Personnel Resources"),
    ("2.C", "Knowledge"),
    ("2.C.1", "Business and Management"),
    ("2.C.1.a", "Administration and Management"),
    ("2.C.1.c", "Economics and Accounting"),
    ("2.C.1.d", "Sales and Marketing"),
    ("2.C.1.e", "Customer and Personal Service"),
    ("2.C.3", "Engineering and Technology"),
    ("2.C.3.a", "Computers and Electronics"),
    ("2.C.4", "Mathematics and Science"),
    ("2.C.4.a", "Mathematics"),
    ("2.C.5", "Health Services"),
    ("2.C.5.a", "Medicine and Dentistry"),
]
NAME = dict(CONTENT_MODEL)
SKILL_IDS = [e for e, _ in CONTENT_MODEL if e.startswith(("2.A.", "2.B.")) and e.count(".") == 3]
KNOWLEDGE_IDS = [e for e, _ in CONTENT_MODEL if e.startswith("2.C.") and e.count(".") == 3]

DEFAULT_IM = 2.0
# Importance (1-5) per occupation; unspecified elements get DEFAULT_IM.
IMPORTANCE: dict[str, dict[str, float]] = {
    "15-1252.00": {
        "2.B.3.e": 4.6, "2.A.2.a": 4.0, "2.A.1.a": 3.9, "2.B.4.g": 3.8, "2.A.1.e": 3.0,
        "2.A.1.c": 3.2, "2.A.1.b": 3.4, "2.A.1.d": 3.1,
        "2.C.3.a": 4.7, "2.C.4.a": 3.6, "2.C.1.e": 2.9, "2.C.1.a": 2.5,
    },
    "15-2051.00": {
        "2.B.3.e": 4.2, "2.A.1.e": 4.4, "2.A.2.a": 4.2, "2.A.1.a": 4.1, "2.B.4.g": 3.5,
        "2.A.1.c": 3.6, "2.C.4.a": 4.6, "2.C.3.a": 4.3,
    },
    "15-1211.00": {
        "2.B.4.g": 4.4, "2.A.2.a": 4.1, "2.A.1.a": 4.1, "2.B.3.e": 3.3, "2.A.1.b": 3.9,
        "2.C.3.a": 4.6, "2.C.1.a": 3.2, "2.C.1.e": 3.6,
    },
    "13-1111.00": {
        "2.A.2.a": 4.2, "2.A.1.d": 4.0, "2.A.1.c": 4.0, "2.A.1.a": 4.1, "2.B.1.c": 3.5,
        "2.B.4.g": 3.6, "2.A.1.b": 4.0, "2.C.1.a": 4.4, "2.C.1.c": 3.7, "2.C.1.e": 3.4,
    },
    "11-2021.00": {
        "2.B.1.c": 4.0, "2.A.1.d": 4.1, "2.B.1.a": 3.8, "2.B.5.d": 3.9, "2.A.2.a": 3.9,
        "2.C.1.d": 4.8, "2.C.1.a": 4.2, "2.C.1.e": 4.1,
    },
    "13-2011.00": {
        "2.A.1.e": 3.9, "2.A.1.a": 4.0, "2.A.2.a": 3.9, "2.A.1.c": 3.5,
        "2.C.1.c": 4.8, "2.C.4.a": 3.9, "2.C.1.a": 3.3,
    },
    "43-4051.00": {
        "2.B.1.f": 4.2, "2.A.1.b": 4.2, "2.A.1.d": 4.0, "2.B.1.a": 3.6,
        "2.C.1.e": 4.7, "2.C.1.d": 3.0,
    },
    "29-1141.00": {
        "2.B.1.a": 4.0, "2.B.1.f": 4.1, "2.A.1.b": 4.2, "2.A.2.a": 4.2, "2.A.1.d": 4.0,
        "2.C.5.a": 4.3, "2.C.1.e": 4.4,
    },
}  # fmt: skip
RATED = list(IMPORTANCE)  # 11-9199.00 deliberately has no ratings

SUPPRESSED = {("43-4051.00", "2.B.3.e", "LV")}
NOT_RELEVANT = {("29-1141.00", "2.B.3.e")}

COMMODITIES = {
    "43232405": ("Object or component oriented development software", "432324", "Development software"),
    "43232403": ("Development environment software", "432324", "Development software"),
    "43232409": ("Web platform development software", "432324", "Development software"),
    "43232402": ("Configuration management software", "432324", "Development software"),
    "43232110": ("Spreadsheet software", "432321", "Business function specific software"),
    "43232106": ("Word processing software", "432321", "Business function specific software"),
    "43231601": ("Accounting software", "432316", "Finance accounting and enterprise resource planning software"),
    "43232306": ("Data base user interface and query software", "432323", "Information retrieval or search software"),
    "43232314": ("Business intelligence and data analysis software", "432323", "Information retrieval or search software"),
    "43232612": ("Analytical or scientific software", "432326", "Industry specific software"),
    "43232611": ("Medical software", "432326", "Industry specific software"),
    "43232311": ("Customer relationship management CRM software", "432323", "Information retrieval or search software"),
    "43211508": ("Personal computers", "432115", "Computers"),
    "42181701": ("Stethoscopes", "421817", "Medical diagnostic instruments"),
    "43191501": ("Mobile phones", "431915", "Personal communication devices"),
}  # fmt: skip

ALL_RATED = RATED
# (example, commodity code, occupations, hot technology, in demand)
TECHNOLOGY = [
    ("Microsoft Excel", "43232110", ALL_RATED, "Y", "N"),
    ("Microsoft Word", "43232106", ["13-1111.00", "11-2021.00", "13-2011.00", "43-4051.00",
                                    "29-1141.00", "15-1211.00"], "N", "N"),
    ("Python", "43232405", ["15-1252.00", "15-2051.00", "15-1211.00"], "Y", "Y"),
    ("Java", "43232405", ["15-1252.00"], "Y", "Y"),
    ("C++", "43232405", ["15-1252.00"], "Y", "N"),
    ("C#", "43232405", ["15-1252.00"], "Y", "N"),
    ("Git", "43232402", ["15-1252.00"], "Y", "N"),
    ("Node.js", "43232409", ["15-1252.00"], "Y", "N"),
    ("Microsoft .NET Framework", "43232403", ["15-1252.00"], "Y", "N"),
    ("Structured query language SQL", "43232306", ["15-1252.00", "15-2051.00", "15-1211.00"],
     "Y", "Y"),
    ("R", "43232612", ["15-2051.00"], "Y", "N"),
    ("Tableau", "43232314", ["15-2051.00", "13-1111.00", "11-2021.00"], "Y", "N"),
    ("SAS", "43232612", ["15-2051.00", "13-2011.00"], "Y", "N"),
    ("SAS", "43232314", ["13-1111.00"], "Y", "N"),
    ("Salesforce CRM", "43232311", ["11-2021.00", "43-4051.00"], "Y", "N"),
    ("Intuit QuickBooks", "43231601", ["13-2011.00"], "Y", "N"),
    ("Epic Systems", "43232611", ["29-1141.00"], "Y", "N"),
]  # fmt: skip
TOOLS = [
    ("Personal computers", "43211508", ALL_RATED),
    ("Stethoscopes", "42181701", ["29-1141.00"]),
    ("Mobile phones", "43191501", ["43-4051.00", "11-2021.00"]),
]

# (code, alternate title, short title)
ALTERNATE_TITLES = [
    ("15-1252.00", "Software Engineer", None),
    ("15-1252.00", "Software Developer", None),
    ("15-1252.00", "Application Developer", None),
    ("15-1252.00", "Software Development Engineer", "SDE"),
    ("15-2051.00", "Data Scientist", None),
    ("15-2051.00", "Machine Learning Engineer", None),
    ("15-2051.00", "Quantitative Analyst", None),
    ("15-1211.00", "Systems Analyst", None),
    ("15-1211.00", "Business Systems Analyst", None),
    ("15-1211.00", "Analyst", None),
    ("13-1111.00", "Management Consultant", None),
    ("13-1111.00", "Strategy Consultant", None),
    ("13-1111.00", "Strategy Associate", None),
    ("13-1111.00", "Business Analyst", None),
    ("13-1111.00", "Analyst", None),
    ("11-2021.00", "Marketing Manager", None),
    ("11-2021.00", "Brand Manager", None),
    ("11-2021.00", "Marketing Director", None),
    ("13-2011.00", "Accountant", None),
    ("13-2011.00", "Staff Accountant", None),
    ("13-2011.00", "Certified Public Accountant", "CPA"),
    ("13-2011.00", "Auditor", None),
    ("43-4051.00", "Customer Service Representative", "CSR"),
    ("43-4051.00", "Call Center Agent", None),
    ("43-4051.00", "Customer Care Specialist", None),
    ("29-1141.00", "Registered Nurse", "RN"),
    ("29-1141.00", "Staff Nurse", None),
    ("29-1141.00", "Charge Nurse", None),
]
REPORTED_TITLES = [
    ("15-1252.00", "Senior Software Engineer", "Y"),
    ("15-1252.00", "Developer", "N"),
    ("43-4051.00", "Customer Service Agent", "Y"),
]
RELATED = [
    ("15-1252.00", "15-1211.00", "Primary-Short", 1),
    ("15-2051.00", "15-1252.00", "Primary-Short", 1),
    ("13-1111.00", "11-2021.00", "Primary-Long", 2),
]


def _write(name: str, header: list[str], rows: list[list[object]]) -> None:
    def cell(v: object) -> str:
        return "n/a" if v is None else str(v)

    lines = ["\t".join(header)] + ["\t".join(cell(v) for v in r) for r in rows]
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _level(im: float) -> float:
    return round(min(7.0, max(0.0, im * 1.5 - 0.5)), 2)


def _ratings_rows(element_ids: list[str]) -> list[list[object]]:
    rows = []
    for code in RATED:
        for eid in element_ids:
            im = IMPORTANCE[code].get(eid, DEFAULT_IM)
            not_relevant = (code, eid) in NOT_RELEVANT
            lv = 0.0 if not_relevant else _level(im)
            for scale, name, value in (("IM", "Importance", im), ("LV", "Level", lv)):
                suppress = "Y" if (code, eid, scale) in SUPPRESSED else "N"
                nr = None if scale == "IM" else ("Y" if not_relevant else "N")
                rows.append([
                    code, TITLE[code], eid, NAME[eid], scale, name, value,
                    8, 0.21, round(value - 0.4, 2), round(value + 0.4, 2),
                    suppress, nr, "08/2023", "Analyst",
                ])  # fmt: skip
    return rows


RATINGS_HEADER = [
    "O*NET-SOC Code", "Title", "Element ID", "Element Name", "Scale ID", "Scale Name",
    "Data Value", "N", "Standard Error", "Lower CI Bound", "Upper CI Bound",
    "Recommend Suppress", "Not Relevant", "Date", "Domain Source",
]  # fmt: skip


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    _write(
        "Occupation Data.txt",
        ["O*NET-SOC Code", "Title", "Description"],
        [[c, t, d] for c, t, d, _ in OCCUPATIONS],
    )
    _write(
        "Job Zones.txt",
        ["O*NET-SOC Code", "Title", "Job Zone", "Date", "Domain Source"],
        [[c, t, z, "08/2023", "Analyst"] for c, t, _, z in OCCUPATIONS if z is not None],
    )
    _write(
        "Content Model Reference.txt",
        ["Element ID", "Element Name", "Description"],
        [[e, n, f"Fixture description of {n.lower()}."] for e, n in CONTENT_MODEL],
    )
    _write("Skills.txt", RATINGS_HEADER, _ratings_rows(SKILL_IDS))
    _write("Knowledge.txt", RATINGS_HEADER, _ratings_rows(KNOWLEDGE_IDS))
    _write(
        "Technology Skills.txt",
        ["O*NET-SOC Code", "Title", "Example", "Commodity Code", "Commodity Title",
         "Hot Technology", "In Demand"],
        [
            [code, TITLE[code], ex, cc, COMMODITIES[cc][0], hot, demand]
            for ex, cc, codes, hot, demand in TECHNOLOGY
            for code in codes
        ],
    )  # fmt: skip
    _write(
        "Tools Used.txt",
        ["O*NET-SOC Code", "Title", "Example", "Commodity Code", "Commodity Title"],
        [
            [code, TITLE[code], ex, cc, COMMODITIES[cc][0]]
            for ex, cc, codes in TOOLS
            for code in codes
        ],
    )
    _write(
        "Alternate Titles.txt",
        ["O*NET-SOC Code", "Title", "Alternate Title", "Short Title", "Source(s)"],
        [[c, TITLE[c], alt, short, "08"] for c, alt, short in ALTERNATE_TITLES],
    )
    _write(
        "Sample of Reported Titles.txt",
        ["O*NET-SOC Code", "Title", "Reported Job Title", "Shown in My Next Move"],
        [[c, TITLE[c], t, shown] for c, t, shown in REPORTED_TITLES],
    )
    _write(
        "Related Occupations.txt",
        ["O*NET-SOC Code", "Title", "Related O*NET-SOC Code", "Related Title",
         "Relatedness Tier", "Index"],
        [[c, TITLE[c], r, TITLE[r], tier, i] for c, r, tier, i in RELATED],
    )  # fmt: skip
    _write(
        "UNSPSC Reference.txt",
        ["Commodity Code", "Commodity Title", "Class Code", "Class Title", "Family Code",
         "Family Title", "Segment Code", "Segment Title"],
        [
            [cc, title, klass, ktitle, "4323", "Software", "43",
             "Information Technology Broadcasting and Telecommunications"]
            for cc, (title, klass, ktitle) in sorted(COMMODITIES.items())
        ],
    )  # fmt: skip


if __name__ == "__main__":
    main()
