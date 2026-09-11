"""Ground truth must not depend on the resolver under test (D-013).

These tests fail if the ground-truth path imports the live resolver, whether directly,
transitively, or at run time, or if changing the live resolver changes a truth label.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from eval.truth import FrozenOccupation, StrictTitle, build_definitions, role_id
from wayfinder.ingest.onet import OnetIR

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests" / "fixtures" / "onet"

# Everything in wayfinder that is under test. Only data loading (wayfinder.ingest,
# wayfinder.frames) may be used by the ground-truth path.
LIVE = (
    "wayfinder.ontology",
    "wayfinder.text",
    "wayfinder.priors",
    "wayfinder.profile",
    "wayfinder.retrieval",
    "wayfinder.graph",
    "wayfinder.rerank",
    "wayfinder.paths",
)
# Modules that decide or compute ground truth, or score against it.
GROUND_TRUTH_PATH = {
    "eval.truth",
    "eval.truth.definitions",
    "eval.truth.frozen_resolver_v1",
    "eval.truth.normalize_v1",
    "eval.departments",
    "eval.split",
    "eval.scoring",
    "eval.metrics",
    "eval.thinning",
    "eval.report",
    "eval.plot",
    "eval.protocol",
    "eval.config",
    "eval.synthetic",
}


def module_path(module: str) -> Path:
    path = REPO.joinpath(*module.split("."))
    return path / "__init__.py" if path.is_dir() else path.with_suffix(".py")


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module)
    return found


def test_import_scanner_catches_a_violation(tmp_path: Path) -> None:
    bad = tmp_path / "bad.py"
    bad.write_text(
        "from wayfinder.ontology.titles import TitleResolver\nimport wayfinder.text.normalize\n",
        encoding="utf-8",
    )
    assert {"wayfinder.ontology.titles", "wayfinder.text.normalize"} <= imported_modules(bad)


def test_truth_package_imports_nothing_from_wayfinder() -> None:
    for path in (REPO / "eval" / "truth").glob("*.py"):
        offenders = {m for m in imported_modules(path) if m.split(".")[0] == "wayfinder"}
        assert not offenders, f"{path.name} imports {offenders}"


@pytest.mark.parametrize("module", sorted(GROUND_TRUTH_PATH))
def test_ground_truth_path_is_closed_and_never_imports_live_code(module: str) -> None:
    for imported in imported_modules(module_path(module)):
        assert not imported.startswith(LIVE), f"{module} imports live module {imported}"
        if imported.split(".")[0] == "eval":
            # Any harness module the ground-truth path uses must itself be on the path,
            # otherwise a live import could arrive transitively.
            assert imported in GROUND_TRUTH_PATH, f"{module} imports {imported}, not on the path"


def test_ground_truth_path_runs_with_the_live_resolver_blocked() -> None:
    script = textwrap.dedent(
        f"""
        import importlib.abc, sys
        from pathlib import Path

        LIVE = {LIVE!r}

        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name.startswith(LIVE):
                    raise ImportError("ground-truth path imported live module " + name)
                return None

        sys.meta_path.insert(0, Block())
        try:
            import wayfinder.ontology.titles  # negative control: the blocker must bite
        except ImportError:
            pass
        else:
            sys.exit("blocker did not block")

        from wayfinder.ingest.onet import ingest
        from eval.config import MetricsConfig, SplitConfig, SyntheticConfig, ThinningConfig
        from eval.departments import DepartmentResolver
        from eval.report import curve_frame
        from eval.scoring import score_definition
        from eval.split import temporal_split
        from eval.synthetic import generate
        from eval.thinning import bucket_order, thin_cases
        from eval.truth import build_definitions

        ir = ingest(Path({str(FIXTURE)!r}))
        truth = build_definitions(ir.occupation_titles)
        dept = DepartmentResolver("auto", truth.occupation.resolver)
        train, cases, _ = temporal_split(generate(SyntheticConfig(n_people=150)), dept,
                                         SplitConfig())
        queries = thin_cases(cases, ThinningConfig(levels=(0, 1)))
        recs = {{("none", c.query.query_id): [] for c in queries}}
        labelled = 0
        for definition in truth:
            frame, stats = score_definition(definition, ["none"], queries, recs,
                                            train.candidate_roles, True, 100, (0, 1, 2))
            curve_frame(frame, MetricsConfig(), bucket_order((0, 1, 2)))
            labelled += stats["queries"]
        assert labelled > 0
        leaked = sorted(m for m in sys.modules if m.startswith(LIVE))
        assert not leaked, leaked
        print("OK", labelled)
        """
    )
    env = os.environ | {"PYTHONPATH": str(REPO)}
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=REPO, env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.startswith("OK")


# sha256 of each frozen file with line endings normalised to LF (so a CRLF checkout on
# Windows hashes the same). These files must never change: add a v2 beside them and
# bump the version instead, so old reports stay reproducible.
FROZEN = {
    "eval/truth/normalize_v1.py": (
        "18c9711c341b8f80a6cc8ab4a59a8267d3fcf9180f07757df084f1fcd71118ad"
    ),
    "eval/truth/frozen_resolver_v1.py": (
        "cb410ff394f060e5a02cb6552d15c3dd3d3f9544ba1feec356881193d3811104"
    ),
}


@pytest.mark.parametrize("relpath", sorted(FROZEN))
def test_frozen_ground_truth_files_are_unchanged(relpath: str) -> None:
    import hashlib

    data = (REPO / relpath).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(data).hexdigest() == FROZEN[relpath], (
        f"{relpath} changed. Frozen ground-truth code must not be edited: add a v2 module "
        "and a new version string instead, so earlier reports stay reproducible."
    )


TITLES = [
    "Software Engineer", "Sr. Staff Accountant", "Analyst", "Associate, Strategy",
    "HR Mgr", "RN", "Member of Technical Staff", "Senior Data Scientist II",
]  # fmt: skip


def _labels(ir: OnetIR) -> dict[str, tuple[frozenset[str], frozenset[str]]]:
    truth = build_definitions(ir.occupation_titles)
    return {t: (truth.strict.label(t), truth.occupation.label(t)) for t in TITLES}


def test_changing_the_live_resolver_cannot_move_truth(onet_ir: OnetIR, monkeypatch) -> None:
    import wayfinder.ontology.titles as live_titles
    import wayfinder.text.normalize as live_norm

    before = _labels(onet_ir)

    def explode(*_args, **_kwargs):
        raise AssertionError("ground truth called the live resolver")

    monkeypatch.setattr(live_norm, "TITLE_ABBREVIATIONS", {})
    monkeypatch.setattr(live_norm, "SENIORITY_TOKENS", frozenset())
    monkeypatch.setattr(live_norm, "normalize_title", explode)
    monkeypatch.setattr(live_titles.TitleResolver, "resolve", explode)
    assert _labels(onet_ir) == before


# ------------------------------------------------------------- golden behaviour


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Sr. Software Engineer", {"senior software engineer"}),
        ("Associate, Strategy", {"associate strategy"}),
        ("  ...  ", set()),
    ],
)
def test_strict_title(title: str, expected: set[str]) -> None:
    assert StrictTitle().label(title) == frozenset(expected)


def test_role_ids_are_fixed_points_of_the_strict_definition() -> None:
    strict = StrictTitle()
    for title in TITLES:
        role = role_id(title)
        assert role is not None and strict.label(role) == frozenset({role})


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Software Engineer", {"15-1252.00"}),
        ("Software Developers", {"15-1252.00"}),
        ("RN", {"29-1141.00"}),
        ("Sr. Staff Accountant", {"13-2011.00"}),  # seniority stripped
        ("Analyst", {"13-1111.00", "15-1211.00"}),  # ambiguous: all readings
        # No fuzzy stage: the live resolver maps this to 13-1111.00 by BM25, the frozen
        # ground-truth resolver deliberately does not.
        ("Associate, Strategy", set()),
        ("Member of Technical Staff", set()),
    ],
)
def test_frozen_occupation(onet_ir: OnetIR, title: str, expected: set[str]) -> None:
    assert build_definitions(onet_ir.occupation_titles).occupation.label(title) == frozenset(
        expected
    )


def test_ambiguous_titles_can_be_dropped(onet_ir: OnetIR) -> None:
    truth = build_definitions(onet_ir.occupation_titles, "drop")
    assert truth.occupation.label("Analyst") == frozenset()
    assert truth.occupation.label("Software Engineer") == frozenset({"15-1252.00"})


def test_versions_and_alias_digest(onet_ir: OnetIR) -> None:
    truth = build_definitions(onet_ir.occupation_titles)
    assert [d.name for d in truth] == ["strict_title", "occupation"]
    assert truth.strict.version == "title-norm-v1"
    assert truth.occupation.version == "occupation-v1"
    digest = truth.occupation.resolver.alias_digest
    assert len(digest) == 12
    assert build_definitions(onet_ir.occupation_titles).occupation.resolver.alias_digest == digest
    with pytest.raises(ValueError):
        FrozenOccupation(truth.occupation.resolver, "maybe")  # type: ignore[arg-type]
