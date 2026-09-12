from __future__ import annotations

import shutil
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"
ONET_FIXTURE = FIXTURES / "onet"


@pytest.fixture(scope="session")
def onet_fixture_dir() -> Path:
    """Read-only path to the committed miniature O*NET release."""
    return ONET_FIXTURE


@pytest.fixture
def onet_copy(tmp_path: Path) -> Path:
    """A writable copy of the fixture release, for tests that corrupt files."""
    dest = tmp_path / "onet"
    shutil.copytree(ONET_FIXTURE, dest)
    return dest


@pytest.fixture(scope="session")
def onet_ir():
    """The fixture release ingested once per session (no cache written)."""
    from wayfinder.ingest.onet import ingest

    return ingest(ONET_FIXTURE)
