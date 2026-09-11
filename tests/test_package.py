import importlib

import pytest

MODULES = [
    "wayfinder",
    "wayfinder.ingest",
    "wayfinder.ontology",
    "wayfinder.priors",
    "wayfinder.graph",
    "wayfinder.profile",
    "wayfinder.retrieval",
    "wayfinder.rerank",
    "wayfinder.paths",
    "wayfinder.audit",
    "wayfinder.api",
    "eval",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name: str) -> None:
    importlib.import_module(name)
