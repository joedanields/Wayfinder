"""Ground truth for the evaluation harness, independent of the system under test.

Nothing in this package imports ``wayfinder``. ``tests/test_truth.py`` enforces that
statically, and also by running the full ground-truth path in a subprocess with the
live resolver blocked. Title normalisation and occupation resolution are frozen,
versioned copies (``normalize_v1``, ``frozen_resolver_v1``). Changing Wayfinder's own
resolver therefore cannot move a single truth label.
"""

from eval.truth.definitions import (
    CorrectnessDefinition,
    FrozenOccupation,
    StrictTitle,
    TruthDefinitions,
    build_definitions,
    role_id,
)
from eval.truth.frozen_resolver_v1 import FrozenOccupationResolverV1

__all__ = [
    "CorrectnessDefinition",
    "FrozenOccupation",
    "FrozenOccupationResolverV1",
    "StrictTitle",
    "TruthDefinitions",
    "build_definitions",
    "role_id",
]
