"""Adapters that wrap the system under test for the harness.

This package, and only this package, imports ``wayfinder`` model code. Ground truth
and scoring never do (D-013, enforced by tests/test_truth.py).
"""

from eval.methods.wayfinder_v0 import WayfinderV0

MODEL_NAMES = ("wayfinder",)

__all__ = ["MODEL_NAMES", "WayfinderV0"]
