"""Strategy names the report may see, without the harness importing model code.

`eval.methods` imports Wayfinder; the ground-truth path must not (D-013). The report
and its tests only need the names, so they live here.
"""

STRATEGY_NAMES = ("vector", "transition", "seniority")
