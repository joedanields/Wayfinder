# NOTES

Decision log for implementation choices a stranger might question. Choices that
CLAUDE.md reserves for the author live in [DECISIONS.md](DECISIONS.md) instead. This
file is for plumbing-level choices that were made freely but still need a reason.

Newest entries at the bottom.

---

### 2026-09-11 — pandas, not polars

Both are in the stack; using both would be a duplicate dependency. pandas wins because
it is already what pyarrow, scikit-style tooling and most interviewers read fluently,
and the data sizes here (O*NET is tens of MB; postings tens of thousands of rows) do
not need polars' speed.

### 2026-09-11 — `eval/` is repo tooling, not part of the installed package

`src/wayfinder` is the product. `eval/` is the harness that judges it and is
importable only from the repo root (`python -m eval.run`, pytest `pythonpath = ["."]`).
The product never imports from `eval`. Later, a Wayfinder adapter will live in
`eval/methods/` and wrap the product. That keeps the dependency pointing one way: the
judge knows about the defendant, not the reverse.

### 2026-09-11 — uv for environment management

`uv sync` creates `.venv` and installs the project plus the `dev` dependency group
from `uv.lock`, so `make setup` is reproducible. The lockfile is committed.

### 2026-09-11 — `data/README.md` is not committed

CLAUDE.md asks for it and also says to never commit anything under `data/`. The
"never" rule was followed literally. Open question for the author in DECISIONS.md.
