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

### 2026-09-11 — IR string columns are `object` + `None`, on pandas 2 or 3

uv resolves pandas 3, which infers its own string dtype (`str`, NaN for missing) for
new columns and for parquet reads. The IR contract is plain `object` columns with
`None` for missing, enforced at the two boundaries: the end of `build_ir` and
`read_ir`. The alternative was pinning `pandas<3`. That was rejected because the pin
would have to be lifted eventually, and the boundary normalisation costs one function.

### 2026-09-11 — `data/README.md` is not committed

CLAUDE.md asks for it and also says to never commit anything under `data/`. The
"never" rule was followed literally. Open question for the author in DECISIONS.md.

### 2026-09-11 — `src/wayfinder/text/` is added to the CLAUDE.md layout

String normalisation and BM25 are used by the ontology (title resolution), the priors,
and the eval baselines (BM25 over titles). Putting them in `ontology/` would make eval
import ontology internals just to get a tokenizer. `text/` holds only the
string-level primitives. Skill-specific normalisation (canonical ids, alias tiers)
stays in `ontology/`.

### 2026-09-11 — BM25 is hand-written, not `rank_bm25`

It is about thirty lines and is Lucene's formula with non-negative idf. The title
resolver and the eval baseline must share one implementation. It is also a formula
worth being able to derive on a whiteboard, and a dependency would hide it.

### 2026-09-11 — Canonical skill ids

`el:<O*NET element id>`, `cm:<UNSPSC commodity code>`, and
`tx:<normalised example, spaces as hyphens>`. They are readable in logs, stable
across rebuilds, and derived from source identifiers rather than assigned sequentially,
so an id means the same thing in every artefact. The cost: renaming an example in a
new O*NET release changes its id.

### 2026-09-11 — Normalisation rules

`text/normalize.py` applies NFKC, casefolding, `&` → "and", and then turns every
character except word characters, `+`, `#`, and `.` before a word character into a
space. So `C++`, `C#`, `.NET` and `Node.js` survive, `Sr.` becomes `sr`, and `UI/UX`
becomes `ui ux`. Tests pin the cases that would silently merge distinct skills
(`C` / `C++` / `C#`, `R`).

Title normalisation adds a deliberately short abbreviation map (`sr`, `mgr`, `vp`,
`hr`, ...). It leaves out anything with two readings (`eng`, `dev`, `tech`, `admin`,
`it`). Seniority stripping ignores `senior`, `lead`, `principal`, `ii` and the like,
but not `staff`, `associate`, `chief` or `head`, because O*NET uses those inside
occupation names. Plural folding (`developers` → `developer`) is used only in the
fuzzy stage. Exact matching never stems.

### 2026-09-11 — Skill aliases: exact only, three tiers, no fuzzy matching

A raw skill string resolves only if its normalised form equals an alias. The tiers
are curated > canonical O*NET names > derived (acronym form, long form without the
acronym, vendor prefix stripped). A derived alias never overrides another node's real
name: "Oracle Java" does not steal "Java". There is no fuzzy skill matching, because a
wrong skill match is invisible inside a vector while an unresolved string can be
counted. Embedding-based skill matching may come later, with its own threshold.

A string that names several nodes in the winning tier ("Mathematics" is both a skill
and a knowledge element) splits its weight evenly. The curated alias file is the
intended way to resolve such cases.

### 2026-09-11 — The harness, not the method, owns the shared post-processing

Methods return raw ranked labels. `eval/metrics.py::shown` then drops the current
role, applies the score threshold, de-duplicates and truncates, identically for every
method. A method could otherwise gain or lose points through its own filtering.
Methods are asked for `k_max + 1`, so that removing the current role still leaves
`k_max`. Ground truth lives on `EvalCase`, never on `Query`, so a method cannot read
it. The class is `EvalCase`, not `TestCase`, because pytest would try to collect a
`Test*` class.

### 2026-09-11 — A synthetic career world for the smoke run

`eval/synthetic.py` generates careers from hand-written role and move tables, using
titles that resolve against the O*NET fixture. It exists only so the whole harness
(occupation labels, department proxy, split, thinning, all baselines, report) can be
run before any real data exists. Reports from it carry a "SYNTHETIC DATA: NOT A RESULT"
banner. The end-to-end tests assert only structure, never values. One structural fact
is asserted: the skill-cosine baseline covers nobody at 0 skills. It also reproduces
the skill-snapshot leak (D-017) on purpose.

### 2026-09-11 — Methods recommend roles; the harness owns the label spaces

A recommendation is a role id: a frozen-normalised title that existed before the
cutoff. Scoring maps roles into each correctness definition's label space (D-013).
One recommendation list per method can therefore be scored under both definitions,
and no method gets to choose the space it is judged in. Before scoring, lists are put
in a canonical order (score descending, then role id), so no method's internal
tie-breaking can matter. Ids outside the training catalogue are dropped and counted
under `invalid_recommendations` in the report header. `eval/labels.py` was removed;
its live-resolver labelling is exactly what D-013 ruled out.

### 2026-09-11 — The coverage curve is computed from three numbers per query

Scores are sorted, so thresholding a list at τ always leaves a prefix. Storing
`top_score`, `hit_rank` and `hit_score` per query is therefore enough to evaluate
coverage and precision at any τ exactly, without re-ranking. `per_query.parquet` holds
exactly those, so any threshold can be recomputed later from the saved run.

### 2026-09-11 — Curves are drawn as hand-written SVG

matplotlib is not in the CLAUDE.md stack, and a line plot is about eighty lines of
SVG. The figure uses the Okabe-Ito palette and an explicit white background, so it
renders the same in dark viewers. Phase 4's headline chart can be built from
`curves.csv` and `operating_points.csv` with any tool.

### 2026-09-11 — `eval.run` prints UTF-8

The report contains ≥, · and —, which the default Windows console code page cannot
encode. `main()` reconfigures stdout to UTF-8 with replacement. The files on disk are
always UTF-8.

### 2026-09-11 — Every Makefile target goes through `uv run`

`uv run` resolves `.venv` the same way on Windows (`.venv/Scripts`) and POSIX
(`.venv/bin`), so the Makefile needs no platform branches and no activation step.
`CONFIG` and `EVAL_CONFIG` can be overridden per call (`make ingest
CONFIG=configs/smoke.yaml`). GNU make was not installed on the machine this was
written on, so each recipe was verified by running its exact command directly; the
recipe lines themselves were checked for tab indentation.

### 2026-09-11 — The title prior is computed on the fly; `build-prior` freezes it

Building the prior from the cached IR takes a few seconds, so `wayfinder prior` just
rebuilds it from config. `wayfinder build-prior` writes the artefact to
`artifacts/priors/<config digest>/`: profiles, idf, ontology, the full config, and the
hashes of the O*NET files it came from. So a quoted distribution can always be traced
back to the exact config and data that produced it.

### 2026-09-12 — Graphs use networkx, but persist as parquet

networkx is the CLAUDE.md stack's graph library, so it is what holds the graphs in
memory. Artefacts are written as `nodes.parquet` + `edges.parquet` + `graph.json`
rather than pickled graphs: portable, inspectable with pandas, and not tied to a
networkx version. `graph.json` carries the config, provenance and counts.

### 2026-09-12 — Co-occurrence by blocked dense matrix products, not scipy.sparse

scipy is not in the stack, and the occupation-by-skill matrix is small (about 900 x
10k, or 36 MB dense). Co-occurrence is computed as blocked matrix products, sized so
the pair matrix stays a few million cells whatever the vocabulary. That keeps memory
bounded without a new dependency.

### 2026-09-12 — Hierarchy links are not edges in the skill graph

The example -> commodity links already act when the granularity strategy projects
evidence (D-001, D-003). Adding them as graph edges would let the same relation
contribute twice: once through the projection and once through graph-adjacent
evidence.

### 2026-09-12 — The transition graph enforces its own cutoff

`TransitionGraph.build` raises if handed a move starting at or after the cutoff,
rather than trusting the caller to filter. The graph feeds a recommender, so a leak
here would reach every metric, and the guard costs one comparison.

### 2026-09-12 — The profile keeps provenance, not just numbers

Every skill in a vector records what each tier contributed, so a recommendation can be
traced back to "you wrote this down", "your title implies it", or "it travels with
something you have". Someone told to change jobs deserves that much. It is also how the
tier weights (D-020) can be argued about at all: the arithmetic is visible in
`wayfinder profile` output.

### 2026-09-12 — The skill graph is optional in the profile builder

Passing no graph simply empties the graph-adjacent tier, so the D-022 ablation is a
constructor argument rather than a separate code path. Setting that tier's weight to 0
does the same thing.

### 2026-09-12 — Role similarity uses an inverted index, not FAISS

The stack lists faiss-cpu, but the catalogue is a few thousand roles over a sparse
skill vocabulary, and a person's vector touches a few hundred skills. An inverted index
(skill -> roles) with precomputed norms answers that exactly, with no index to build,
no extra dependency and no approximation. FAISS earns its place when role vectors
become dense embeddings; the `similar()` method is the seam where it would go.

### 2026-09-12 — Retrieval takes the role id, not just the title

`generate()` accepts the current role id (which the harness already has) and falls back
to normalising the title. Role ids are frozen-normalised titles produced by the
harness, and Wayfinder's own normaliser is a copy of that frozen one today. Passing the
id avoids depending on those two staying identical.

### 2026-09-12 — The Wayfinder adapter is the only harness module that imports the model

`eval/methods/wayfinder_v0.py` wraps profile building and retrieval behind the
`Recommender` protocol. Everything else in the harness, ground truth included, stays
independent of the system under test (D-013), and `tests/test_truth.py` enforces it.
`eval/retrieval_strategies.py` holds the strategy *names* so the report and its tests
can refer to them without importing model code.

The adapter keeps to Wayfinder's own candidate budget rather than the larger number
the harness asks for: retrieval's recall ceiling should be the model's decision
(D-026), and the harness truncates again after mapping roles into label space.

### 2026-09-12 — The report template is pinned to the generator

`eval/REPORT_TEMPLATE.md` is the exact structure a real run fills in, with every number
TBD. A test compares its headings against a freshly generated report, so the two cannot
drift: change the report and the template fails until it is updated. The generated
report also carries its own caveats section, so a number cannot travel without the
warnings attached to it.
