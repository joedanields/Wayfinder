# Wayfinder

Recommending internal role moves for employees with sparse profiles.

## What this project is

Wayfinder recommends internal role moves to employees and generates the reskilling
path to get there. Most talent matching systems assume a rich document to read from.
Internal employees often have only a job title, a department, and a tenure.

The whole project hangs off one idea: **an employee's skill vector is assembled from
evidence of differing confidence, not read off a document.** Everything else serves
that. If a change makes the system work better on rich profiles but no better on thin
ones, it is not progress.

This is a portfolio project built to be defended in a technical interview. That means
the author must be able to justify every design decision from first principles. See
"Ownership boundary" below — it matters more here than in a normal codebase.

## Ownership boundary

Some decisions in this project are the author's to make, because he has to defend them
out loud to someone who will push back.

**Propose options and wait for a decision — do not pick silently:**

- Confidence weights for evidence tiers (explicit / title-inferred / graph-adjacent).
- Skill vocabulary granularity and how O*NET elements map to posting-level tools.
- What counts as a correct prediction in evaluation.
- Negative sampling strategy.
- Which baselines are fair comparisons.
- Any threshold that changes headline metrics.
- Interpretation of any result.

When one of these comes up, lay out the options with trade-offs and ask. A short
"here are three ways to do this, here's what each costs you" is the right response.

**Implement freely without asking:**

- Data loading, parsing, normalisation plumbing.
- FAISS / pgvector wiring, indexing, persistence.
- LightGBM training scaffolding and cross-validation harness.
- FastAPI routes, Pydantic schemas, Dockerfile.
- Tests, fixtures, type hints, refactors, error handling.
- The React demo page.
- Debugging, profiling, dependency management.

**Never:**

- Invent, estimate, or placeholder a metric. If a number is not measured, write
  `TBD` and say so. Fabricated numbers in this repo become fabricated numbers in an
  email to a company, which is the worst possible outcome.
- Commit anything under `data/`.
- Add a dependency that duplicates something already in the stack.

## Stack

Python 3.11+. `sentence-transformers` for embeddings, `faiss-cpu` or `pgvector` for
retrieval, `networkx` for graphs, `lightgbm` for reranking, `pandas` / `polars` for
data work, `fastapi` + `uvicorn` for serving, `pytest` for tests, `ruff` for lint and
format. Postgres for records. Docker to package.

Do not reach for Kubernetes, Airflow, MLflow, or a feature store. A clean Dockerfile
and a `make` target are enough at this scale, and an overreaching deploy story that
half-works reads worse than a tight one that does.

## Layout

```
src/wayfinder/
  ingest/      raw source loading (O*NET, postings, transitions)
  ontology/    skill normalisation, canonical ids, alias resolution
  priors/      P(skill | title) estimation
  graph/       skill co-occurrence graph, role transition graph
  profile/     evidence-tiered enrichment -> skill vector + evidence score
  retrieval/   candidate generation (vector + graph + heuristic union)
  rerank/      learned ranking model and features
  paths/       gap analysis and reskilling step ordering
  audit/       fairness checks, parity measurement
  api/         FastAPI service
eval/          evaluation harness, baselines, reports
tests/
data/          gitignored; see data/README.md for what to download
notebooks/     exploration only, nothing imported from here
NOTES.md       decision log — every non-obvious choice and why
```

## Data

Nothing in `data/` is committed. `data/README.md` records what to download and from
where.

- **O*NET** (onetcenter.org, text distribution) — canonical occupations, skill and
  knowledge ratings, alternate titles. The alternate titles file is load-bearing: it
  is how messy real-world titles map onto canonical occupations.
- **Job postings** — title plus description text, tens of thousands of rows. Used to
  estimate `P(skill | title)`. Volume matters more than cleanliness.
- **Career transitions** — public career histories, used both to build the transition
  graph and as evaluation ground truth. These must be split by time, not randomly.

There is no real employee data and there never will be. The README says so plainly.
Internal profiles are simulated by taking public profiles and deliberately thinning
them, which is also how cold-start performance gets measured.

## Evaluation contract

The evaluation harness is the spine of the project, not an afterthought. It exists
from phase 2 onward and every later change is judged against it.

- **Setup:** temporal holdout. Cut a career history at time T, predict the next role,
  check whether the actual next role appears in the top K. Never train on anything
  after T.
- **Metrics:** precision@5, recall@10, MRR, and coverage — the fraction of people who
  receive any recommendation above the confidence threshold.
- **Baselines, all three, always reported:** cosine similarity over raw skill strings;
  same-department popularity; BM25 over title text.
- **The headline result:** bucket people by profile thinness (number of recorded
  skills), then plot precision and coverage per bucket, Wayfinder against all three
  baselines. Comparable on rich profiles and clearly better on thin ones is the
  expected shape. That single chart is the argument of the whole project and belongs
  at the top of the README.

Coverage is the honest metric. A recommender that only works for people with rich
profiles is the exact failure this system exists to avoid.

## Phases

Ship something demonstrable at the end of each.

1. **Data and priors.** Ingestion, skill normalisation, title priors. Done when
   typing a job title returns a skill distribution that makes a human who knows that
   job nod. Sanity-check on deliberately awkward titles like "Associate, Strategy"
   or "Member of Technical Staff".
2. **Retrieval and evaluation.** Candidate generation plus the full harness with all
   three baselines. Do not skip ahead past this — it is the phase that produces the
   first quotable number.
3. **Reranking and paths.** Learned reranker over transition data, gap analysis,
   ordered reskilling steps.
4. **Audit, API, demo.** Fairness checks, FastAPI service, minimal UI, README with
   the headline chart.

## Conventions

- `ruff` for lint and format; type hints on anything crossing a module boundary.
- Pure functions in the core pipeline. I/O at the edges.
- Every module that produces a model artefact writes it to `artifacts/` with the
  config that produced it alongside. Results must be reproducible from a config.
- Tests for the skill normalisation and evidence-weighting logic specifically. Those
  are where silent wrongness hides.
- Conventional commits.
- Append to `NOTES.md` whenever a decision is made that a stranger would question.

## Working rhythm

Preferred interaction: the author decides the approach, Claude implements it, then
Claude argues against the design. "Here is my confidence weighting — what breaks it?"
is a more useful exchange than "build me a recommender."

When a result is surprising, do not jump to the fix. Enumerate what could cause it and
let the author work out which cause it is. Understanding why precision collapsed on a
bucket is worth more to this project than a patch that makes the number go up.
