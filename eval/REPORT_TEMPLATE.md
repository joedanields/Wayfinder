# Evaluation report

> **TEMPLATE, NOT A RESULT.** Every number below is `TBD` because no
> career-transition dataset has been chosen yet (see `data/README.md`). This file is
> the exact structure `python -m eval.run --config configs/eval.yaml` fills in, kept
> beside the harness so the shape of the argument can be reviewed before the data
> exists. `tests/test_eval_run.py` checks that these headings match the ones the
> report generator actually produces, so the template cannot drift.
>
> To produce the real thing: download O*NET and a career-transition dataset
> (`data/README.md`), then `make ingest` followed by `make eval`. The run writes this
> report plus `curves.csv`, `operating_points.csv`, `ranking.csv`, `provenance.csv`,
> `per_query.parquet` and both configs, so every number can be traced back.
>
> **The headline for the README** is the coverage-precision figure under the first
> correctness definition: one panel per thinness bucket, Wayfinder against all three
> baselines. The claim it has to support is "comparable on rich profiles, clearly
> better on thin ones". If the figure does not show that, the claim changes; the
> figure does not.

- run: TBD
- data: TBD (dataset not chosen; `data/README.md`)
- temporal cutoff: TBD
- correctness definitions, both always reported: `strict_title` (title-norm-v1),
  `occupation` (occupation-v1) (D-013)
- frozen resolver alias data: TBD
- thinning: simulated, levels [0, 1, 3, 5, 10], population common (D-014)
- methods: cosine_skills, dept_popularity, bm25_titles, wayfinder
- test cases before labelling: TBD people, TBD queries after thinning
- invalid recommendations dropped: TBD
- CIs: 95% percentile bootstrap over queries, 1000 resamples

## How to read this report

Every result appears twice, once per correctness definition. The two are independent of
the resolver under test (D-013). Coverage is a curve, not a number: each method is
swept over thresholds on its own score scale, and methods are compared at matched
coverage (D-015). precision@5 is computed among covered queries; its ceiling is 0.200
because there is one true next role per person. Operating points choose one threshold
per method on *all* queries and apply it to every bucket. The full curves are in
`curves.csv`.

## Correctness: strict title match (title-norm-v1)

- people: TBD, queries: TBD
- people dropped under this definition: no_truth_label: TBD, same_label_move: TBD
- truth reachable from training roles: TBD

### Coverage-precision curves

![coverage-precision curves, strict_title](curves_strict_title.svg)

### Operating points at matched overall coverage

#### Loosest threshold (maximum coverage)

| bucket (skills) | n | cosine_skills | dept_popularity | bm25_titles | wayfinder |
|---|---|---|---|---|---|
| all | TBD | TBD | TBD | TBD | TBD |
| 0 | TBD | TBD | TBD | TBD | TBD |
| 1 | TBD | TBD | TBD | TBD | TBD |
| 2-3 | TBD | TBD | TBD | TBD | TBD |
| 4-5 | TBD | TBD | TBD | TBD | TBD |
| 6-10 | TBD | TBD | TBD | TBD | TBD |
| 11-20 | TBD | TBD | TBD | TBD | TBD |
| 21+ | TBD | TBD | TBD | TBD | TBD |

#### Overall coverage ≥ 0.8

| bucket (skills) | n | cosine_skills | dept_popularity | bm25_titles | wayfinder |
|---|---|---|---|---|---|
| all | TBD | TBD | TBD | TBD | TBD |
| 0 | TBD | TBD | TBD | TBD | TBD |
| 1 | TBD | TBD | TBD | TBD | TBD |
| 2-3 | TBD | TBD | TBD | TBD | TBD |
| 4-5 | TBD | TBD | TBD | TBD | TBD |
| 6-10 | TBD | TBD | TBD | TBD | TBD |
| 11-20 | TBD | TBD | TBD | TBD | TBD |
| 21+ | TBD | TBD | TBD | TBD | TBD |

#### Overall coverage ≥ 0.5

| bucket (skills) | n | cosine_skills | dept_popularity | bm25_titles | wayfinder |
|---|---|---|---|---|---|
| all | TBD | TBD | TBD | TBD | TBD |
| 0 | TBD | TBD | TBD | TBD | TBD |
| 1 | TBD | TBD | TBD | TBD | TBD |
| 2-3 | TBD | TBD | TBD | TBD | TBD |
| 4-5 | TBD | TBD | TBD | TBD | TBD |
| 6-10 | TBD | TBD | TBD | TBD | TBD |
| 11-20 | TBD | TBD | TBD | TBD | TBD |
| 21+ | TBD | TBD | TBD | TBD | TBD |

#### Overall coverage ≥ 0.2

| bucket (skills) | n | cosine_skills | dept_popularity | bm25_titles | wayfinder |
|---|---|---|---|---|---|
| all | TBD | TBD | TBD | TBD | TBD |
| 0 | TBD | TBD | TBD | TBD | TBD |
| 1 | TBD | TBD | TBD | TBD | TBD |
| 2-3 | TBD | TBD | TBD | TBD | TBD |
| 4-5 | TBD | TBD | TBD | TBD | TBD |
| 6-10 | TBD | TBD | TBD | TBD | TBD |
| 11-20 | TBD | TBD | TBD | TBD | TBD |
| 21+ | TBD | TBD | TBD | TBD | TBD |

### Ranking quality at the loosest threshold

#### MRR

| bucket (skills) | n | cosine_skills | dept_popularity | bm25_titles | wayfinder |
|---|---|---|---|---|---|
| all | TBD | TBD | TBD | TBD | TBD |
| 0 | TBD | TBD | TBD | TBD | TBD |
| 1 | TBD | TBD | TBD | TBD | TBD |
| 2-3 | TBD | TBD | TBD | TBD | TBD |
| 4-5 | TBD | TBD | TBD | TBD | TBD |
| 6-10 | TBD | TBD | TBD | TBD | TBD |
| 11-20 | TBD | TBD | TBD | TBD | TBD |
| 21+ | TBD | TBD | TBD | TBD | TBD |

#### Recall@10

| bucket (skills) | n | cosine_skills | dept_popularity | bm25_titles | wayfinder |
|---|---|---|---|---|---|
| all | TBD | TBD | TBD | TBD | TBD |
| 0 | TBD | TBD | TBD | TBD | TBD |
| 1 | TBD | TBD | TBD | TBD | TBD |
| 2-3 | TBD | TBD | TBD | TBD | TBD |
| 4-5 | TBD | TBD | TBD | TBD | TBD |
| 6-10 | TBD | TBD | TBD | TBD | TBD |
| 11-20 | TBD | TBD | TBD | TBD | TBD |
| 21+ | TBD | TBD | TBD | TBD | TBD |

#### Recall@100 (retrieval ceiling)

No reranker can beat these numbers: a role retrieval never proposed cannot be
recommended.

| bucket (skills) | n | cosine_skills | dept_popularity | bm25_titles | wayfinder |
|---|---|---|---|---|---|
| all | TBD | TBD | TBD | TBD | TBD |
| 0 | TBD | TBD | TBD | TBD | TBD |
| 1 | TBD | TBD | TBD | TBD | TBD |
| 2-3 | TBD | TBD | TBD | TBD | TBD |
| 4-5 | TBD | TBD | TBD | TBD | TBD |
| 6-10 | TBD | TBD | TBD | TBD | TBD |
| 11-20 | TBD | TBD | TBD | TBD | TBD |
| 21+ | TBD | TBD | TBD | TBD | TBD |

### Retrieval provenance

Which retrieval strategy surfaced the role the person actually moved into. If one
strategy accounts for nearly everything, the other two are not earning their place
(D-026).

| method | strategy | hits | share of hits | share surfaced only by it |
|---|---|---|---|---|
| wayfinder | vector | TBD | TBD | TBD |
| wayfinder | transition | TBD | TBD | TBD |
| wayfinder | seniority | TBD | TBD | TBD |

## Correctness: occupation via frozen resolver (occupation-v1)

The same tables under the second definition. Expect fewer people here: a next title
the frozen resolver cannot place has no occupation-level truth, and same-occupation
moves (promotions) are dropped. Differences between the two definitions are
themselves a finding, not noise.

- people: TBD, queries: TBD
- people dropped under this definition: no_truth_label: TBD, same_label_move: TBD
- truth reachable from training roles: TBD

### Coverage-precision curves

![coverage-precision curves, occupation](curves_occupation.svg)

### Operating points at matched overall coverage

#### Loosest threshold (maximum coverage)

| bucket (skills) | n | cosine_skills | dept_popularity | bm25_titles | wayfinder |
|---|---|---|---|---|---|
| all | TBD | TBD | TBD | TBD | TBD |
| 0 | TBD | TBD | TBD | TBD | TBD |
| 1 | TBD | TBD | TBD | TBD | TBD |
| 2-3 | TBD | TBD | TBD | TBD | TBD |
| 4-5 | TBD | TBD | TBD | TBD | TBD |
| 6-10 | TBD | TBD | TBD | TBD | TBD |
| 11-20 | TBD | TBD | TBD | TBD | TBD |
| 21+ | TBD | TBD | TBD | TBD | TBD |

#### Overall coverage ≥ 0.8

| bucket (skills) | n | cosine_skills | dept_popularity | bm25_titles | wayfinder |
|---|---|---|---|---|---|
| all | TBD | TBD | TBD | TBD | TBD |
| 0 | TBD | TBD | TBD | TBD | TBD |
| 1 | TBD | TBD | TBD | TBD | TBD |
| 2-3 | TBD | TBD | TBD | TBD | TBD |
| 4-5 | TBD | TBD | TBD | TBD | TBD |
| 6-10 | TBD | TBD | TBD | TBD | TBD |
| 11-20 | TBD | TBD | TBD | TBD | TBD |
| 21+ | TBD | TBD | TBD | TBD | TBD |

#### Overall coverage ≥ 0.5

| bucket (skills) | n | cosine_skills | dept_popularity | bm25_titles | wayfinder |
|---|---|---|---|---|---|
| all | TBD | TBD | TBD | TBD | TBD |
| 0 | TBD | TBD | TBD | TBD | TBD |
| 1 | TBD | TBD | TBD | TBD | TBD |
| 2-3 | TBD | TBD | TBD | TBD | TBD |
| 4-5 | TBD | TBD | TBD | TBD | TBD |
| 6-10 | TBD | TBD | TBD | TBD | TBD |
| 11-20 | TBD | TBD | TBD | TBD | TBD |
| 21+ | TBD | TBD | TBD | TBD | TBD |

#### Overall coverage ≥ 0.2

| bucket (skills) | n | cosine_skills | dept_popularity | bm25_titles | wayfinder |
|---|---|---|---|---|---|
| all | TBD | TBD | TBD | TBD | TBD |
| 0 | TBD | TBD | TBD | TBD | TBD |
| 1 | TBD | TBD | TBD | TBD | TBD |
| 2-3 | TBD | TBD | TBD | TBD | TBD |
| 4-5 | TBD | TBD | TBD | TBD | TBD |
| 6-10 | TBD | TBD | TBD | TBD | TBD |
| 11-20 | TBD | TBD | TBD | TBD | TBD |
| 21+ | TBD | TBD | TBD | TBD | TBD |

### Ranking quality at the loosest threshold

#### MRR

| bucket (skills) | n | cosine_skills | dept_popularity | bm25_titles | wayfinder |
|---|---|---|---|---|---|
| all | TBD | TBD | TBD | TBD | TBD |
| 0 | TBD | TBD | TBD | TBD | TBD |
| 1 | TBD | TBD | TBD | TBD | TBD |
| 2-3 | TBD | TBD | TBD | TBD | TBD |
| 4-5 | TBD | TBD | TBD | TBD | TBD |
| 6-10 | TBD | TBD | TBD | TBD | TBD |
| 11-20 | TBD | TBD | TBD | TBD | TBD |
| 21+ | TBD | TBD | TBD | TBD | TBD |

#### Recall@10

| bucket (skills) | n | cosine_skills | dept_popularity | bm25_titles | wayfinder |
|---|---|---|---|---|---|
| all | TBD | TBD | TBD | TBD | TBD |
| 0 | TBD | TBD | TBD | TBD | TBD |
| 1 | TBD | TBD | TBD | TBD | TBD |
| 2-3 | TBD | TBD | TBD | TBD | TBD |
| 4-5 | TBD | TBD | TBD | TBD | TBD |
| 6-10 | TBD | TBD | TBD | TBD | TBD |
| 11-20 | TBD | TBD | TBD | TBD | TBD |
| 21+ | TBD | TBD | TBD | TBD | TBD |

#### Recall@100 (retrieval ceiling)

| bucket (skills) | n | cosine_skills | dept_popularity | bm25_titles | wayfinder |
|---|---|---|---|---|---|
| all | TBD | TBD | TBD | TBD | TBD |
| 0 | TBD | TBD | TBD | TBD | TBD |
| 1 | TBD | TBD | TBD | TBD | TBD |
| 2-3 | TBD | TBD | TBD | TBD | TBD |
| 4-5 | TBD | TBD | TBD | TBD | TBD |
| 6-10 | TBD | TBD | TBD | TBD | TBD |
| 11-20 | TBD | TBD | TBD | TBD | TBD |
| 21+ | TBD | TBD | TBD | TBD | TBD |

### Retrieval provenance

| method | strategy | hits | share of hits | share surfaced only by it |
|---|---|---|---|---|
| wayfinder | vector | TBD | TBD | TBD |
| wayfinder | transition | TBD | TBD | TBD |
| wayfinder | seniority | TBD | TBD | TBD |

## Caveats to read with these numbers

- **Ground truth is independent of the resolver under test, but not of its data**
  (D-013). The frozen resolver and Wayfinder read the same O*NET alias table, so an
  error in that table is shared by both and can still count as a hit.
- **Coverage is a curve, not a number** (D-015). Any single operating-point row quoted
  on its own re-creates the problem that curve exists to remove.
- **Profile skills are an undated snapshot** (D-017), usually scraped after the cutoff,
  so every skill-based method is optimistic by an unknown amount, most of all in the
  rich-profile buckets.
- **The evidence-tier weights are untuned placeholders** (D-020), as are the priors'
  domain balance (D-008) and the fusion constant (D-026), which is doing the ranking
  until a reranker exists.
- **Thinning is simulated by removing skills at random** (D-014), which assumes they go
  missing at random. Real sparse profiles are not like that.
- **The eval measures where movers go, not who moves** (D-012). People who never move,
  or move after the horizon, are not in it.
- **No baseline or model here is tuned** (D-016). A gap that comes from tuning effort
  is not a gap in method.
