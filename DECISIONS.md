# DECISIONS

Decisions that CLAUDE.md reserves for the author. Each one is implemented as a config
parameter. The current value is a **provisional default picked by Claude while the author
was away**. None of them is settled until the author signs it off.

Each entry has the same shape:

- **Config key**: where to change it.
- **Default**: what the code does today.
- **Options**: what each one buys and what it costs.
- **Why this default**: the argument for the provisional pick.
- **What breaks it**: the strongest case against the default, which is also the question
  an interviewer is most likely to ask.

Status values: `OPEN` (provisional default, needs the author), `DECIDED` (author signed
off, with date), `SUPERSEDED`.

## Index

| ID | Decision | Config key | Default | Status |
|---|---|---|---|---|
| D-001 | Skill vocabulary granularity | `ontology.granularity` | `two_level` | OPEN (default set by author's instruction; rationale needs sign-off) |
| D-002 | Which O*NET domains form the skill vocabulary | `ontology.domains` | skills, knowledge, technology, tools | OPEN |
| D-003 | How much a specific tool credits its commodity | `ontology.parent_propagation` | `1.0` | OPEN |
| D-004 | Tools O*NET lists under more than one commodity | `ontology.commodity_conflict` | `mode` | OPEN |
| D-005 | Splitting P(occupation \| title) for ambiguous titles | `titles.ambiguous` | `uniform` | OPEN |
| D-006 | Fuzzy title-matching thresholds | `titles.fuzzy_*` | top_n 3, cutoff 0.8, coverage 0.5 | OPEN |
| D-007 | How an O*NET rating becomes a skill weight | `priors.rating_weight`, `priors.drop_suppressed` | `importance`, drop suppressed | OPEN |
| D-008 | Balancing rated elements against listed tools | `priors.domain_weights`, `priors.domain_balance` | all 1.0, `none` | OPEN (**most likely to fail the phase-1 sanity check**) |
| D-009 | Combining several nodes that land on one skill | `priors.aggregation` | `max` | OPEN |
| D-010 | Frequency vs distinctiveness in the title prior | `priors.weighting` | `tfidf` | OPEN (default set by author's instruction; rationale needs sign-off) |
| D-011 | Source of P(skill \| title) | `priors.source` | `onet` | OPEN (blocked on postings data) |
| D-012 | Temporal cutoff and test window | `split.*` | 0.8 quantile of move dates, 730-day horizon, all moves | OPEN |
| D-013 | What counts as a correct prediction | `truth.drop_same_label_moves`, `truth.occupation_ambiguous` | both definitions always (strict title + frozen-resolver occupation); drop same-label moves; ambiguous = accept any | PARTLY DECIDED (independence and both definitions: author, 2026-09-11; sub-decisions open) |
| D-014 | Profile thinning protocol and buckets | `thinning.*` | simulated, nested, levels 0/1/3/5/10, common population | OPEN |
| D-015 | Coverage as a curve, and how it is sampled | `metrics.curve_points`, `metrics.coverage_targets` | 21 per-method quantile thresholds; operating points at overall coverage 0.8/0.5/0.2, chosen globally | PARTLY DECIDED (curve not point: author, 2026-09-11; sampling and summary open) |
| D-016 | Baseline fairness details | `baselines.department_source`, `baselines.popularity_fallback` | `auto`, `none` | OPEN |
| D-017 | Skill-snapshot leakage | none (needs a mitigation decision) | accepted and documented | OPEN |
| D-018 | Skill co-occurrence weighting and pruning | `graph.skill.*` | `npmi`, support >= 2, top 20 per skill | OPEN |
| D-019 | Transition graph node granularity | `graph.transition.node`, `graph.transition.min_count` | `occupation`, keep every observed move | OPEN |
| D-020 | **Confidence weights for the evidence tiers** | `profile.tiers.*` | explicit 1.0, title-inferred 0.5, graph-adjacent 0.25 | OPEN (**CLAUDE.md names this as yours; untuned placeholders**) |
| D-021 | How a title's resolution method discounts its evidence | `profile.title_method_confidence`, `profile.title_weighting` | exact/stripped 1.0, fuzzy 0.5; frequency weighting | OPEN |
| D-022 | Graph-adjacent spreading | `profile.graph_seed_tiers`, `profile.graph_top_k` | seed from explicit only, 10 neighbours, one hop | OPEN |
| D-023 | Aggregating within a tier and combining across tiers | `profile.within_tier`, `profile.combine` | `max`, `noisy_or` | OPEN |
| D-024 | What the evidence score means | `profile.evidence_score` | `mean_confidence` | OPEN |
| D-025 | Seniority ladder and adjacent rungs | `retrieval.seniority_step`, `retrieval.seniority_down_weight` | one rung, down-weighted 0.5 | OPEN |
| D-026 | Candidate budget and strategy fusion | `retrieval.max_candidates`, `retrieval.fusion` | 100 candidates, reciprocal rank fusion | OPEN (**RRF is ranking results until the reranker lands**) |

Not yet arisen (see the end of this file): negative sampling and interpretation of
results.

---

## D-001 — Skill vocabulary granularity

- **Status:** OPEN. You asked for `two_level` as the default. The rationale below is
  Claude's and needs your sign-off.
- **Config key:** `ontology.granularity`
- **Default:** `two_level`
- **Code:** `src/wayfinder/ontology/granularity.py`, with all three behind
  `GranularityStrategy`.

**The question.** O*NET rates about 35 skills and 33 knowledge areas for every
occupation. These are abstract: "Programming". It also lists thousands of specific
technologies and tools, such as "Python" and "Microsoft Excel", grouped under UNSPSC
commodities like "Object or component oriented development software". Postings and
profiles talk at the specific level. Which of these is a "skill" in the vector?

| Option | What it buys | What it costs |
|---|---|---|
| `coarse`: elements + commodities; tools collapse into their commodity | Small, dense vocabulary (low hundreds). Thin profiles overlap easily. Robust to tool-name noise. | Python and Java become the same skill. Can't tell "knows Salesforce" from "knows HubSpot". Reskilling paths can only say "learn an OO language". |
| `fine`: every element, commodity and example, flat | Maximum resolution. Paths can name the exact tool. | Vocabulary in the thousands and very sparse. Related tools share nothing, so a Java developer and a Python developer look unrelated. Worst on thin profiles, which are the population this project exists for. |
| `two_level`: both, with example → commodity links | An exact tool match scores on the tool itself. A near miss still scores through the shared parent. Paths can name tools. The vector can be read at either level. | The same evidence appears at two levels of one vector (see D-003). More to explain. A parent node shared by many tools is present in many vectors, which inflates similarity unless it is re-weighted; TF-IDF in the priors damps this. |

**Why this default.** The project's thesis is that sparse evidence has to be spread
to related skills. `two_level` is the only option in which a single piece of specific
evidence ("Python") gives partial credit to its neighbours without erasing what made it
specific. `coarse` would make thin profiles look good by making everyone look alike.
`fine` would make them look bad by making related people look unrelated.

**What breaks it.**

1. The hierarchy is only as good as UNSPSC, which is a procurement taxonomy, not a
   skills taxonomy. A commodity shared by hundreds of tools carries little
   information, and its grouping rules follow purchasing categories rather than skill
   transfer.
2. Elements have no children. "Programming" (an element) and "Python" (an example)
   are never linked, so evidence for Python never reaches Programming. Linking them
   needs co-occurrence data (the graph module, phase 2) or a hand-written map, which
   is an open question in its own right.
3. Any similarity over a mixed-level vector implicitly weights each level by how many
   dimensions it has.
4. If granularity ends up chosen by eval score, it becomes a tuned hyperparameter and
   has to be selected on a validation split, never on the test split.
5. **Examples named the same as their commodity.** This was observed on the fixture:
   the tool "Stethoscopes" sits under the commodity "Stethoscopes", and "Personal
   computers" likewise. Tools Used examples in real O*NET are often generic in exactly
   this way. Under `two_level`, the same evidence is credited twice under the same
   name. That doubles its weight in any similarity, and it shows up as duplicate lines
   in `wayfinder prior` output. A proposed fix, *not implemented* because it changes
   the vocabulary: collapse an example into its commodity when their normalised names
   match. How often this happens in the real release is **TBD**.

---

## D-002 — Which O*NET domains form the skill vocabulary

- **Status:** OPEN
- **Config key:** `ontology.domains`
- **Default:** `[skills, knowledge, technology, tools]`

| Option | What it buys | What it costs |
|---|---|---|
| add `abilities` (e.g. "Oral Comprehension", "Near Vision", "Stamina") | Covers physical and cognitive requirements; useful for audit-style checks. | Mostly innate capacities, not reskillable, so no path can close the gap. Near-universal across occupations, so they inflate similarity between everyone. |
| add `work_activities` (e.g. "Analyzing Data or Information") | Probably the closest bridge to posting language ("responsible for analysing..."). | Describes the job rather than the worker. Highly occupation-discriminative, so the matcher risks becoming an occupation classifier. |
| drop `knowledge` | Knowledge areas (Medicine, Law) are closer to domains than skills. | For thin profiles they are what separates a nurse from a paralegal. |
| drop `tools` | Tools Used is mostly physical equipment (stethoscopes, forklifts), which is noise for office moves. | Loses the main signal for blue-collar and clinical moves. |

**Why this default.** Skills and knowledge are what O*NET presents as learnable, and
technology and tools are the vocabulary postings use. Abilities are not learnable, and
work activities describe the job rather than the worker.

**What breaks it.** Mixed scales. Rated elements carry a continuous importance for
*every* occupation. Tools are binary presence, and a technical occupation can list
dozens of them. Unless the priors balance domains, tech-heavy occupations are
dominated by tools and non-tech occupations by rated elements. See D-008.

---

## D-003 — How much a specific tool credits its commodity

- **Status:** OPEN
- **Config key:** `ontology.parent_propagation` (only matters for `two_level`)
- **Default:** `1.0`

**The question.** In `two_level`, evidence for "Python" at weight *w* also credits its
commodity at *w × p*. What should *p* be?

| Option | What it buys | What it costs |
|---|---|---|
| `1.0` | Follows is-a logic: knowing Python *is* knowing an OO development tool, so no evidence is lost. | Every tool puts equal mass on itself and on a parent it shares with many siblings. Two people with *different* OO languages share a full-weight dimension. |
| ~`0.5` | Hedges against double counting, and parents count for less in similarity. | Invents uncertainty in a direction where the relation is logically certain. |
| `0.0` | Degenerates to `fine`. A useful ablation. | Throws away the reason for having the hierarchy. |

**Why this default.** Child to parent is entailment, not correlation, so discounting
it would add uncertainty that does not exist in that direction. The uncertain
direction is parent to child (evidence for "some OO language" does not imply Python),
and it is deliberately not implemented.

**What breaks it.** Accumulation. Someone who lists five OO languages gets 5× mass on
the parent unless the profile module caps aggregation. Sum versus max is a
profile-module decision that has not been made yet. Also, whether sharing a parent
*should* make two people look similar depends on the question being asked. "Could they
move into a Java role?" is plausibly yes. "Do they have the same stack?" is no.

Note that this is a structural weight, *not* one of the evidence-tier confidence
weights (explicit / title-inferred / graph-adjacent). Those belong to the profile
module and have not been implemented.

---

## D-004 — Tools O*NET lists under more than one commodity

- **Status:** OPEN
- **Config key:** `ontology.commodity_conflict`
- **Default:** `mode`

**The question.** The same example can sit under different commodities for different
occupations. In the fixture, SAS is under "Analytical or scientific software" for two
occupations and "Business intelligence and data analysis software" for one.

| Option | What it buys | What it costs |
|---|---|---|
| `mode` | One parent per tool: the commodity used by the most occupations, ties going to the lowest code. Simple to explain, and paths have one parent. | Loses the minority reading. |
| `split` | Links to every parent with weight 1/k, so every reading is kept and total mass is conserved. | Parent credit is diluted, and multi-parent tools complicate path explanations. |

**Why this default.** Simplicity, until the size of the problem is known. How common
conflicts are in the real release is **TBD**. After `make ingest`, check the
`examples_with_several_commodities` count in the catalogue stats (it is written to
`ontology.json` by `SkillOntology.save`). A handful means `mode` is harmless. Hundreds
means revisit.

**What breaks it.** Tools whose category genuinely depends on who uses them. `mode`
gives the minority occupation's tool the majority's parent.

---

## D-005 — Splitting P(occupation | title) for ambiguous titles

- **Status:** OPEN
- **Config key:** `titles.ambiguous`
- **Default:** `uniform`

**The question.** "Analyst" is an alternate title for several occupations. How should
P(occupation | "Analyst") be split?

| Option | What it buys | What it costs |
|---|---|---|
| `uniform` | 1/k to each matched occupation. Claims nothing the alias table cannot support. | Ignores base rates. |
| `alias_count` | Weights by how many alias rows (canonical, alternate, short, reported) link the title to each occupation. | A weak signal. Row counts reflect O*NET's collection process, not labour-market frequency. |
| employment-weighted (not implemented) | Weights by how many people hold each occupation (e.g. BLS employment counts). The closest to the true posterior. | Needs another data source. |
| postings-weighted (not implemented) | Estimates P(occupation \| title) from postings whose titles resolve unambiguously. | Needs postings, and risks circularity with the title prior. |

**Why this default.** Given only the O*NET alias table, uniform is the maximum-entropy
choice. Every alternative encodes a prior the current data cannot justify.

**What breaks it.** Uniform flattens exactly the vague titles that thin profiles tend
to have. "Analyst" is far more often a business or financial analyst than an
operations-research analyst, but uniform gives them equal mass, so the title prior for
such titles is diffuse.

---

## D-006 — Fuzzy title-matching thresholds

- **Status:** OPEN
- **Config keys:** `titles.fuzzy` (on), `titles.fuzzy_min_coverage` (0.5),
  `titles.fuzzy_relative_cutoff` (0.8), `titles.fuzzy_top_n` (3)

**Mechanism.** When a title has no exact or seniority-stripped alias, BM25 runs over
all aliases. The match is accepted only if the best alias covers at least
`fuzzy_min_coverage` of the query's idf mass; an unknown word counts at maximum idf,
so an unexplained word counts heavily against the match. Occupations scoring within
`fuzzy_relative_cutoff` × the best score are kept, up to `fuzzy_top_n`, weighted in
proportion to score.

| Option | What it buys | What it costs |
|---|---|---|
| stricter (coverage ≥ 0.7, top_n 1) | Fewer wrong occupations. | More titles resolve to nothing, so coverage drops. |
| looser (coverage 0.3, cutoff 0.5, top_n 5) | More titles get a prior. | Each prior is vaguer and more often wrong. |
| `fuzzy: false` | Honest: exact matches only. | Loses titles like "Associate, Strategy". |
| embedding similarity (not implemented) | Could map "Member of Technical Staff" to Software Developers, which lexical matching cannot. | A model download, plus a new threshold to choose. |

**Why these defaults.** They are round numbers, not tuned values. Coverage 0.5 means
"the matched alias explains at least half of what the title says". A cutoff of 0.8
keeps near-ties, and top_n 3 bounds the spread.

**What breaks it.** These thresholds directly move coverage, which is a headline
metric, so they must be tuned on a validation split. BM25 over 2–4 token strings is
noisy: one shared rare word ("Brand") can dominate. On the fixture, "Member of
Technical Staff" resolves to nothing; on the real alias table it might not. Check once
the data is present.

---

## D-007 — How an O*NET rating becomes a skill weight

- **Status:** OPEN
- **Config keys:** `priors.rating_weight` (`importance`), `priors.binary_threshold`
  (3.0, only used by `binary`), `priors.drop_suppressed` (true)
- **Code:** `priors/profiles.py::element_weights`

| Option | What it buys | What it costs |
|---|---|---|
| `importance`: (IM − 1) / 4 | Uses the scale O*NET collects for "how important is this to the job". Continuous, so ranks survive. | Ignores level: a skill needed at basic level scores the same as one needed at expert level. |
| `importance_x_level`: the above × LV / 7 | Separates "uses some maths" from "does maths for a living", which gap analysis will need. | Multiplies two noisy estimates. Level anchors differ per element, so LV / 7 is not comparable across elements. |
| `binary`: IM ≥ threshold | Matches how people read O*NET ("important or not") and makes TF-IDF textbook TF-IDF. | Discards ranking information and adds a magic number that moves results. |

Two sub-rules. A rating O*NET flags "Recommend Suppress" (low-precision estimate) is
dropped, but only if the flagged scale is one the weight uses. A level marked "Not
Relevant" forces the weight to 0. That second rule is not a choice: it is what O*NET
says.

**Why this default.** Importance is the one scale that answers the prior's question:
does this job involve the skill? Level matters more for gap analysis (phase 3), where
it can be added without touching the prior.

**What breaks it.** Every occupation has a rating for every element, so importance
gives every element a non-zero weight almost everywhere. The prior is never sparse on
elements, and all the discrimination between them comes from IDF. Under `frequency`
weighting, generic elements (Active Listening, Speaking) sit near the top of every
title.

---

## D-008 — Balancing rated elements against listed tools

- **Status:** OPEN. **This is the most likely thing to fail the phase-1 "would a
  human nod?" check.**
- **Config keys:** `priors.domain_weights` (`{}`, so every domain is 1.0),
  `priors.domain_balance` (`none`)

**The question.** Rated elements get a continuous weight on every element. Listed
technologies and tools get presence 1.0, and technical occupations list many of them.
What common scale should they share?

| Option | What it buys | What it costs |
|---|---|---|
| `none`, all weights 1.0 (default) | Imposes no structure. | A listed tool counts as much as a maximally important skill, so tool-rich occupations are dominated by tools. |
| `domain_weights`, e.g. `{technology: 0.5}` | One knob per domain; easy to explain. | Magic numbers, and the effect still scales with list length. |
| `equal_mass`: each domain sums to 1 within an occupation | List length stops mattering, and each domain contributes the same total. | A single listed tool gets as much mass as all of an occupation's rated skills together. |

**Observed on the fixture.** Synthetic values, so this shows the mechanism, not a
result. Reproduce with `wayfinder prior "<title>"` against `tests/fixtures/onet`.

- `tfidf` + `none`: the top 8 for "Software Engineer" is entirely tools and tool
  commodities, all tied at share 0.051. Programming is not in it.
- `frequency` + `none`: every listed tool ties at tf 1.0, so the top of every title is
  its tool list. "Registered Nurse" opens with Stethoscopes, Personal computers, word
  processing software, spreadsheet software, and so on.
- `tfidf` + `equal_mass`: Computers and Electronics, Mathematics and Programming enter
  the Software Engineer top 5. But "Personal computers" takes the top two slots
  (0.097 each: once as the example, once as its same-named commodity). That fixture
  occupation lists only one physical tool, so the tools domain's whole unit of mass
  lands on it.

**Why this default.** `none` is the only option that adds no number nobody can
justify yet. The first real-data sanity check should decide this, not a guess made
while you were away. Real O*NET lists far more technology per technical occupation
than the fixture does, so expect the tool dominance to be *stronger* on real data.

**What breaks it.** See the observations above. A likely fix, if you want one: weight
tools per occupation by 1 / (number listed), or cap the technology and tools domains'
share. Either is a new decision.

---

## D-009 — Combining several nodes that land on one skill

- **Status:** OPEN
- **Config key:** `priors.aggregation`
- **Default:** `max`

**The question.** Four OO languages all credit the OO-development commodity (under
`two_level` or `coarse`). What is that commodity's tf: max or sum?

| Option | What it buys | What it costs |
|---|---|---|
| `max` | tf stays in [0, 1], comparable with rated elements. | Knowing four OO languages equals knowing one, at the parent level. |
| `sum` | Encodes breadth: an occupation listing 20 tools under one commodity leans on it hard. | Unbounded. Commodities with long lists swamp everything, and list length reflects O*NET's cataloguing effort as much as the job. |

**Why this default.** It keeps scales comparable, which D-008 already strains.

**What breaks it.** Breadth is real signal: a data engineer uses many databases, and
`max` erases that. The same question comes back in the profile module for
person-level evidence (several explicit skills under one parent), where it matters
more. It should be decided once, for both places.

---

## D-010 — Frequency vs distinctiveness in the title prior

- **Status:** OPEN. You asked for `tfidf` as the default. The rationale below is
  Claude's and needs sign-off.
- **Config key:** `priors.weighting`
- **Default:** `tfidf`
- **Formula:** idf(s) = ln((1 + N) / (1 + df(s))) + 1, where df is *soft*:
  Σ_occ min(tf, 1). Hard presence would give every rated element df = N, and so the
  same idf. The `+ 1` keeps ubiquitous skills in the distribution at a lower weight
  instead of deleting them.

| Option | What it buys | What it costs |
|---|---|---|
| `frequency` | Literally P(skill \| title): what the person probably has. | Every title's top is the same generic skills and ubiquitous tools. True, but it can't tell roles apart. |
| `tfidf` | The top skills are the ones that make the occupation itself, which is what matching and retrieval need. | No longer a probability of having the skill. Generic skills the person almost surely has are pushed down. |

**Why this default.** For retrieval, a prior that says every role needs "Reading
Comprehension" and "Microsoft Excel" carries no information.

**What breaks it.**

1. **The prior has two consumers with opposite needs.** Retrieval wants
   distinctiveness. Profile enrichment and gap analysis want probability. Feed a
   TF-IDF prior into the profile as "title-inferred evidence", and the person's
   vector understates generic skills. Gap analysis will then report "Active
   Listening" as a gap for someone who obviously has it. Claude's recommendation:
   keep the enrichment evidence as frequency (tf), and apply idf only at matching
   time. **Now implemented as config:** `profile.title_weighting` defaults to
   `frequency` for building a profile (D-021), while `priors.weighting` stays
   `tfidf` for ranking and matching. Config, not a silent change.
2. **With binary tool presence, idf rewards whatever O*NET lists for few
   occupations,** and O*NET's lists are not frequency-weighted. "Rare in O*NET" does
   not mean "distinctive in practice". Postings would fix this (D-011).
3. **Ties.** Tools share tf 1.0, so scores tie in blocks, and ties are broken by skill
   id (alphabetical). Top-k truncation then cuts through a tie arbitrarily. The fixture
   shows blocks of eight identical shares.

---

## D-011 — Source of P(skill | title)

- **Status:** OPEN, blocked on data. No postings dataset has been chosen.
- **Config key:** `priors.source`
- **Default:** `onet` (the only option implemented)

CLAUDE.md intends P(skill | title) to be estimated from job postings. There are no
postings yet, so the prior is O*NET-only: title → occupations (alias table) →
occupation profiles.

| Option | What it buys | What it costs |
|---|---|---|
| `onet` (implemented) | Available now, curated, covers every occupation uniformly. | Occupation-level, not title-level: two titles that resolve to the same occupation get *identical* distributions. Tool lists aren't frequency-weighted. Lags the market. |
| postings (TBD) | Real title-level frequencies; picks up new tools. | Needs a dataset *and* skill extraction from free text, which is a pipeline with its own error. Postings describe demands, not incumbents. |
| blend (TBD) | O*NET as prior, postings as likelihood, e.g. Dirichlet smoothing toward the O*NET profile. | Needs a pseudo-count, which is another number to justify. |

**What breaks the current state.** Phase 1's done criterion ("a human who knows the
job nods") cannot be judged until O*NET is downloaded: **TBD**. With O*NET alone,
"Data Engineer" and "Data Scientist" get the same distribution if they resolve to the
same occupation. That will be one of the first things an interviewer probes.

---

## D-012 — Temporal cutoff and test window

- **Status:** OPEN
- **Config keys:** `split.cutoff_date` (null), `split.cutoff_quantile` (0.8),
  `split.horizon_days` (730), `split.internal_moves_only` (false)
- **Code:** `eval/split.py`

| Option | What it buys | What it costs |
|---|---|---|
| cutoff at the 0.8 quantile of move dates (default) | Adapts to any dataset, and roughly the last 20% of moves become test candidates. | T moves whenever the data changes, so runs on different dataset versions are not comparable. Pin `cutoff_date` once a dataset is chosen. |
| fixed `cutoff_date` | Comparable across runs. | Has to be chosen from the data's date histogram. |
| rolling origin, several cutoffs averaged (not implemented) | More test cases, plus variance across time. | More compute and more reporting. |
| `horizon_days` 730 | Test moves are ones a recommendation at T could plausibly influence. | Drops slow movers. Shorter horizons mean fewer cases; `null` counts every eventual move. |
| `internal_moves_only` true | Matches the product: moves within one employer. | Public histories are mostly cross-company, so few cases would remain. It also relies on company names matching exactly, and no company normalisation is implemented. |

**What breaks it.**

1. Survivorship. People who never move, or move after the horizon, are dropped. The
   eval measures "given someone moves, where to?", not "will they move?", and coverage
   is computed over movers only.
2. Right-censoring. If the data was scraped soon after T + horizon, late moves are
   under-recorded.
3. A test person's own pre-T moves are in training. That is correct for a temporal
   holdout, but worth saying out loud.

---

## D-013 — What counts as a correct prediction

- **Status:** PARTLY DECIDED.
  - **Decided by the author (2026-09-11):** ground truth must not depend on the title
    resolver under test, and every result is reported under two independent
    definitions.
  - **Still open:** the sub-decisions in the table below.
- **Config keys:** `truth.drop_same_label_moves` (true), `truth.occupation_ambiguous`
  (`accept_any`). There is deliberately no key that turns either definition off.
- **Code:** `eval/truth/`, `eval/scoring.py`. Isolation is enforced by
  `tests/test_truth.py`.

**What is implemented.**

- **`strict_title`** (version `title-norm-v1`). Correct iff the recommended role's
  frozen-normalised title equals the actual next title, normalised the same way. No
  model is involved.
- **`occupation`** (version `occupation-v1`). Correct iff the recommended role and the
  next title share an occupation under a *frozen* resolver: exact alias match plus
  seniority stripping over the O*NET alias table, with no fuzzy stage.
- **The frozen copies.** The normaliser and resolver are frozen copies in
  `eval/truth/`, and that package imports nothing from `wayfinder`. Their file hashes
  are pinned in the tests. The digest of the alias data they ran over is printed in
  every report header.
- **Methods recommend *roles*.** A role is a frozen-normalised title that existed
  before the cutoff. The harness maps each list into both label spaces and scores it
  in each, so a method no longer picks a label space.
- **The department proxy** used by the popularity baseline also moved to the frozen
  resolver. The whole harness is therefore independent of the code under test; only
  the Wayfinder adapter imports Wayfinder.
- **How isolation is enforced**, all in `tests/test_truth.py`:
  - (1) Statically: no module on the ground-truth path imports live Wayfinder code,
    and the path is closed, so every eval module it imports is also on the path.
  - (2) At run time: the ground-truth path runs in a subprocess with the live modules
    blocked, and a negative control first proves the block works.
  - (3) Behaviourally: after sabotaging the live resolver and normaliser, every truth
    label is unchanged.
  - (4) The frozen files' hashes are pinned. To change them, add a v2 beside v1.

**Open sub-decisions.**

| Sub-decision | Default | Alternative | Trade-off |
|---|---|---|---|
| Ambiguous titles ("Analyst" names two occupations) | `accept_any`: any reading counts | `drop`: ambiguous titles get no occupation truth | `accept_any` rewards vague predictions for vague titles. `drop` removes vague titles from the eval, and those are disproportionately the thin-profile people. |
| Same-label moves | dropped, separately under each definition | keep them and allow "stay" | Under strict, Software Engineer → Senior Software Engineer is a real move. Under occupation it is dropped. So the two definitions evaluate different sets of moves; each one's n is reported. |
| Frozen resolver scope | exact + seniority-stripped, no fuzzy stage | also freeze today's fuzzy stage | Fuzzy truth labels would be guesses. But without fuzzy, awkward titles ("Associate, Strategy") have no occupation truth, and those are exactly the titles Wayfinder's fuzzy stage exists for. Wayfinder can earn credit on them only under `strict_title`. |
| Current title the definition cannot label | keep the case, with no current-label exclusion | drop the case | Keeping it is the unbiased choice, but a method can then be credited for recommending the person's own occupation. |

**What breaks it.**

1. **Independence of code, not of errors.** At freeze time, the live resolver's exact
   stage and frozen v1 are the same algorithm over the same alias table. A mapping
   that is wrong in O*NET's alias table is wrong in both, so it can still count as a
   hit. Only a hand-labelled sample of truth titles can measure how often this
   happens. **TBD, needs data.**
2. **The two definitions will disagree.** Which one the README headline leads with is
   an interpretation decision, and it is yours. The report and
   `eval/REPORT_TEMPLATE.md` always show both.
3. **`strict_title` is very stringent.** Near misses count as wrong, so absolute
   numbers will be low. Its value is as a non-circular check on the *direction* of
   differences between methods.
4. **A biased drop.** Next titles that frozen v1 can't resolve leave occupation-level
   truth (`no_truth_label`). Unusual titles are removed from that view.

---

## D-014 — Profile thinning protocol and thinness buckets

- **Status:** OPEN
- **Config keys:** `thinning.mode` (`simulated`), `thinning.levels` (0, 1, 3, 5, 10),
  `thinning.include_full` (true), `thinning.population` (`common`),
  `thinning.bucket_edges` (0, 1, 2, 4, 6, 11, 21)
- **Code:** `eval/thinning.py`

| Option | What it buys | What it costs |
|---|---|---|
| `simulated` + `common` (default) | The same people are in every bucket, so bucket differences are caused by thinness alone. Subsets are nested (one seeded permutation per person, then its prefixes). | Only people with at least 10 skills: a rich-profile population. Real thin-profile employees may differ systematically (role type, seniority). |
| `simulated` + `all_eligible` | More people and more cases. | Buckets mix populations: the rich buckets hold only rich people, which confounds thinness with who people are. |
| `natural` | The real thinness distribution. | No control: a profile might be thin *because of* the role type. It is also not what CLAUDE.md prescribes. |

**What breaks it.**

1. Removal is uniform at random, which assumes skills are missing at random. Real
   sparse profiles are not like that: people omit generic skills and keep distinctive
   ones, or list only what a keyword filter wanted. Drop-most-common-first and
   drop-least-common-first are alternatives, neither implemented.
2. Under `common`, the level-0 bucket is "rich-profile people with their skills
   hidden", not "people who recorded no skills". The headline claim about thin
   profiles transfers only as far as those two groups are alike.
3. `levels` and `bucket_edges` shape the headline chart's x-axis. Per-query results
   are saved, so the chart can be re-bucketed without re-running.

---

## D-015 — Coverage: a curve, and how it is sampled

- **Status:** PARTLY DECIDED.
  - **Decided by the author (2026-09-11):** coverage is reported as a
    coverage-precision curve over confidence thresholds, never as a single number.
  - **Still open:** how the curve is parameterised and summarised (below).
- **Config keys:** `metrics.curve_points` (21), `metrics.coverage_targets`
  (0.8, 0.5, 0.2), `metrics.k_max` (100). None of these is a threshold on any method.
  The old `min_score` keys are gone.
- **Code:** `eval/metrics.py`, `eval/report.py`, `eval/plot.py`

**What is implemented.**

- **Thresholds.** For each method they are 0 (show everything) plus 21 quantiles of
  that method's own per-query top scores, taken over all queries. At threshold τ, a
  recommendation is shown iff its score ≥ τ, and a person is covered iff anything is
  shown. Lists are score-sorted, so the shown list is always a prefix, and the curve
  is exact at every sampled threshold.
- **Curve y-axis.** precision@5 among covered queries, the selective-prediction
  convention. `curves.csv` also stores recall@10 among covered queries and precision@5
  over all queries.
- **The report**, per correctness definition:
  - an SVG with one panel per thinness bucket and one line per method;
  - operating-point tables at the loosest threshold and at overall coverage ≥ 0.8,
    0.5 and 0.2, where each method's threshold is chosen on all queries and then
    applied to every bucket;
  - MRR and recall at the loosest threshold.

**Open sub-decisions.**

| Sub-decision | Default | Alternative | Trade-off |
|---|---|---|---|
| Threshold basis | quantiles of each method's own top scores | calibrate each method's scores to P(correct) on a validation split, then use shared probability thresholds | Quantiles need no calibration and give comparison at matched coverage. But "coverage 0.5" then means a different confidence level for each method, and a product needs a calibrated threshold to ship. |
| Where operating points are chosen | on all queries, then applied to every bucket | separately per bucket | Global is how a product runs, and it shows whether a method spends its coverage on rich profiles. Per bucket compares precision more fairly within a bucket, but no product could run that way. |
| y-axis | precision among covered queries | precision over all queries; hit rate | Precision among covered tends to rise as coverage falls, while precision over all falls. At low coverage the two tell opposite stories. |
| What a threshold filters | each item (show items ≥ τ) | each query (show the whole list iff its top score ≥ τ) | Per item matches CLAUDE.md ("any recommendation above the threshold"). Per query keeps list length fixed. |
| Coverage targets tabulated | 0.8, 0.5, 0.2, plus the loosest threshold | any | Presentation only: the full curve is in `curves.csv`. |

**What breaks it.**

1. **Ties.** Popularity scores are shares with many ties, so its curve has few
   distinct points and moves in jumps.
2. **Degenerate scores.** A method whose scores barely vary gets a curve with one or
   two points. That is honest, but hard to compare.
3. **Thin support.** Precision among covered at low coverage rests on few queries.
   CIs are given for the tabulated operating points only. The SVG's curve points have
   none.
4. **Quoting a row re-creates the point problem.** An operating-point row is still one
   threshold. Quoted without the curve, it brings back exactly what this decision
   removed. The README headline should be the chart.

---

## D-016 — Baseline fairness details

- **Status:** OPEN
- **Config keys:** `baselines.department_source` (`auto`),
  `baselines.popularity_fallback` (`none`), `baselines.bm25_k1` / `bm25_b`
- **Code:** `eval/baselines/`

Choices made while implementing the three required baselines:

- **Department.** Public histories rarely record departments. `auto` uses the recorded
  department where present, and otherwise the SOC major group of the title
  (`soc:15`). Since D-013 was fixed, the proxy comes from the *frozen* ground-truth
  resolver, so this baseline no longer moves when Wayfinder's resolver changes. A
  title whose occupations span several major groups gets no proxy. The alternatives:
  `field` only, which covers nobody without a department and so is a strawman; or
  `soc_major_group` only, which applies the proxy even where a real department is
  recorded.
- **Popularity fallback.** `none` is exactly "same-department popularity". `global`
  gives unknown departments overall popularity, which is a different and stronger
  baseline. Global popularity is the classic hard-to-beat recommender baseline.
  Whether it should be a *fourth* baseline is your call, since CLAUDE.md lists three.
- **Cosine.** Role vectors count raw skill strings over training holders. The query is
  a binary vector, and there is no IDF. A TF-IDF version would be a stronger baseline.
- **BM25.** One document per label, made of the distinct normalised titles held under
  it. The query is the current title only; history titles are ignored.
- **Shared rules, applied by the harness rather than by each method.** Only labels
  seen in training can be recommended, and `truth_in_candidate_pool` is reported as
  the recall ceiling. The current label is removed. Every method gets the same
  threshold and truncation.

**What breaks it.** A baseline is only a fair comparison if it gets the same tuning
effort as Wayfinder. None of these is tuned. If Wayfinder is tuned on a validation
split and the baselines are not, part of the gap is tuning effort, not method.

**Superseded observation.** Before D-013 was fixed, BM25 covered only about a fifth of
the synthetic queries under occupation labels. Its documents *were* occupations, and
the query's own occupation was removed as the current role. Now BM25 recommends roles
(single titles), and removing the current role happens per definition after scoring.
On the synthetic run it covers every query at the loosest threshold. Its coverage
still depends on D-013: under `occupation`, every role sharing the current occupation
is removed. That is structure, not a result.

---

## D-017 — Skill-snapshot leakage

- **Status:** OPEN. There is no config key: this needs a decision on mitigation, not
  a parameter.

Profile skills are undated snapshots, usually scraped *after* the cutoff. A test
person's skills can include skills picked up in, or for, their post-cutoff role, so
the answer leaks into the query. Training role vectors use the same snapshots. The
leak affects every skill-using method (the cosine baseline and Wayfinder) but not the
title and department baselines. It therefore biases the comparison *in favour of
skill-based methods*, and it grows with profile richness.

| Option | What it buys | What it costs |
|---|---|---|
| accept and document (current) | Honest and cheap. | Every skill-based number is optimistic by an unknown amount. |
| drop test skills characteristic of the truth role | Removes the obvious leak. | Uses the label to edit the query, which is a different bias. |
| use only data with dated skills (endorsements, certifications) | Removes the leak properly. | Constrains the dataset choice. |
| lean on thinning | At levels 0 and 1 almost nothing can leak. | Doesn't help the rich buckets. |

**Interpretation.** The rich-profile bucket is the most inflated, and that is exactly
where the headline claims "comparable". If Wayfinder and the cosine baseline are both
inflated there, "comparable on rich profiles" may be an artefact. "Better on thin
profiles" is less affected. The synthetic world reproduces this leak by construction.

---

## D-018 — Skill co-occurrence: what an edge means, and how many survive

- **Status:** OPEN
- **Config keys:** `graph.skill.weighting` (`npmi`), `graph.skill.min_support` (2),
  `graph.skill.top_k` (20), `graph.skill.min_weight` (0.0)
- **Code:** `src/wayfinder/graph/skill_graph.py`

**The question.** Two skills are linked when the same occupations use both. How should
that link be weighted, and how many links should survive?

| Option | What it buys | What it costs |
|---|---|---|
| `npmi` (default) | Normalises away how common each skill is, so "Python with SQL" beats "Python with Reading Comprehension". Bounded in [-1, 1], and negative means rarer than chance, which gives a natural cut at zero. | Rewards rare pairs. Two tools that one occupation lists together score 1.0 on a single occupation's evidence, so `min_support` is the only guard. |
| `cosine` | Simple, stable, always in [0, 1], and degrades gracefully with continuous weights. | Ubiquitous skills look similar to everything. On the fixture, Programming and "Computers and Electronics" score 0.97. |
| raw count, or weighted Jaccard (neither implemented) | A count is trivially interpretable; Jaccard matches the set-overlap intuition. | Counts make every generic skill a hub. Weighted Jaccard needs a per-pair min and max, which no matrix product gives, so it costs O(skills^2 x occupations). |

**Sparsification.** A pair needs `min_support` occupations (2), a weight above
`min_weight` (0), and a place in the `top_k` (20) neighbours of at least one of its
skills.

**Observed on the fixture** (synthetic values: this is the mechanism, not a result).
With `min_support: 2`, 16 of 53 skills end up isolated, because each is a tool that
only one occupation lists. Real O*NET has many such tools, so expect the same effect
at a larger scale: raising `min_support` silently removes the most specific skills
from the graph-adjacent tier.

**What breaks it.**

1. **It inherits the priors' choices** (D-007..D-009). Under `frequency` with no
   domain balance, every listed tool has weight 1.0 and every rated element a middling
   weight, so co-occurrence is dominated by tools. Change D-008 and this graph changes.
2. **O*NET co-occurrence is not human co-occurrence.** It says "the same jobs use
   both", not "people who know one tend to know the other". Career profiles would give
   the second, but their skill snapshots leak past the cutoff (D-017) and would tie the
   graph to the eval's training split. Not implemented; worth considering.
3. **Few documents.** There are only about 900 occupations, each listing many skills,
   so soft counts for rare pairs are noisy.
4. **Symmetry.** The graph is undirected, so "Python implies programming" is the same
   edge as its converse. An asymmetric association (a conditional probability) is a
   different design, and arguably the right one for spreading evidence.

---

## D-019 — Transition graph: what a node is

- **Status:** OPEN
- **Config keys:** `graph.transition.node` (`occupation`),
  `graph.transition.min_count` (1)
- **Code:** `src/wayfinder/graph/transition_graph.py`

| Option | What it buys | What it costs |
|---|---|---|
| `occupation` (default) | Denser: title variants collapse, so counts accumulate. An unseen title still lands on a node through the resolver. | Promotions disappear into self-moves. On the fixture, Software Engineer to Senior Software Engineer becomes a self-move, so the graph cannot propose a step up. It also depends on the live resolver, so resolver errors become graph errors, and two genuinely different roles that share a SOC code merge. |
| `title` | Keeps seniority steps and distinct roles, with no model inside the graph. | Sparse: every variant is its own node, and an unseen title is unreachable. |

**Self-moves are counted, not edges.** P(next | current) is normalised over moves that
change role, because that is what retrieval is asked for. The alternative is to keep
self-loops and let "stay" be recommendable, which changes the product question and
pairs with `truth.drop_same_label_moves` (D-013).

**`min_count: 1`** keeps every observed move: maximum recall, but a role that one
person left once gets a probability-1.0 edge.

**What breaks it.**

1. With occupation nodes, the transition graph *cannot* suggest a seniority step. The
   adjacent-seniority heuristic in retrieval is then the only route to one, which puts
   a lot of weight on a hand-written rule.
2. Probabilities are maximum likelihood with no smoothing, so thin nodes give
   confident-looking edges. Laplace or Dirichlet smoothing is the fix and needs a
   pseudo-count, which is another number to justify.
3. The graph is only as good as the career data, which does not exist yet. Every
   number it produces is **TBD**.

---

## D-020 — Confidence weights for the evidence tiers

- **Status:** OPEN. CLAUDE.md names this as the author's decision, so the values below
  are placeholders. **They have not been tuned, and no evaluation has been run against
  them.**
- **Config keys:** `profile.tiers.explicit` (1.0), `profile.tiers.title_inferred` (0.5),
  `profile.tiers.graph_adjacent` (0.25)
- **Code:** `src/wayfinder/profile/enrichment.py`

**The question.** Three kinds of evidence say a person has a skill. What is each worth?

| Setting | What it claims | What it costs |
|---|---|---|
| `explicit: 1.0` | A skill the person wrote down is certain. | Profile skills are self-reported, undated and often aspirational. Someone who lists "Machine Learning" after a weekend course weighs the same as a practitioner. |
| `title_inferred: 0.5` | Half an explicit skill: the role probably involves it. | Too high and everyone in an occupation looks identical, because the vector collapses onto the occupation profile. Too low and thin profiles get nothing, which is the failure this project exists to prevent. |
| `graph_adjacent: 0.25` | A quarter: a plausible neighbour of something they have. | Too high and the vector fills with skills the person never touched. |

**Why these numbers.** They are strictly ordered (explicit > title > graph) and spaced
by halves, so the arithmetic stays legible in the provenance. That is the entire
argument. The ordering is defensible; the magnitudes are not.

**What breaks it.**

1. **The magnitudes are arbitrary.** 0.5 against 0.4 would shift every ranking
   slightly, and nothing here distinguishes them. Choosing them on a validation split
   makes them tuned hyperparameters, not principles, and they must never be chosen on
   the test split.
2. **The tiers are not independent, and the default combination assumes they are**
   (D-023). Title-inferred evidence and graph-adjacent evidence both derive from the
   same O*NET occupation profiles, so correlated sources get counted twice.
3. **Absolute scale matters downstream.** Cosine is scale-invariant, so a title-only
   vector at uniform half height ranks the same. But any absolute threshold, including
   the evidence score used for coverage, is not scale-invariant.
4. **One weight per tier assumes evidence inside a tier is uniform.** A skill string
   that matched a curated alias is better evidence than one that matched a
   vendor-stripped derived alias. A title naming one occupation is better than one
   naming three. Only the title's resolution method is discounted today (D-021).

---

## D-021 — How a title's resolution method discounts its evidence

- **Status:** OPEN
- **Config keys:** `profile.title_method_confidence`
  (exact 1.0, seniority_stripped 1.0, fuzzy 0.5), `profile.title_weighting`
  (`frequency`), `profile.title_top_k` (null)

| Setting | What it claims | What it costs |
|---|---|---|
| exact and seniority-stripped at 1.0 | The alias table says this title *is* that occupation. | A seniority-stripped match discards real information: a "Senior X" is not an "X". It is 1.0 because the *occupation* is the same, not because the role is. |
| fuzzy at 0.5 | A BM25 overlap that passed the coverage gate (D-006) is a guess. | 0.5 is a guess about a guess. |
| `title_weighting: frequency` | Follows D-010: building a profile wants P(skill \| title), while matching wants distinctiveness. | A frequency prior is dominated by generic skills, and under D-008's current defaults by listed tools. A title-only vector is therefore mostly generic mass. |
| `title_top_k: null` | Every skill the occupation touches. | Dense vectors: on the fixture, one title yields 50+ skills. Truncating would make thin profiles sparse again, which is the opposite of the point. |

**What breaks it.** P(occupation \| title) already splits weight across ambiguous
titles (D-005), and the evidence is then discounted again by resolution method. Those
two interact, and neither was chosen with the other in mind.

---

## D-022 — Graph-adjacent spreading

- **Status:** OPEN
- **Config keys:** `profile.graph_seed_tiers` (`["explicit"]`), `profile.graph_top_k`
  (10), `profile.graph_min_weight` (0.0)

| Option | What it buys | What it costs |
|---|---|---|
| seed from explicit only (default) | Spreads only from what the person actually claimed. | A title-only person gets no graph tier at all, so the thinnest profiles get the fewest tiers. |
| seed from explicit and title | Thin profiles gain a third tier. | Title evidence is already diffuse, and the graph is built from the same occupation profiles, so this mostly restates the title. Nearly circular. |
| `top_k: 10`, one hop | Bounded fan-out, easy to explain. | Ten neighbours per explicit skill is a lot of mass for the weakest tier. Multi-hop spreading (a random walk, or personalised PageRank) is the obvious extension and needs a decay parameter. |

**What breaks it.** The independence claim. The skill graph comes from O*NET
occupation co-occurrence, and so does the title tier, so graph evidence is only weakly
independent even when seeded from explicit skills alone.

---

## D-023 — Aggregating within a tier and combining across tiers

- **Status:** OPEN
- **Config keys:** `profile.within_tier` (`max`), `profile.combine` (`noisy_or`)

| Option | What it buys | What it costs |
|---|---|---|
| `within_tier: max` | Strengths stay in [0, 1], and knowing five OO languages does not make the shared commodity more certain. | Loses breadth. This is the same question as D-009 and should be settled once for both. |
| `within_tier: sum` (capped at 1) | Breadth counts. | Saturates fast: three mediocre pieces of evidence look like certainty. |
| `combine: noisy_or` | Treats tiers as independent observations of one latent fact. Explicit 0.5 with title 0.4 gives 0.7, and it never exceeds 1. | Independence is false (D-020, point 2), so it overstates corroborated evidence. |
| `combine: max` | The conservative reading: a skill is only as certain as its best evidence. | Ignores corroboration completely. |
| `combine: sum` | Additive and simple. | Needs a cap, and the cap hides how much evidence there was. |

---

## D-024 — What the evidence score means

- **Status:** OPEN
- **Config keys:** `profile.evidence_score` (`mean_confidence`),
  `profile.evidence_scale` (5.0)

| Option | What it reports | What it costs |
|---|---|---|
| `mean_confidence` (default) | How *good* the evidence was: 1.0 all explicit, 0.5 title only. Bounded, and independent of profile size. | Blind to amount: one explicit skill scores 1.0, exactly like fifty. It is also dragged toward the title tier, because a single title contributes the mass of ~50 skills. |
| `saturating`: 1 - exp(-support / scale) | How *much* confidence-weighted evidence there is. | Needs the scale constant (5.0, arbitrary), and saturates, so rich profiles become indistinguishable. |

Both numbers are computed and stored on every profile (`confidence` and `support`);
the config only chooses which one is the headline `score`.

**What breaks it.** The score exists to gate recommendations, which is what coverage
measures (D-015). Neither variant is calibrated against "how often is the top
recommendation right?". Until it is, the evidence score is descriptive, not a
probability, and no report should treat it as one.

---

## D-025 — The seniority ladder and what counts as an adjacent rung

- **Status:** OPEN
- **Config keys:** `retrieval.seniority_step` (1), `retrieval.seniority_down_weight`
  (0.5); the ladder itself is code, in `src/wayfinder/retrieval/seniority.py`
- **Why it exists:** with occupation nodes, the transition graph *cannot* propose a
  promotion, because a promotion is a self-move there (D-019). Without this heuristic,
  the most obvious internal move in any organisation is unreachable.

A title is split into a function ("software engineer") and a level. The ladder is
small on purpose: intern and trainee 0, junior and entry 1, plain titles and "I" 2,
"senior" and "II" 3, "III", "IV", "lead", "principal" and "staff" 4. Words that name a
different job rather than a rank ("manager", "director", "head", "chief") are left
out, so they stay in the function key.

| Option | What it buys | What it costs |
|---|---|---|
| step 1, both directions (default), down-weighted 0.5 | Proposes the next rung up and, more weakly, the rung down. | A step down is rarely what someone wants; 0.5 is a guess, not a measurement. |
| up only | Matches how people talk about internal mobility. | Real careers include sideways and downward moves, especially when changing function. |
| step 2 or more | Reaches "engineer to principal". | Skipping two rungs is rare and would crowd the candidate list. |

**What breaks it.**

1. **The function key is a string.** "Registered Nurse" and "Staff Nurse" have
   different function keys ("registered nurse" against "nurse"), so the heuristic does
   not connect them, even though one is plainly the other's neighbour. Observed on the
   fixture. Matching on the resolved occupation instead of the string would fix that
   case and break others, by connecting every title inside an occupation.
2. **"Staff" is a rank here and part of an occupation name in O*NET.** The ladder reads
   "Staff Accountant" as accountant at level 4, while the title resolver deliberately
   does *not* strip "staff" (it is an O*NET alias). The two components disagree on
   purpose, and the test pins the behaviour. Sharing one list would break the resolver.
3. **The ladder is English, corporate and tech-flavoured.** "Principal" outranks
   "senior" in software and means something different in consulting or education.

---

## D-026 — Candidate budget and how the strategies are fused

- **Status:** OPEN
- **Config keys:** `retrieval.strategies` (all three), `retrieval.max_candidates`
  (100), `retrieval.vector_k` (100), `retrieval.graph_k` (50),
  `retrieval.seniority_k` (20), `retrieval.fusion` (`rrf`), `retrieval.rrf_k` (60)

**The question.** Three strategies return three ranked lists scored in
incomparable units: a cosine in [0, 1], a transition probability, and a hand-set
constant from the seniority rule. How should they become one list?

| Option | What it buys | What it costs |
|---|---|---|
| `rrf` (default): sum of 1 / (60 + rank) | Needs no calibration, because only ranks matter, and it rewards roles that several strategies agree on. The constant 60 is the value from the original paper, not something tuned here. | Throws away the *margin*: a cosine of 0.9 and one of 0.11 count the same if they rank alike. A strategy that returns one excellent candidate is outvoted by two that return mediocre ones. |
| `max` of each strategy's score, scaled by that strategy's best | Keeps some notion of strength. | Scaling by the best score in the list makes every strategy's top candidate a 1.0, so it mostly measures "was this anybody's favourite". |
| learned fusion | The right answer, and the reranker's job (phase 3). | Needs training data and a negative-sampling decision, which has not been made. |

**Budget.** Retrieval aims for recall, so it keeps up to 100 candidates and lets the
reranker sort them out. `recall@100` is reported in every evaluation as the retrieval
ceiling: no reranker can beat it.

**What breaks it.**

1. **RRF is a placeholder for a reranker, and it is doing ranking work today.** Until
   phase 3, the fused order *is* the recommendation order, so a parameter chosen for
   its neutrality is deciding results.
2. **Per-strategy caps interact with fusion.** `graph_k: 50` with one node's
   successors expanded into many roles can crowd out the vector list, because RRF only
   sees rank.
3. **The candidate budget bounds every downstream metric.** If the true next role is
   not in the 100, no amount of reranking recovers it, and the loss is invisible unless
   recall@100 is read alongside precision.

---

## Not yet arisen

Decisions CLAUDE.md reserves for the author that no code has needed yet:

- **Negative sampling strategy.** It belongs to the learned reranker (phase 3).
- **Interpretation of any result.** There are no real results. Every real-data metric
  is **TBD**.

---

## Repo policy

### P-001 — Should `data/README.md` be committed?

- **Status:** OPEN
- CLAUDE.md says "`data/README.md` records what to download" and also "Never: commit
  anything under `data/`". These two conflict. The "never" rule was followed:
  `data/` is ignored wholesale, so `data/README.md` exists only on this machine.
- **Options:** (a) keep as is. Nobody who clones the repo gets download instructions.
  (b) add `!data/README.md` to `.gitignore` after `data/` is changed to `data/*`.
  This is a one-line exception to the rule. (c) move the doc to `docs/DATA.md` and
  update CLAUDE.md.
- Claude's recommendation is (b). The "never" rule is there to keep datasets out of
  git, and a README is not a dataset. The rule is yours to bend, though.
