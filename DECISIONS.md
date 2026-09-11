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
   time. That is a design change for you to make.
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
