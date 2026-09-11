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
