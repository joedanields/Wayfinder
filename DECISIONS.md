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

---
