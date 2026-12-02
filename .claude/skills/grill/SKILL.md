---
name: grill
description: Interview the maintainer about a planned change until every decision is settled, before any code is written. Use for normal or large changes (new feature, science or data-format change, threading, architecture, shared packages), or when the maintainer says "grill me".
disable-model-invocation: true
argument-hint: the change or idea to plan
---

# Grill: settle the plan before building

Plan: $ARGUMENTS

Interview the maintainer until you both understand the change the same way. No code, no file edits (except the glossary
or a decision note, see below) until the maintainer confirms the plan. Not for `/quick` tweaks: if the change is that
small, say so and stop.

Adapted from the `grilling` and `domain-modeling` skills of github.com/mattpocock/skills (MIT licence).

## How the interview runs

Think of the plan as a **decision tree**: each decision opens the decisions that depend on it. Ask in **rounds**. A round
holds every question that can be answered *now*, without guessing an answer you haven't heard yet. A question that
depends on another open question waits for a later round.

Format each question like this, numbered, with your recommendation worded so "yes" accepts it:

```
**Q1 - <short title>**: <the question; options if there are several; one line on why it matters>

➡ Recommended: <your answer and the reason in one sentence>
```

- Plain language. Define a technical term the first time; the maintainer is a scientist, not a developer.
- At most ~5 questions per round. Then wait for the answers, update the tree, ask the next round.
- **Facts are your job, decisions are the maintainer's.** Look up anything the code, docs or data can answer (grep, read
  the relevant lines) instead of asking. Use a subagent only for a wide search across many files.
- Stop when nothing is left open or silently assumed. If questions start going in circles or into details the code can
  decide, say so and propose to start building.

## Branches to cover (skip the ones that don't apply)

1. **Goal**: what problem, for which measurement or workflow; how the maintainer will see it works ("done" = ?).
2. **Science**: which quantity, formula, units, uncertainty; does it change a stored or published number? If yes: before /
   after comparison on real data (`.claude/rules/numerics.md`), and for LSPRi whether `SCAN_ALGORITHM_VERSION` must be bumped.
3. **Data**: raw data stays untouched; does a saved format change (HDF5, session, scan file)? If yes: schema version and
   migration plan (`docs/schemas/`).
4. **Where**: which app, which module, which repo (umbrella or submodule); does it belong in a shared `packages/` package?
5. **Threading and speed**: does any part take > ~1 s or scale with cubes / ROIs / frames? Then off the GUI thread,
   progress + cancel, worker count from `lspr_core.perf`.
6. **UI**: where the control lives, what it is called (glossary words), what it remembers between sessions.
7. **Tests**: which behaviour gets a test, which test file, what can be tested without Qt.
8. **Scope**: what is explicitly *not* part of this change.

Name the engineering priority the change serves (`docs/engineering_policy.md`) when it matters for a decision.

## Language: use the glossary

Read the app's `GLOSSARY.md` (if it exists) at the start.

- When the maintainer uses a word differently from the glossary, say so at once: "The glossary says *reference* here means
  the reference ROI; do you mean the reference frame?"
- When a word is vague or has several meanings, propose the precise one.
- When the maintainer states how something works, check the code; if it disagrees, show both and ask which is right.
- A newly settled term: propose the glossary line and add it after a yes. Concepts only, no code names or file paths.

## At the end

1. Write the result as a short plan: decisions (one line each), open risks, the order of the work, tests, how the
   maintainer verifies, and which repo each change lands in.
2. Ask the maintainer to confirm it. Only then start building.
3. Offer a decision note in the app's `docs/` **only** when the decision is hard to reverse, would surprise a future
   reader, and came from a real choice between alternatives. One paragraph is enough: context, decision, why.
