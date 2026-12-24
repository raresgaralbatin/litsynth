# SB: Blueprint, and the structure checkpoints

Status: not started. Added on 2026-12-24 by the user's decision: nothing in the present design is
given, the structure included. Runs before S1.

**Why before S1.** S1 settles the record format and the run identity, and every later part is built
on both. The dependency upgrade (SU) does not depend on the structure, so it can stay after S1.

**Why it stays small.** One session cannot design the whole tool well, and a design made before the
evidence would only be a new set of givens. SB therefore settles what S1 needs and leaves the rest
open, with the stage that decides it. The three checkpoints below come back to it.

**Limits.** One session, two at most. No code, no choice of a method, no experiment.

## Questions to settle or hand over

1. **Who uses it, and for what?** For example: the literature around one work (flow, wilden), a field
   defined by a search, repeating a published review, updating one's own older review, a student who
   does not program, an AI agent. Say which of them v1.0 serves and how one can tell that it does.
2. **Which questions do they ask of a literature?** For each: the output that answers it and the part
   that produces it. A part without a question goes. A question without a part gets one.
3. **Is the division right?** Today there are two halves (text, citations), four tracks (A to D), a
   temporal layer, a cross-comparison and a Q&A part. They grew out of a course project with two
   authors and one reference study.
4. **What does each part receive and return?** Above all one common form for "themes", so that methods
   can be exchanged and compared. SC turns it into a schema.
5. **How does someone adapt it?** Defaults, presets per use case, single settings, their own method or
   data source.
6. **What form does the software take?** Package, command line, dashboard, report; own orchestration
   or an existing workflow tool; files or a small database.
7. **Does the stage order still fit the answers?** Change it if not. A stage that becomes too large for
   one session is split into parts, each with its own result.

## What it produces

- `../blueprint.md`, three pages at most: users and their questions, the parts and what passes between
  them, and a table of every structural decision, each marked **settled** (S1 needs it) or
  **open** (with the stage that decides it). It is also the card of `architecture.blueprint`.
- The stage table in `../README.md` and the register, changed to match.

## Structure checkpoints

Each takes a part of a session, with a fresh view: read the blueprint, the decisions since the last
checkpoint and the notes under "Going back" in the stage files. Then answer: are the parts still the
right ones, does an earlier decision need to be reopened, is the order still right, does anything
now look like too much or too little? The user confirms every change.

| Checkpoint | When | Looks at above all |
|---|---|---|
| C1 | After S3, before SC fixes the output formats | Parts and what passes between them; whether the yardstick can judge every kind of method |
| C2 | After S6, when the text half is decided | Preprocessing (S2b is provisional until here); whether concept map and themes stay two parts |
| C3 | After S8, when every analysis is decided | The whole tool before Q&A and interfaces are built on it: what to drop, merge or add |

## Checkpoint log
None yet. One line each: date, checkpoint, what changed, which stage was reopened.

## Kickoff prompt

> Methods review, stage SB (blueprint). Read docs/methods-review/README.md, stages/SB.md, the strategy
> review (strategy/README.md), docs/architecture.md and the "Taken as given today" table of every stage
> file. Then, in plan mode: (1) explore: what users of review and science-mapping tools need and
> complain about, how the tools in this and in other fields are built, and what you would build
> today from nothing. Use a workflow with many agents and search until nothing new turns up; (2) answer
> the questions of SB, marking each decision as settled or open; (3) show me every structure that is
> worth considering, with strengths and weaknesses, and recommend one; (4) after my choice, write blueprint.md and adjust the stage order. No code and no choice of methods.
> No claim without file:line or a verified source.

## Taken as given today
<!-- README, "Nothing is given". Leads are starting points for a search, not checked. -->

| # | Given | Look at instead (leads, unchecked) | Answer |
|---|---|---|---|
| G1 | The tool is for the literature that cites one focal work | Any corpus and several kinds of review; the citer corpus as one recipe among others | |
| G2 | Two halves and four tracks | Parts named after the reader's questions, with exchangeable methods inside | |
| G3 | A Python package with a command line and a dashboard | What people who do not program would use; what tools with many users have in common | |
| G4 | A pipeline that runs from start to end | Parts that can be run alone; an existing workflow tool | |
| G5 | The four properties of v1.0 (validated, auditable, open-reproducible, agent-readable) are the right ones | Whether "easy to use" belongs beside them as a property that is tested | |

## Ideas and exploration
<!-- Filled in before the decisions (README, "Goal and mandate of every stage"). First what
was looked at: literature, other tools, user needs, what one would build today from nothing. Then one
line per idea: idea | answer (adopt / candidate / moved to Sx / ET / rejected) | reason. -->

## Method cards in scope
<!-- One line per register.yaml id: id | card file | status (draft / decided). -->

## Pre-registration
<!-- SB runs no experiment. Say so here, so that the gate finds text. -->

## Evidence
<!-- What the structure rests on: sources, tools looked at, user reports. -->

## Decisions
<!-- The structure chosen, the ones rejected, and why. -->

## Adversarial review
<!-- A fresh agent gets the blueprint and tries to break it with use cases it does not serve. -->

## Going back
<!-- A later finding that could change a decision of this stage: date | what | evidence | outcome. -->
None yet.

## Sign-off
<!-- Date, what was signed off, by whom. -->
