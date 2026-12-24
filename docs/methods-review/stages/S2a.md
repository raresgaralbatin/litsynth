# S2a: Preprocessing defects and infrastructure

Status: not started. Findings below are copied from the approved plan (2026-12-10);
file:line references refer to tag v0.2-pre-review and are re-verified when the stage starts.
The stage runs in the environment that SU settles.

## Findings to verify and decide

- **Text unit.** Title + abstract, and title-only papers are dropped.
  `test_pipeline.py:108` expects them to be kept and passes only by accident.
- **Copyright cut.** The 0.25 cut-off is hard-coded (`pipeline.py:77`); some branches are
  untested.
- **Heading regex** is broader than its docstring (l.127).
- **spaCy defaults** disagree: `config.py:74` and the docstring say `en_core_sci_lg`, the
  config says `en_core_web_lg`.
- **Token filter** (l.363-373).
  - spaCy's `is_stop` overrides the keep-list. Verified: "top" is lost, so
    `top_management` never forms.
  - `min_token_length=3` drops AI, VR, AR, IT and UX.
- **Phrases** (l.390-421).
  - They run after stop-word and POS removal, so phrases join across removed words and
    `connector_words` has no effect.
  - The fallback silently drops `connector_words`.
  - Completely untested.
- **Vocabulary.** No minimum document frequency; `max_vocab_size` never binds.
- **Stop-list builder.** `--check` always reports drift (the date line), and its default
  paths are stale. The wilden run loaded the flow keep-list.
- **Infrastructure.**
  - Parse with spaCy **once**, cache the parse, and apply every filter after it. This is
    what makes the S2b multiverse affordable.
  - Add real-spaCy tests under `requires_model`.

### Added by the strategy review (2026-12-10, signed off 2026-12-23)

Source: `../strategy/README.md` and the strategy report's programme table.

- **The parse cache stores token and sentence character offsets.** Sentence-level
  provenance (concept → sentences) then costs no extra parsing.

## Taken as given today
<!-- README, "Nothing is given". The list is a start: add what else the code or this file takes for
granted. Leads are starting points for a search, not checked. The gate fails while an answer is
missing. -->

| # | Given | Look at instead (leads, unchecked) | Answer |
|---|---|---|---|
| G1 | spaCy with lemmas and part-of-speech tags is the base of all text work | Other language tools; a light tokeniser; no lemmas at all for methods that use an encoder. S2a builds the parse cache so that the engine can be changed, S2b decides | |
| G2 | One preprocessing for every method | Each method states what it needs and gets only that | |
| G3 | English only | What it would take to support other languages, and what a non-English abstract does today | |
| G4 | Our own patterns for copyright lines and headings | Lines learned from the corpus, because a publisher repeats them; existing cleaning tools | |

## Ideas and exploration
<!-- Filled in before the pre-registration (README, "Goal and mandate of every stage"). First what
was looked at: literature, other tools, user needs, what one would build today from nothing. Then one
line per idea: idea | answer (adopt / candidate / moved to Sx / ET / rejected) | reason. -->

## Search and candidates
<!-- README, "Exhaustive search and testing". First the search log: round | place | words | date | new
candidates; then the overlap with the independent second search. Then one row per candidate found, with
no upper limit. Outcome: result of the last round it reached, or why it cannot be run.
| Candidate | Source | Kind | Outcome |
|---|---|---|---| -->

## Method cards in scope
<!-- One line per register.yaml id: id | card file | status (draft / decided). -->

## Literature for this stage
<!-- IDs from ../literature/README.md; mark read notes as they land in ../literature/notes/. -->

## Pre-registration
<!-- Committed on its own, before any experiment runs (README, decision protocol step 4):
primary endpoint; guardrails with non-inferiority margins; SESOI and TOST use; Holm family;
tie rule; transparency rubric; rule by which candidates leave;
compute plan. -->

## Evidence
<!-- Experiment ids (data/experiments/<id>/manifest.json) and literature notes. -->

## Decisions
<!-- Per method: keep / change default / replace / option / remove, the rule that decided
it, and whether results change (then a before/after report and sign-off). -->

## Defect fixes (result-neutral)
<!-- Fixes that leave results at the reported settings unchanged, each with its test. -->

## Adversarial review
<!-- The stage-end review agent's objections and the answers. -->

## Going back
<!-- A later finding that could change a decision of this stage: date | what | evidence | outcome. -->
None yet.

## Sign-off
<!-- Date, what was signed off, by whom. -->
