# S2b: Preprocessing decisions

Status: not started. Findings below are copied from the approved plan (2026-12-10);
file:line references refer to tag v0.2-pre-review and are re-verified when the stage starts.

## Findings to verify and decide

Run the preprocessing multiverse (the preText idea of Denny & Spirling), scored with the
S3 yardstick on downstream recovery and stability for each track. Decisions:

- the text unit;
- the token filter (keep-list precedence, short domain terms);
- where phrase detection runs and its scoring (Mikolov or NPMI);
- the minimum document frequency;
- **an algorithmic, corpus-general stop-list procedure**, plus a shipped "academic genre"
  resource replacing the hand-made lists.

### Added by the strategy review (2026-12-10, signed off 2026-12-23)

Source: `../strategy/README.md` and the strategy report's programme table.

- **Emits its manifest fragment** under the SC contract.
- **Own NPMI phrase scorer as a candidate** (D7), against gensim Phrases.
- **The algorithmic, corpus-general stop-list procedure is a v1.0 must-have.**
  Hand-made stop and keep lists cannot serve any researcher's corpus.

## Ideas and exploration
<!-- Filled in before the pre-registration (README, "Goal and mandate of every stage"). First what
was looked at: literature, other tools, user needs, what one would build today from nothing. Then one
line per idea: idea | answer (adopt / candidate / moved to Sx / ET / rejected) | reason. -->

## Method cards in scope
<!-- One line per register.yaml id: id | card file | status (draft / decided). -->

## Literature for this stage
<!-- IDs from ../literature/README.md; mark read notes as they land in ../literature/notes/. -->

## Pre-registration
<!-- Committed on its own, before any experiment runs (README, decision protocol step 4):
primary endpoint; guardrails with non-inferiority margins; SESOI and TOST use; Holm family;
tie rule; transparency rubric; compute budget. -->

## Evidence
<!-- Experiment ids (data/experiments/<id>/manifest.json) and literature notes. -->

## Decisions
<!-- Per method: keep / change default / expose as option / remove, the rule that decided
it, and whether results change (then a before/after report and sign-off). -->

## Defect fixes (result-neutral)
<!-- Fixes that leave results at the reported settings unchanged, each with its test. -->

## Adversarial review
<!-- The stage-end review agent's objections and the answers. -->

## Sign-off
<!-- Date, what was signed off, by whom. -->
