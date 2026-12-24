# SU: Dependency upgrade

Status: not started. Added on 2026-12-24 by the user's decision, between S1 and S2a.

**Why a stage of its own.** The locked environment (`requirements/lock.txt`) is the one of the
reported 2026 runs, and several of its packages have newer releases. New versions can move
results: a spaCy release can change tokens, and a new numerical or topic-modelling release can
change topics. The experiments start in S2a, so the environment is settled before them. Otherwise
they would run on old versions and might have to be repeated.

## Findings to verify and decide

- **The run id contains no package versions** (`DataLoader._digest_run_inputs`,
  `src/litsynth/ingestion/base.py`). A result that moves because of an upgrade would be written
  under the reported id. Decide how the environment enters the id. Candidate: a part that is
  appended only when the environment differs from the one of the reported runs, as
  `methods_version` and `embedding_revision` already do.
- **Python 3.14.** `pyproject.toml` allows 3.12 and 3.13. hdbscan 0.8.42 (locked) has no wheel for
  3.14, 0.8.44 has one. curated-tokenizers 0.0.9 (locked, needed by spacy-curated-transformers) has
  none for 3.13. Check every other package.
- **gensim** is locked to a git commit, not to a release. Decide between a release, the commit and
  the removal that S2b and S3 consider (D7 in `../strategy/README.md`).
- **scispaCy** needs older versions and keeps its own file (`requirements/lock-scispacy.txt`).
- **S1 outputs** were made in the old environment. Repeat them in the new one and compare.

## Plan

1. **Inventory.** For every direct dependency: locked version, newest version, supported Python
   versions, and the release notes that can affect a result.
2. **Second environment.** Build the new one beside the old one. The old one stays, so the
   reported runs can still be reproduced.
3. **Control.** Run both studies in the old environment first and compare them with
   `../baseline/golden_sha256_<run_id>.txt`. The differences found here are the noise floor.
4. **Upgrade in groups,** so that a change can be traced to its cause: numerical packages, spaCy,
   the topic-modelling packages, everything else. After each group: the tests, then both studies.
5. **Compare per track.** Byte-identical files where the track is deterministic; otherwise tokens,
   vocabulary, cluster agreement and top words. The margins are pre-registered.
6. **Decide per package:** upgrade, or hold back with a written reason. An upgrade that moves results
   gets new run ids, a before/after report and the user's sign-off.
7. **Roll out.** All lock files, `requires-python`, the CI matrix, the Docker image and the docs.

## Done when

- Tests and CI pass on every supported Python version, on Linux and macOS.
- Every direct dependency has a line in the inventory with its decision.
- The before/after report covers both studies and every track.
- The reported runs still reproduce from the tag `project-study-final` with its lock file.

## Added on 2026-12-24 (S0 review and the goal of v1.0)

Objection numbers (O6 and so on) refer to the review table in `S0.md`.

- **Control runs need a separate output folder.** The two reported run folders are read-only since
  2026-12-24, and a run writes into the folder of its id.
- **SPECTER check, open from S0.** The reported runs did not record the commit of the model. Encode
  some abstracts with the pinned commit and compare them with the stored vectors. This downloads the
  model, which the control runs need anyway.
- **Versions on record.** The input list from S1 always names the library versions. Decide here
  whether they also change the run id.
- **Measure time and memory** before and after the upgrade, next to the results.

## Taken as given today
<!-- README, "Nothing is given". The list is a start: add what else the code or this file takes for
granted. Leads are starting points for a search, not checked. The gate fails while an answer is
missing. -->

| # | Given | Look at instead (leads, unchecked) | Answer |
|---|---|---|---|
| G1 | Every package in use today is still needed | Drop it, replace it, or write the few lines ourselves. Spend no effort on a package whose stage may drop it | |
| G2 | pip with hand-kept lock files per platform | One lock file for all platforms, for example with uv or pixi | |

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

## Pre-registration
<!-- Committed on its own, before any comparison runs (README, decision protocol step 4). -->

## Evidence
<!-- Experiment ids (data/experiments/<id>/manifest.json) and the inventory. -->

## Decisions
<!-- Per package: upgrade / hold back, the reason, and whether results change. -->

## Adversarial review
<!-- The stage-end review agent's objections and the answers. -->

## Going back
<!-- A later finding that could change a decision of this stage: date | what | evidence | outcome. -->
None yet.

## Sign-off
<!-- Date, what was signed off, by whom. -->
