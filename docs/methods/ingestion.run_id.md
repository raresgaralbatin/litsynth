# ingestion.run_id: content-addressed run id

Stage S0. Status: carded, decision proposed, not signed off. Line numbers refer to commit 8cba422.

## Purpose

A reader of a review must be able to tell which corpus and which settings produced a number,
and two runs with different settings must never share a folder. The run id answers both: it is
computed from the inputs, so the same inputs give the same id on any machine, and it names the
output folder and the caches. Without it, a changed setting would overwrite an earlier result
unnoticed.

## Current state

`DataLoader._digest_run_inputs` (`src/litsynth/ingestion/base.py:304`) hashes these parts with
SHA-256 and keeps the first 12 hexadecimal characters.

| Part | Hashed as | Source |
|---|---|---|
| Source-format settings | bytes | `config/sources/*.yaml` |
| Corpus file | bytes | `data/corpora/`, or the export |
| Three stop lists | bytes | `paths` in the study YAML |
| Preprocessing settings | parsed values | `preprocessing` in the study YAML |
| Every model YAML of the study | file name and parsed values | `config/models/<study>/` |
| Random seed | only if not 42 | `reproducibility.random_seed` |
| spaCy model | only if a fallback would be loaded | `resolve_spacy_model` |
| Methods version | only if not 0 | `src/litsynth/methods.py` |
| Commit of the BERTopic encoder | only if not the reported SPECTER commit | `config/hf_models.yaml` |

The last four parts are conditional so that the reported ids, `65fb1dd7b268` (flow) and
`f8c3cb7fbe18` (wilden), stay valid.

Two values are fixed in code. The length of 12 characters is 48 bits: among 1,000 different runs
the chance that any two collide is about 2 in a billion. The baselines (seed 42, the SPECTER
commit) describe the reported runs and are not settings.

## Candidates

This is a design decision. The candidates were compared by what each one guarantees, not by an
experiment.

| Candidate | For | Against |
|---|---|---|
| **Digest of the inputs plus a hand-counted methods version** (current) | Same inputs, same id, on every machine; a comment in a model YAML changes nothing | Someone must remember to raise the version; anything not listed escapes |
| The above plus the git commit | No code change escapes | Every commit, even to the documentation, gives new ids, so an unchanged result can no longer be found by its id |
| The above plus library versions | Upgrades get new ids | An upgrade gives a new id even when no result changes |
| Time stamp or random id | Never collides | Says nothing about the inputs; the same run gets a new id each time |
| Remove it, name folders by hand | Simplest | Nothing prevents overwriting |

## Proposed decision

**Keep** the principle, an id computed from the inputs plus the methods version, and keep the two
reported ids. Results change: no. It is the only candidate that is stable across machines and still
separates settings.

The present form has gaps (below) and nobody can read from an id what went into it. Stage S1
therefore designs its successor, a readable list of inputs whose hash is the id
(`ingestion.run_inputs`), with these gaps as its requirements. Until then the present form stays as
it is: patching it first would change the scheme twice.

Library versions and the code commit have to be on record in every run. Whether versions also belong in
the id is open: an upgrade that changes nothing should not split one run into two. Stage SU compares
the results before and after its upgrade and decides.

## Known limits

Found by the adversarial review of 2026-12-24 (`../methods-review/stages/S0.md`, objections O1 to
O5, O8 and O9). None of them affects the results of the two reported runs.

- Fixed on 2026-12-24: if the BERTopic encoder could not be loaded, a smaller model was used under
  the same id (O1). The run now stops.
- Fixed on 2026-12-24: a checkout with Windows line endings changed the ids, because the stop lists
  are hashed as bytes (O9). `.gitattributes` prevents the conversion.
- The temporal and diachronic settings and the dataset name are not in the id, although those
  stages write into the run folder and overwrite it (O2).
- BERTopic filters the topic words of every corpus with the flow stop list, which is not part of
  the wilden id (O3).
- The parts are joined without separators. Moving the last words of one stop list to the top of
  the next gives the same id (O4).
- The bibliometrics id is a separate digest and ignores the methods version (O5).
- Library versions are not recorded (O8).

## Tests

| Tier | Test | Gap |
|---|---|---|
| Correctness | `test_wos.py::TestComputeRunId::test_run_id_matches_expected_hash` rebuilds the digest from its parts | |
| Invariants | `TestComputeRunId`, `TestRunIdSeedAndModel` (`test_wos.py`), `tests/ingestion/test_base.py`: each part changes the id, a comment in a model YAML does not; `test_datasets.py`: no Windows line endings in the files hashed as bytes | Moving text between two parts |
| Known structure | Not applicable: nothing is estimated | |
| Regression | `test_datasets.py::test_final_run_ids_reproduce` pins both reported ids | Skipped without the corpora, so also in CI: a changed model YAML passes there |

## Sources

None cited. The card rests on the code and on the S0 evidence.
