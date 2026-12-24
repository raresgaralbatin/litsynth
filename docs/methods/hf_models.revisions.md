# hf_models.revisions: pinned Hugging Face models

Stage S0. Status: carded, decision proposed, not signed off. Line numbers refer to commit 8cba422.

## Purpose

The topic map rests on the vectors of a pretrained model. A model name on Hugging Face points to a
repository whose content can change, so a name alone does not say which weights were used. A pin
fixes the exact commit. Without it, the same command could give another topic map next year, and
nothing in the output would show why.

## Current state

`config/hf_models.yaml` maps each model to a 40-character commit id. `pinned_revisions`
(`src/litsynth/hf_models.py:56`) rejects branch and tag names, because those can move.

| Model | Used for | Pinned commit | Date |
|---|---|---|---|
| `allenai-specter` | BERTopic embeddings, Q&A queries | `2c68eec` | 2025-03-06 |
| `all-MiniLM-L6-v2` | fallback of the Q&A query encoder; for BERTopic no longer used since 2026-12-24 | `1110a24` | 2026-06-01 |
| `ms-marco-MiniLM-L-6-v2` | Q&A reranking | `233902d` | 2026-08-09 |

The package passes the pin at every load: BERTopic (`bertopic_model.py:394`), the Q&A query encoder
and its fallback (`rag/retriever.py:214`, `:220`), the reranker (`:242`) and
`litsynth models download`. The embedding cache is reused only for the configured model at its
pinned commit. The commit enters the run id when it differs from the reported one
(`ingestion.run_id`).

**Did the reported runs use these commits?** Very likely, but it was not recorded. The embedding
files of both runs name `allenai-specter` and carry no revision, because they predate the field.
The pinned commit was the head of the repository on 2026-12-10 and is older than the runs, and its
message describes a change to the model page, not to the weights.

## Candidates

This is a design decision. The candidates were compared by what each one guarantees, not by an
experiment.

| Candidate | For | Against |
|---|---|---|
| **Commit id per model, in one file** (current) | Exact, readable, one place to change; needs no storage | Depends on the hub keeping the commit |
| Model name only (before S0) | Nothing to maintain | The weights can change unnoticed |
| Copy of the weights in the project or on Zenodo | Works if the hub disappears | Large files to store; the licence of each model must allow it |
| Checksum of the weight files | Proves the bytes, whatever the source | Does not say where to get them |
| Remove it: use a model without weights (TF-IDF) | No dependency | A different method; belongs to stage S6 |

## Proposed decision

**Keep** the commit ids in one file. Results change: no. Archiving the weights is worth deciding
again for the release (S12b), when long-term access starts to matter.

The remaining gaps are closed where the code is reworked anyway: the scripts in S3, the Q&A part in S11.

## Known limits

Found by the adversarial review of 2026-12-24 (`../methods-review/stages/S0.md`, objections O1, O6
and O8). None of them affects the results of the two reported runs.

- Fixed on 2026-12-24: if SPECTER could not be loaded, for any reason, BERTopic continued with
  MiniLM and only logged a warning (O1). The run now stops.
- Six scripts in `scripts/tuning`, `scripts/benchmarks` and `scripts/robustness` load models
  without the pin (O6).
- The Q&A part accepts stored vectors by document count and the first ten ids, and does not
  compare the model or its revision (O6).
- The run id looks for the pin file next to the study's model settings, the loaders look in
  `config/`. In the standard layout both are the same file (O6).

## Tests

| Tier | Test | Gap |
|---|---|---|
| Correctness | `test_hf_models.py`: short names, full commit ids only, no file means no pins | |
| Invariants | `test_every_configured_model_is_pinned`; `test_bertopic_model.py::TestEmbeddingCacheIdentity`: another model or revision is not reused; `TestEncoderLoading`: BERTopic loads the configured model at its pinned commit or stops | The same test for the Q&A loaders (S11) |
| Known structure | Not applicable: nothing is estimated | |
| Regression | `test_reported_embedding_pin_matches_run_id_constant` | |

## Sources

None cited. The commit dates come from the hub's commit histories, read on 2026-12-10
(`config/hf_models.yaml`).
