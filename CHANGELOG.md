# Changelog

## Unreleased

### Methods review
- `scripts/review/check_stage.py` checks the gate of a review stage: no blank section, a dated
  sign-off, a decision and a card for every method, and every experiment pre-registered in an
  earlier commit of its own. A test applies it to every stage marked done.
- The review protocol has a fixed session report and an id convention for experiments.
- First two method cards, `ingestion.run_id` and `hf_models.revisions` (stage S0), with the
  objections of an adversarial review. Both are kept. Stage S0 was signed off on 2026-12-24.
- Every stage now starts with an exploration step and logs its ideas ("Goal and mandate of every
  stage" in `docs/methods-review/README.md`).
- Nothing in the present design is taken as given any more. Every stage file lists what it takes for
  granted, and the gate fails until each point has an answer. On a tie, the current default no longer
  wins. Finished stages can be reopened. Defects are repaired after the choice of method, not before.
- New stage SB (blueprint) before S1 and three structure checkpoints. S5 is now an open contest of every
  kind of method that finds themes, and S6 takes the best further. This reverses decision D4, which
  had put the alternatives to BERTopic off until after v1.0.
- The search for alternatives has no upper limit, and every candidate that can be run is tested. The
  gate fails while a candidate found has no outcome. S3 plans the statistics for many candidates.
- New in the plan: a readable list of run inputs with `litsynth diff` (S1), a small open corpus run in
  CI (S1), a comparison with other tools on corpora with known answers (S3, S7), time and memory
  targets (S3), a flag for corpora without clear structure (SC), replayable edits by the researcher
  (S12a), and a PyPI package with a tutorial from 0.4.0 on.

### Fixed
- If the BERTopic encoder cannot be loaded, the run stops. Before, it continued with a smaller model
  under the same run id and logged only a warning.
- The evaluation tests no longer write into the folder of a real run.
- `.gitattributes` keeps Git from converting the line endings of files that are part of the run id.
- Documentation and docstrings that promised more than the run id covers. No reported result changes.

## 0.3.0 (2026-12-24): first public pre-release

The first release of the public repository, and the start of the staged methods review
toward v1.0 (`docs/methods-review/`). The reported run ids are unchanged.

### Public repository
- The history was cleaned before publication; what was removed is listed under "S0b in short"
  in `docs/methods-review/README.md`.
- Continuous integration on Linux and macOS with Python 3.12 and 3.13.
- `requirements/lock-linux.txt` and `requirements/lock-macos-py313.txt`, with the versions of
  `lock.txt`; a test keeps them in step.
- CONTRIBUTING, GOVERNANCE, a code of conduct, issue templates, and `AGENTS.md` for coding agents.
- Fixed: the Docker build failed because `.dockerignore` left out `LICENSE`.
- Fixed: no lock file contained Streamlit, so `litsynth dashboard` could not start. Its packages
  are pinned in `requirements/lock-dashboard.txt`, which the Docker image installs too.
- Fixed: where values tied, rankings depended on the processor: the vocabulary of the topic models,
  top words, neighbours, cluster labels and representative papers. Every platform now gives the
  order of the reported runs (`litsynth.ordering`). No reported result changes.

### Methods review

- Licence: MIT (`LICENSE`), agreed by both authors.
- Hugging Face models pinned to hub commits (`config/hf_models.yaml`); downloads,
  cache checks and all loads use the pin.
- `litsynth.methods.METHODS_VERSION` and the run-id parts `methods_version` and
  `embedding_revision`, appended only when they differ from the reported runs.
- The BERTopic embedding cache is reused only for the configured model at its
  pinned commit.
- Method register `docs/methods/register.yaml`, checked by `tests/test_methods.py`.
- Strategy review (`docs/methods-review/strategy/`): positioning, v1.0 capabilities
  and a revised stage order with new stages S0b (go public), SC (output contracts),
  S12a (interfaces) and S12b (release), signed off 2026-12-23. The register gains the
  corresponding steps.
- New stage SU before S2a: dependency upgrade and Python 3.14, with a before/after comparison.

## 0.2.0 (unreleased): one package for both halves

The project-study code reorganised as an installable package. The reported
run ids (`65fb1dd7b268`, `f8c3cb7fbe18`) and the curated corpora are unchanged.

### Structure
- Package `litsynth` in `src/` layout with a `litsynth` command replacing the
  scripts `run_pipeline.py`, `run_wilden_pipeline.py`, `run_temporal.py`,
  `run_diachronic.py`, `build_paper_topic_index.py` and `streamlit_launch.py`.
- The bibliometric notebook (coupling, co-citation, main paths) ported to
  `litsynth.bibliometrics` with unchanged algorithms and outputs;
  `litsynth bibliometrics DATASET`.
- Curation rules moved from the scripts into `litsynth.curation`, configured per
  study in `config/curation/`.
- Configuration grouped per study: `config/{flow,wilden}.yaml`,
  `config/models/<study>/`, `config/stopwords/<study>/`; datasets registered in
  `config/datasets.yaml`.
- Scripts grouped by purpose (`curation`, `replication`, `tuning`, `robustness`,
  `benchmarks`, `analysis`, `figures`).
- Documentation in `docs/`.
- Locked environments in `requirements/`; continuous integration (ruff and
  pytest); Dockerfile and Compose file; Makefile; pre-commit hooks.
- `LITSYNTH_ROOT` to point the package at another project directory.
- `litsynth models list | download` for the Hugging Face models named in the
  configuration; tests never download and skip when a model is missing.

### Bibliometrics reads Paper records
- `litsynth.bibliometrics` reads the corpus through the dataset's adapter as
  `Paper` records (numbered by `litsynth.ingestion.paper_ids.numbered_papers`)
  instead of reading the Scopus CSV itself; the ten Scopus column names in its
  config are gone. Journal and record id, which the `Paper` schema does not
  carry, come from `Paper.raw` under `raw_columns` in the study config.
- The per-period run moved to `litsynth.pipeline.bibliometrics`, beside the
  text-mining runner.
- Every CSV and figure of `litsynth bibliometrics flow` is byte-identical to
  before; two regression tests keep it so (`tests/pipeline/`). The
  bibliometric output id now also digests the source-format YAML, so it differs
  from the ids of earlier `litsynth bibliometrics` runs.

### Fixed
- Scopus adapter: `Paper.references` split the reference cell on every "; ",
  but "; " also separates the authors inside one reference, so the flow
  corpus's 172,831 references became 384,274 fragments. A reference now ends
  only at "(YYYY); ". Nothing used `Paper.references` before the bibliometric
  half; cached `papers_*.parquet` files still hold the old split.
- Run identity: the seed and a spaCy fallback model were not part of the run
  id, so a run with another seed, or on a machine without the configured spaCy
  model, wrote into the directory of the original run. Both now enter the run
  id when they differ from the reported runs (seed 42, configured model
  installed), which keep their ids; `run_summary.json` records both. A spaCy
  model that is installed but fails to load now raises instead of silently
  falling through to the next candidate.
- Q&A: the retriever read the shared embedding cache, which holds the
  embeddings of whichever corpus BERTopic last ran on, so it failed on the other
  corpus; and it checked only the document count, which another corpus of equal
  size would pass. It now reads the run's own embeddings and checks the corpus
  fingerprint.
- BERTopic: the logged outlier count before reassignment counted topics, not
  documents (dead code, removed).
- Removed unused, partly incorrect code paths found by the linter
  (word-weight placeholder in the topic plots, unused variables).
- Notebooks picked the most recent run on disk (which could be the other
  study) and used a settings field that no longer existed; they now select the
  dataset by name.
- The lock file contained an absolute path to a local checkout.

## project-study-final (13 September 2026)

State of the code at the submission of the project study (git tag
`project-study-final`).
