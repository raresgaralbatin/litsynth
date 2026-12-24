# Testing

```bash
pytest -q                 # the whole suite
make test-fast            # without the BERTopic and RAG suites
ruff check src tests scripts
```

The tests mirror the package: `src/litsynth/text_mining/cooccurrence.py` is
tested in `tests/text_mining/test_cooccurrence.py`. `pyproject.toml` puts
`src/` on the path, so the tests run from a checkout without installing.

## What a test may depend on

Most tests use synthetic fixtures: a fake spaCy pipeline and a small corpus in
`tests/text_mining/conftest.py`, generated corpora in the RAG and evaluation
tests. Four kinds of tests need something more, and each **skips** with the
reason, never errors, when it is missing:

| Needs | Mechanism | Example |
|---|---|---|
| A Hugging Face model in the local cache | `@pytest.mark.requires_model("all-MiniLM-L6-v2")`, checked in `tests/conftest.py` | BERTopic fits in `test_bertopic_model.py` |
| The data (not versioned) | `pytest.skip` when the corpus or run directory is missing | `test_datasets.py::test_final_run_ids_reproduce`, `test_temporal.py` |
| A finished run | `_require_run_dir()` in `test_temporal.py` checks the directory and the files it reads | temporal tests on run `65fb1dd7b268` |
| An API key | `skipif(not os.environ.get("ANTHROPIC_API_KEY"))` | LLM topic labelling |

**Tests never download models.** Importing `litsynth.rag` sets
`HF_HUB_OFFLINE=1` (the macOS fork-safety module, `litsynth/_fork_safety.py`),
and `huggingface_hub` reads that variable once. Whether a download inside a
test worked would therefore depend on which test imported what first. Fetch the
models once with `litsynth models download`; the `requires_model` marker
skips cleanly otherwise. The reranking test replaces the cross-encoder with a
stub for the same reason.

## Regression checks worth knowing

- **Run identity.** `tests/test_datasets.py` asserts that the configuration and
  corpora on disk still hash to the two reported run ids. A failure means a
  hashed input changed (see [reproducing.md](reproducing.md)).
- **Curation.** `tests/curation/` covers the citation rules, abstract and
  duplicate rules and the ranking on small frames. The full curation was
  checked once against the delivered corpora (byte-identical); repeat that with
  the drivers in `scripts/curation/` after changing a rule.
- **Bibliometrics.** `tests/bibliometrics/` checks reference parsing, the
  frame built from `Paper` records, coupling and co-citation counts, the Salton
  cosine and the search-path link count on a small citation graph whose values
  can be verified by hand. `tests/pipeline/test_bibliometrics.py` holds two
  regression tests: a synthetic Scopus-format corpus (runs in CI; CSVs compared
  as tables, floats to 1e-9) and the flow corpus, whose CSVs must match the
  recorded SHA-256 hashes byte for byte (about a minute, skipped without the
  corpus, left out by `make test-fast`).
- **Stage gate.** `tests/test_check_stage.py` fails if a methods-review stage is marked done
  while its gate is open (`scripts/review/check_stage.py`). The order of pre-registration and
  experiment is checked only where `data/experiments/` exists, so not in CI.
- **BERTopic determinism.** `test_refit_topic_count_within_bounds` refits at
  the same seed and requires the topic count to stay within 3. It does not
  demand equality: c-TF-IDF tie-breaking and outlier reassignment keep a small
  residual nondeterminism even with UMAP and HDBSCAN single-threaded.

## Traps when writing tests

- **Co-occurrence floors.** `ConceptExtractor` derives the effective frequency
  floors from the corpus size during `extract()` and stores them on
  `_eff_min_concept_freq` / `_eff_min_edge_weight`. A test that calls
  `_compute_pmi()` without `extract()` must set both; copy `make_extractor()`
  in `tests/text_mining/test_cooccurrence.py`.
- **pyvis.** `save_outputs()` draws the network only for communities with at
  least five concepts, so on a tiny corpus it writes no HTML. Call
  `_build_pyvis_html(..., min_community_size=1)` directly, inside
  `monkeypatch.chdir(tmp_path)`: pyvis copies its JavaScript into `./lib`
  of the working directory.
- **Data-dependent tests.** Declare the files you need and skip with the
  command that produces them; never let a fresh clone error.

## Continuous integration

`.github/workflows/ci.yml` runs on every push to `main` and every pull request:
`ruff check`, and the test suite on Linux and macOS with Python 3.12 and 3.13, each
with its lock file from `requirements/`. No Hugging Face model is downloaded, so tests
marked `requires_model` skip, and data-dependent tests skip because `data/` is not
versioned. Run the full suite locally, with the models and the data, before changing an
analysis step.
