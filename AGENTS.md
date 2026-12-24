# AGENTS.md

Rules for coding agents (and people) who change litsynth. The overview is in
[README.md](README.md), the design in [docs/architecture.md](docs/architecture.md).

litsynth maps the literature that cites a focal work: curation, text mining, temporal
analysis and citation networks. It extends the review method of Wilden et al. (2018). Its
claim is transparency, so an unexplained number or an undocumented step is a defect.

## Commands

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements/lock.txt          # Linux: requirements/lock-linux.txt
pip install --no-deps -e .
pytest -q                                     # must pass; tests without data or models skip
ruff check src tests scripts                  # must pass
litsynth datasets                             # registered corpora and their run ids
```

## Design principles

These describe the present code. The methods review may replace any method, library or structure
("Nothing is given" in [docs/methods-review/README.md](docs/methods-review/README.md)). Outside a review
stage, keep to them. Principles 3, 6 and 7 are the purpose of the tool and stay.

1. **Schema first.** The `Paper` model (`src/litsynth/ingestion/base.py`) is the only
   contract between ingestion and analysis. Every adapter maps to it, every module reads from it.
2. **Config-driven.** Hyperparameters live in YAML under `config/`, never in code. Each value
   carries a comment with its reason.
3. **Reproducible.** Outputs go to `data/outputs/{run_id}/`. The run id is a digest of the
   corpus, the source YAML, the stop lists, the preprocessing settings and the model settings.
4. **Source-agnostic.** A new data source is one new adapter in `src/litsynth/ingestion/`.
   Nothing downstream changes.
5. **Modular.** Modules share only the schema and the visualization layer.
6. **Transparent.** Every algorithm step is documented inline, with no opaque wrappers around
   the analysis logic.
7. **Fail loudly.** Raise on missing required fields; log and skip optional ones. Never hide a
   data-quality problem or fall back silently.

## Do not break the run ids

The reported runs are `65fb1dd7b268` (flow) and `f8c3cb7fbe18` (wilden).

- `config/sources/*.yaml` and `config/stopwords/**` are hashed **as bytes**: even a changed
  comment or a trailing space changes every run id. Do not reformat them.
- `tests/test_datasets.py` pins the ids, but skips without the licensed corpora. If you touch
  a hashed input, say so in the pull request.
- Results change only through the methods review
  ([docs/methods-review/README.md](docs/methods-review/README.md)): the experiment is
  pre-registered in its own commit, and a new default gets a new run id and a before/after
  report. A defect is noted in the stage that owns the part. It is fixed at once only if it could
  silently falsify evidence, lose data or block work, with a regression test.

## Methods and evidence

- Never tune and evaluate on the same metric and data. Do not compare c_v coherence across
  different numbers of topics. Do not merge metrics into one weighted score.
- Every method change ships with a test whose result can be checked by hand and a test of an
  invariant.
- Cite only sources listed in `docs/methods-review/REFERENCES.md`, or add the source there
  after checking it against the original.
- `docs/methods/register.yaml` lists every method step with its code and settings.

## Code conventions

- Type hints everywhere, a docstring on every public class and method, `pathlib.Path` for files.
- Pydantic v2 for external data and settings, dataclasses for internal results.
- Every stochastic step takes a seed from the configuration.
- Rank values with `platform_stable` (`src/litsynth/ordering.py`) before `argsort` or a pandas sort on
  one column. The default sort orders ties differently on Intel/AMD and on Apple silicon, and so
  does the `max_features` option of scikit-learn's vectorizers.
- Paths come from `litsynth.paths`. Column names of a source go in `config/sources/`.
- Tests mirror `src/litsynth/` and never download models: use the `requires_model` marker.
- Notebooks call the package and contain no logic. Commit them without outputs.
- spaCy for tokenization, not NLTK. Parquet, `.npy` and JSON for storage, never pickle.
- LLM features are opt-in, log model and prompt version, and use the Batch API for bulk work.

## Commits

- Never add an agent or AI tool as author or co-author (no `Co-Authored-By` line). The use of AI is
  stated in [CONTRIBUTING.md](CONTRIBUTING.md#ai-assistance) and in the pull request.

## Data

Bibliographic exports are licensed (Scopus, Web of Science). Never commit anything from
`data/`, and never paste abstracts into code, tests, notebooks, issues or commit messages.
Test fixtures use invented papers.
