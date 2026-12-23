# Getting started

This page takes you from a fresh clone to a finished run and the corpus Q&A.
It assumes Python 3.12; the locked environment takes about 3 GB of disk space.
Python 3.13 works too ([requirements/README.md](../requirements/README.md)).

## 1. Install

```bash
git clone https://github.com/raresgaralbatin/litsynth.git && cd litsynth
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements/lock.txt      # Linux: requirements/lock-linux.txt
pip install --no-deps -e .
```

`make install` does the same. `requirements/lock.txt` is the exact
environment of the reported runs, including the spaCy models; see
[requirements/README.md](../requirements/README.md). The package is installed
in editable mode because litsynth reads `config/` and `data/` from the
repository it is installed from (`src/litsynth/paths.py`). To point it at
another project directory, set `LITSYNTH_ROOT`.

**macOS, `ModuleNotFoundError: No module named 'litsynth'` after the install.**
Python 3.12 skips `.pth` files that carry the macOS "hidden" flag, and the
editable install is such a file. When the repository is in a folder that
iCloud Drive syncs (Desktop and Documents, if that option is on), iCloud sets
the flag on every file inside a folder whose name starts with a dot, such as
`.venv`, and sets it again a few seconds after it is cleared. Keep the
environment outside iCloud and link it into the repository:

```bash
python3.12 -m venv ~/.venvs/litsynth && ln -s ~/.venvs/litsynth .venv
```

(An existing `.venv` can be moved there with `mv .venv ~/.venvs/litsynth`
before the `ln -s`.) Outside iCloud, a flag left by a copied file can be
cleared once with `chflags nohidden .venv/lib/python3.12/site-packages/*.pth`.

## 2. Download the embedding models

The text-mining pipeline, the Q&A and some tests use Hugging Face models
(sentence encoders and a cross-encoder). The models are downloaded once, into
the standard Hugging Face cache:

```bash
litsynth models list        # the models named in config/, and whether each is cached
litsynth models download    # download every missing one
```

Everything else runs offline: the dashboard and the tests never download.

## 3. Get the data

Bibliographic exports are licensed (Scopus, Web of Science), so the repository
contains no data. [data/README.md](../data/README.md) lists the expected files
and where each comes from. For the two studies of the project:

1. Export the citing literature from Scopus into `data/raw/<study>/`.
2. Curate it into the analysis corpus:
   ```bash
   python scripts/curation/curate_csikszentmihalyi.py    # -> data/corpora/csikszentmihalyi_curated_v4.csv
   python scripts/curation/curate_wilden.py              # -> data/corpora/wilden_scopus_curated.csv
   ```
   Both scripts read their rules from `config/curation/<study>.yaml`;
   `curate_csikszentmihalyi.py --dry-run` prints the funnel without writing anything.

`litsynth datasets` lists the registered corpora, the run id their current
inputs map to, and whether that run's outputs exist.

## 4. Run the analyses

```bash
litsynth run flow                 # text mining: co-occurrence, NMF/LDA/LSA, BERTopic
litsynth run flow --only-fast     # ingestion, preprocessing, co-occurrence and classical only
litsynth temporal flow            # connectivity table, dynamic topics, trend charts
litsynth diachronic flow --no-llm # concept drift of the central terms
litsynth index flow               # per-paper tables of every method, method agreement
litsynth bibliometrics flow       # bibliographic coupling, co-citation, main paths
```

Every text-mining run writes to `data/outputs/<run_id>/`. The run id is a hash
of the inputs and the configuration, so a changed stop list or model setting
never overwrites an earlier run ([architecture.md](architecture.md#run-identity)).
`litsynth runs list` shows the runs on disk; `litsynth runs show <run_id>`
shows one. [outputs.md](outputs.md) explains every file.

## 5. Ask the corpus

The Q&A retrieves papers with BM25 and a dense encoder combined, reranks them
with a cross-encoder and writes an answer with citations. Without an API key it
returns the retrieved papers and a templated answer (no cost).

```bash
litsynth ask "How is flow measured in consumer research?" --year 2015-
litsynth ask "..." --llm                 # real synthesis; needs an API key
litsynth ask "..." --bibtex refs.bib     # also export the retrieved papers
litsynth dashboard                       # the same in the browser, http://localhost:8501
```

The dashboard needs six more packages:
`pip install -r requirements/lock-dashboard.txt`.

In a notebook: `from litsynth.rag.widget import RagWidget; RagWidget()`
(see `notebooks/06_rag_examples.ipynb`).

For real synthesis, copy `.env.example` to `.env` and set the key of the
provider you use (Anthropic, OpenAI or a local Ollama). In the dashboard, set
`RAG_USE_LLM=1` before launching.

## 6. Docker (optional)

The image contains the locked environment, the code and the configuration;
`data/` stays on the host.

```bash
docker compose build
docker compose run --rm litsynth models download   # once, into a persistent volume
docker compose up dashboard                         # http://localhost:8501
docker compose run --rm litsynth run flow
```

The image uses CPU-only PyTorch on Linux. Floating-point results of the
stochastic models can differ slightly from the macOS runs that produced the
reported run ids ([reproducing.md](reproducing.md)).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `No module named 'litsynth'` on macOS | The `.pth` file is hidden; keep `.venv` outside iCloud Drive (section 1). |
| Log warning that `en_core_web_lg` is not installed | The run falls back to a smaller spaCy model and will not reproduce the reported results. The spaCy models come with `requirements/lock.txt`; install from the lock, not from `pyproject.toml` alone. |
| A test or the dashboard reports a missing Hugging Face model | `litsynth models download` |
| `litsynth ask` returns `[MOCK SYNTHESIS]` | Pass `--llm` and set the API key in `.env`. |
| `Unknown dataset` | `litsynth datasets` lists the valid names; new corpora are added in `config/datasets.yaml`. |
