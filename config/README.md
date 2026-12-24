# Configuration

Every parameter that can change a result lives here; the code holds none.
Relative paths in these files are resolved against the project root.

```
config/
├── datasets.yaml           dataset name → study file, corpus, source format, loader
├── flow.yaml               study settings: paths, preprocessing, seed
├── wilden.yaml
├── sources/                column mapping of each export format (Scopus, Web of Science)
├── stopwords/<study>/      stop lists of a study (general list, keep-list, concept list)
├── models/<study>/         settings of the three text-mining tracks
│   ├── cooccurrence.yaml
│   ├── classical.yaml
│   └── bertopic.yaml
├── curation/               curation rules per study, and the work titles of the citation check
├── bibliometrics/          coupling, co-citation and main-path settings per study
├── temporal.yaml           connectivity table, dynamic BERTopic windows, trend charts
├── diachronic.yaml         concept-drift windows and central terms
├── evaluation.yaml         coherence metrics and the model-comparison weights
├── experiments.yaml        seeds and grids of the tuning, stability and benchmark scripts
├── hf_models.yaml          pinned hub commit of every Hugging Face model in use
├── llm_extraction.yaml     Track D: model, Batch API and output fields
└── rag.yaml                Q&A retrieval, reranking and synthesis
```

## Which files define a run

A run id is a digest of the corpus and of these inputs
([docs/architecture.md](../docs/architecture.md#run-identity)):

| Input | Hashed as | Editing a comment |
|---|---|---|
| `sources/<format>.yaml` | raw bytes | **changes the run id** |
| `stopwords/<study>/*.txt` | raw bytes | **changes the run id** |
| preprocessing section of `<study>.yaml` | parsed values | no effect |
| `models/<study>/*.yaml` | parsed values | no effect |
| `random_seed` in `<study>.yaml` | its value, only if not 42 | no effect |
| pin of the BERTopic encoder in `hf_models.yaml` | the commit, only if not the reported SPECTER commit | no effect |
| `METHODS_VERSION` (`src/litsynth/methods.py`) | its value, only if not 0 | — |

All other files (temporal, diachronic, evaluation, experiments, RAG, LLM,
curation, bibliometrics) do not enter the run id: they configure steps that read
a finished run, or steps before and beside it. The temporal and diachronic stages
write into the run folder all the same, so a changed `temporal.yaml` or
`diachronic.yaml` overwrites their earlier output under the same id.

`reproducibility.random_seed` in `<study>.yaml` (used by UMAP in BERTopic, the
NMF, LDA and LSA initialisation and Leiden) enters the run id when it is not 42,
the seed of the reported runs. The spaCy model enters it when `spacy_model` is
not installed and a model from `spacy_fallback_models` is loaded instead.
`hf_models.yaml` pins every Hugging Face model to a hub commit (the download, the
cache check and every load in the package use it); the BERTopic encoder's commit
enters the run id when it differs from the one the reported runs used. If that
encoder cannot be loaded, the run stops. `METHODS_VERSION` counts
result-changing changes to method code made by the methods review
(`docs/methods-review/`) and enters the run id once it is not 0. All four rules
leave the reported run ids unchanged.

The headers of the stop lists still name the paths these files had when they
were built (`scripts/build_stopwords.py`, `src/preprocessing/…`). They are left
as they are on purpose: correcting a comment would change the run ids of the
reported results. The generator is now `scripts/preprocessing/build_stopwords.py`.

## Adding a study

1. Put the curated corpus in `data/corpora/` (or add curation rules in
   `curation/<study>.yaml` and a driver in `scripts/curation/`).
2. Derive the study's stop lists with `scripts/preprocessing/build_stopwords.py`
   into `stopwords/<study>/`, and copy `models/flow/` to `models/<study>/`.
3. Copy `flow.yaml` to `<study>.yaml` and point its paths at the files above.
4. Register the dataset in `datasets.yaml`. `litsynth datasets` should now list
   it with its run id, and `litsynth run <study>` runs it.

A new export format additionally needs a column mapping in `sources/` and, if
the format is not Scopus or Web of Science, an adapter class in
`src/litsynth/ingestion/`.
