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

All other files (temporal, diachronic, evaluation, experiments, RAG, LLM,
curation, bibliometrics) do not enter the run id: they configure steps that read
a finished run, or steps before and beside it.

**Known gap:** `reproducibility.random_seed` in `<study>.yaml` is used by the
co-occurrence and BERTopic tracks but is not part of the run id, and neither is
the spaCy model actually loaded when `spacy_model` is missing and a fallback is
used. A run with another seed therefore maps to the same directory, where the
pipeline finds the existing outputs and skips. Until the digest covers them,
change the seed only together with an input that is hashed, or run into a
separate checkout.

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
