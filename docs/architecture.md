# Architecture

litsynth turns a bibliographic export into a curated corpus, then analyses it
in two independent halves: **text mining** of the abstracts and **science
mapping** of the reference lists. A Q&A layer and a dashboard sit on top of the
text-mining outputs.

```mermaid
flowchart LR
    raw["Bibliographic export<br/>(Scopus, Web of Science)"] --> cur["Curation<br/>litsynth.curation"]
    cur --> corpus["Curated corpus<br/>data/corpora/*.csv"]
    corpus --> ing["Ingestion adapter<br/>→ Paper records"]
    ing --> pre["Preprocessing<br/>→ ProcessedCorpus"]
    pre --> A["A · Co-occurrence<br/>concept network"]
    pre --> B["B · BERTopic"]
    pre --> C["C · NMF / LDA / LSA"]
    A & B & C --> T["Temporal analysis<br/>and concept drift"]
    A & B & C --> X["Paper index,<br/>method agreement"]
    B --> Q["Q&A (RAG)<br/>CLI · widget · dashboard"]
    corpus --> bib["Bibliometrics<br/>coupling · co-citation · main path"]
```

This page describes the present code. The methods review questions all of it, the structure included
([methods-review/README.md](methods-review/README.md), "Nothing is given").

## Design principles

1. **One schema between ingestion and analysis.** Every source adapter maps its
   rows to the `Paper` model (`litsynth.ingestion.base`); every analysis reads
   `Paper` records or the `ProcessedCorpus` built from them, never a source
   format.
2. **Configuration, not constants.** Every parameter that can change a result
   is in a YAML file under `config/`. Code holds algorithms only.
3. **Content-addressed runs.** Outputs go to `data/outputs/<run_id>/`, where
   the run id is a digest of everything that determines the result (below).
4. **New source = one adapter.** Adding a database means one class in
   `litsynth/ingestion/` and one column mapping in `config/sources/`.
5. **Independent tracks.** The analysis tracks share only the canonical data
   and the visualisation layer; none imports another.
6. **Transparent algorithms.** Each step is implemented and documented in the
   code, without opaque wrappers around the core analysis, so that every
   number can be traced to the code that produced it.
7. **Fail loudly.** Missing required fields raise; optional-field problems are
   logged and skipped, never silently dropped.

## Package map

```
src/litsynth/
├── cli.py              the `litsynth` command (click)
├── paths.py            project root, config/ and data/ locations
├── config.py           settings models of a study (paths, preprocessing, seed)
├── datasets.py         dataset registry (config/datasets.yaml)
├── experiments.py      named experiment variants (config/experiments.yaml)
├── hf_models.py        the Hugging Face models named in config/, cache and download
├── ordering.py         one order for tied values on every platform
├── curation/           corpus curation: citation check, journal allow-list,
│                       abstract and duplicate rules, citation ranking
├── ingestion/          Paper schema, DataLoader base, Scopus and WoS adapters,
│                       paper ids
├── preprocessing/      spaCy tokenisation, phrase detection, stop lists
├── text_mining/        Track A co-occurrence, Track B BERTopic, Track C classical,
│                       temporal and diachronic analysis
├── evaluation/         coherence, diversity, stability, interpretability,
│                       cross-model comparison
├── pipeline/           orchestration: full text-mining run, temporal, diachronic,
│                       paper index, bibliometric run
├── bibliometrics/      coupling, co-citation, Leiden clusters, themes, main paths
├── llm/                provider layer (Anthropic, OpenAI, Ollama), Batch-API
│                       extraction, prompts and output schemas
├── rag/                hybrid retrieval, reranking, cited synthesis, BibTeX, widget
├── dashboard/          Streamlit Q&A page
└── visualization/      Plotly / matplotlib / pyvis renderers shared by all parts
```

## Data flow

### Curation

`litsynth.curation` holds the rules that turn a raw export into an analysis
corpus. They are parameterised per study by `config/curation/<study>.yaml`
and run by the drivers in `scripts/curation/`:

| Rule | Module | Flow study | Wilden study |
|---|---|---|---|
| The paper cites the focal author (surname within edit distance, initial pattern, author-less known titles) | `citations` | yes | Scopus selection already guarantees it |
| The journal is on the allow-list (FT50 ∪ ABS ≥ 3 ∪ VHB-Marketing ≥ B ∪ Scopus-Q1 Marketing) | `journals` | yes | no |
| The paper has a real abstract (not a publisher placeholder) | `abstracts` | yes | yes |
| Exact and near duplicates are removed | `duplicates` | yes | yes |
| Rows are ranked by citations (`paper_id` = row number) | `ranking` | yes | yes |

### Ingestion and preprocessing

`DataLoader` subclasses (`ingestion/scopus.py`, `ingestion/wos.py`) read the
corpus with the column mapping from `config/sources/<format>.yaml` and yield
`Paper` records. `Preprocessor` (`preprocessing/pipeline.py`) strips publisher
trailers and structured-abstract headings, tokenises and lemmatises with spaCy,
keeps nouns, proper nouns and adjectives, detects bigrams and trigrams with
gensim `Phrases`, removes the stop lists, and caches the result as a
`ProcessedCorpus` in `data/processed/`.

### Analysis tracks

| Track | Module | Method | Replicates or extends |
|---|---|---|---|
| A · Co-occurrence | `text_mining/cooccurrence.py` | Concept extraction, co-occurrence in a ±5-token window, PPMI weighting, Leiden communities (the medoid partition over 21 seeds), year × community connectivity table | Leximancer in Wilden et al. (2018) |
| B · BERTopic | `text_mining/bertopic_model.py` | SPECTER embeddings → UMAP → HDBSCAN → c-TF-IDF, outlier reassignment | Modern neural topic model |
| C · Classical | `text_mining/classical.py` | NMF (production), LDA and LSA; K chosen by c_v coherence over 5–20 | Baseline topic models |
| D · LLM extraction | `llm/extractor.py` | Structured fields per paper through the Claude Batch API, validated by Pydantic schemas | Novel; run from `notebooks/03d_llm_extraction.ipynb` |

`pipeline/temporal.py` and `text_mining/temporal.py` slice the tracks by year
(connectivity table in the format of Wilden et al., Appendix A5; dynamic
BERTopic; trend charts). `text_mining/diachronic.py` follows how the PPMI
neighbourhoods of the central terms change between periods.
`pipeline/paper_index.py` joins every method's assignment into one table per
paper; `scripts/analysis/method_agreement.py` measures how far the methods
agree (AMI, ARI).

### Bibliometrics

`litsynth.bibliometrics` reads the corpus as `Paper` records through the same
adapter as text mining, numbered with the shared `paper_id`
(`ingestion/paper_ids.py`), and turns them into one table with fixed column
names (`bibliometrics/data.py`). Two fields the `Paper` schema does not carry,
the journal and the database record id, come from the source row under the
column names in `raw_columns` of the study config. It then parses the Scopus
reference strings into canonical keys (with fuzzy deduplication), builds
bibliographic-coupling and co-citation networks per period, clusters them with
Leiden, labels clusters with TF-IDF themes, and extracts main paths
(search-path link count) through the internal citation network. The per-period
run is orchestrated by `pipeline/bibliometrics.py`. Parameters, including the
periods and the per-period thresholds, are in
`config/bibliometrics/<study>.yaml`. Reference parsing reads the Scopus format
only; a corpus from another source raises.

## Run identity

```
run_id = sha256( source-format YAML bytes
               ‖ corpus file bytes
               ‖ stopwords.txt ‖ stopwords_keep.txt ‖ concept_stoplist.txt   (bytes)
               ‖ canonical JSON of the preprocessing settings
               ‖ for each model YAML of the study: file name ‖ canonical JSON
               ‖ "random_seed=N"     only if the seed is not 42
               ‖ "spacy_model=NAME"  only if a fallback model would be loaded
               ‖ "methods_version=N" only if METHODS_VERSION is not 0
               ‖ "embedding_revision=SHA"  only if the BERTopic encoder is pinned to
                                           another model or commit than the reported runs )[:12]
```

Defined in `DataLoader._digest_run_inputs` (`ingestion/base.py`). The model
YAMLs and the preprocessing settings are hashed as parsed values, so editing a
comment there leaves the run id unchanged. The stop lists and the source YAML
are hashed as raw bytes: **any** edit to them, comments included, creates a new
run id. Paths and dataset names are not part of the digest, so moving a file
or renaming a dataset keeps existing runs addressable.

The last four parts are added only when they differ from the setup of the
reported runs (seed 42, configured spaCy model installed, methods version 0,
SPECTER at its pinned commit), so the reported run ids stay valid. The model a run loads is chosen by
`litsynth.config.resolve_spacy_model`, which the digest and both spaCy loaders
share; `run_summary.json` records the seed and the model of every run.

The id identifies the inputs, and the code only through `METHODS_VERSION`
(`src/litsynth/methods.py`). The methods review (`docs/methods-review/`) bumps it
with every decision that changes results through code rather than configuration,
and `docs/methods/register.yaml` records the same number. Any other code change
leaves the id as it is. Preprocessing and Tracks A to C are skipped when their outputs
already exist, so after such a change write to a fresh directory instead of re-running
into an existing one.

The id does not cover everything yet. The temporal and diachronic settings are not in
it, and both stages overwrite their folder on every run. BERTopic filters the topic words
of every corpus with the flow stop list, which is not part of another study's id. The
library versions are not recorded. Stage S1 of the methods review redesigns the id with
these gaps in view (`docs/methods-review/stages/S0.md`, objections O2 to O6).

Hugging Face models are pinned to hub commits in `config/hf_models.yaml`.
`litsynth models download`, the cache check and every load in the package use the
pinned commit, and the BERTopic embedding cache is reused only for the configured
model at that commit. If that model cannot be loaded, the run stops. Six scripts under
`scripts/` still load models without the pin.

## Configuration layout

See [config/README.md](../config/README.md). In short: one study file per
corpus (`config/flow.yaml`, `config/wilden.yaml`) points to that corpus's stop
lists (`config/stopwords/<study>/`) and model settings
(`config/models/<study>/`), and `config/datasets.yaml` binds a dataset name to a
study file, a corpus and a source format.
