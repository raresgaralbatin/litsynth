# litsynth

**Reproducible, transparent computational literature reviews.** litsynth takes
a bibliographic export of the papers that cite a focal work and maps the
research that grew out of it: which themes the papers write about, how the
themes connect and change over time, and which citation clusters and main paths
structure the field. Every step is open code with its parameters in
configuration files, and every result is stored under an identifier derived
from its inputs.

It started as a replication of the quantitative literature review of
Wilden et al. (2018), which used BibExcel, Gephi and the proprietary text-mining
tool Leximancer. litsynth uses documented, open methods in their place
and adds neural topic models, temporal analysis and a question-answering
interface over the corpus.

## What it does

- **Corpus curation:** checks that each paper really cites the focal author
  (tolerant to the many spellings in reference strings), restricts the corpus
  to a journal allow-list, recovers or drops placeholder abstracts, removes
  near-duplicates, and logs every dropped paper with its reason.
- **Text mining, three independent tracks:**
  - A: a concept co-occurrence network (PPMI, Leiden communities), an open,
    documented alternative to Leximancer's concept maps;
  - B: BERTopic on SPECTER embeddings;
  - C: NMF, with LDA and LSA for comparison.

  A fourth track extracts structured fields per paper with an LLM (Batch API).
- **Change over time:** a year × theme connectivity table in the format of the
  reference study, dynamic topics, and the drift of the central concepts'
  neighbourhoods between periods.
- **Science mapping:** bibliographic coupling and co-citation networks per
  period with Leiden clusters and TF-IDF themes, and main-path analysis of the
  internal citation network.
- **Evaluation:** coherence, diversity, seed stability, and agreement between
  the methods (AMI, ARI); benchmarks of six sentence encoders, Top2Vec, CTM and
  seven tokenisers.
- **Corpus Q&A:** hybrid retrieval (BM25 and SPECTER, reciprocal-rank fusion,
  cross-encoder reranking) with cited answers, from the command line, a
  notebook widget or a Streamlit page. Without an API key it returns the
  retrieved papers.

## Case studies

| Study | Focal work | Corpus | Final run |
|---|---|---|---|
| [Flow theory](docs/studies/flow.md) | Csikszentmihalyi (1975), *Play and intrinsic rewards* | 1,925 papers in leading business and marketing journals, 1984–2026 (Scopus, curated from 7,331) | `65fb1dd7b268` |
| [Exploration and exploitation](docs/studies/wilden.md) | March (1991), replicating Wilden et al. (2018) | 4,709 articles, 1991–2016 (Scopus) | `f8c3cb7fbe18` |

## Quick start

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements/lock.txt     # Linux: requirements/lock-linux.txt
pip install --no-deps -e .
litsynth models download                 # sentence encoders and reranker, once

litsynth datasets                        # registered corpora and their run ids
litsynth run flow                        # text-mining pipeline -> data/outputs/<run_id>/
litsynth bibliometrics flow              # coupling, co-citation, main paths
litsynth ask "How is flow measured in consumer research?"
litsynth dashboard                       # the Q&A in the browser (needs requirements/lock-dashboard.txt)
```

The bibliographic data is licensed and not part of this repository:
[data/README.md](data/README.md) lists what to export and where to put it.
[docs/getting-started.md](docs/getting-started.md) covers installation
(including Docker) and every command in detail.

| Command | Purpose |
|---|---|
| `litsynth run DATASET` | Ingestion, preprocessing and the three topic-modelling tracks |
| `litsynth temporal DATASET` | Connectivity table, dynamic topics, trend charts |
| `litsynth diachronic DATASET` | Drift of the central concepts between periods |
| `litsynth index DATASET` | Per-paper table of every method's assignment |
| `litsynth bibliometrics DATASET` | Bibliographic coupling, co-citation and main-path analysis |
| `litsynth ask QUESTION` / `litsynth dashboard` | Question answering over the corpus |
| `litsynth runs list \| show` | Inspect the runs on disk |
| `litsynth datasets` / `litsynth models list \| download` | Registered corpora; Hugging Face models |

## Status

Version 0.3.0 is a pre-release. The code and the two reported runs are complete, but every
method is being reviewed before v1.0, and defaults may change. Finished so far: the setup (S0)
and the move to this public repository (S0b). The [methods review](docs/methods-review/README.md)
lists the stages and their state.

## Repository layout

```
├── src/litsynth/      the package (architecture: docs/architecture.md)
├── config/            every parameter, per study (config/README.md)
├── scripts/           curation, replication, tuning, robustness and benchmark studies (scripts/README.md)
├── notebooks/         walk-throughs of each stage, calling the package
├── tests/             pytest suite, mirroring src/
├── docs/              documentation
├── requirements/      locked environments of the reported runs
└── data/              not versioned (data/README.md)
```

## Documentation

| | |
|---|---|
| [Getting started](docs/getting-started.md) | Installation, data, first run, Q&A, Docker |
| [Architecture](docs/architecture.md) | Design principles, package map, data flow, run identity |
| [Outputs](docs/outputs.md) | Every file a run writes |
| [Reproducing the results](docs/reproducing.md) | Environment, run ids, curation, re-deriving a run |
| [Testing](docs/testing.md) | Test tiers, markers, continuous integration |
| [Glossary](docs/glossary.md) | Terms from topic modelling, bibliometrics and the two studies |
| [Methods review](docs/methods-review/README.md) | The ongoing review of every method toward v1.0: protocol, stages, decisions |

## Authors

Developed in a project study at the Technical University of Munich (summer
2026) by **Rares Garalbatin** (curation, text mining, temporal analysis, Q&A)
and **Tobias Wolf** (bibliometric analysis: coupling, co-citation and main-path
analysis).

## Contributing

Bug reports, questions and pull requests are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md),
[GOVERNANCE.md](GOVERNANCE.md) and the [code of conduct](CODE_OF_CONDUCT.md). Coding agents
start with [AGENTS.md](AGENTS.md).

## Citing

See [CITATION.cff](CITATION.cff). The methods build on:

- Wilden, R., Hohberger, J., Devinney, T. M., & Lavie, D. (2018). *Revisiting
  James March (1991): Whither exploration and exploitation?* SSRN working
  paper 3266456.
- Csikszentmihalyi, M. (1975). Play and intrinsic rewards. *Journal of
  Humanistic Psychology*, 15(3), 41–63.
- March, J. G. (1991). Exploration and exploitation in organizational
  learning. *Organization Science*, 2(1), 71–87.
- Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based
  TF-IDF procedure. arXiv:2203.05794.
- Röder, M., Both, A., & Hinneburg, A. (2015). Exploring the space of topic
  coherence measures. *WSDM '15*, 399–408.

## License

MIT ([LICENSE](LICENSE)), agreed by both authors in December 2026.

Two dependencies are licensed under the GNU GPL: `leidenalg` (GPL-3.0-or-later) and
`python-igraph` (GPL-2.0-or-later). litsynth imports them but does not include
them, so its own code stays MIT. Whoever redistributes litsynth together with
those packages, for example as a Docker image, must also meet the GPL-3.0 terms
for that combined distribution.
