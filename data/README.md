# Data

Nothing under `data/` is versioned except this file. Bibliographic exports are
licensed by their databases (Scopus, Web of Science), and everything else here is
either derived from them by the tool or contains their text (abstracts). To
work with the two studies of the project, obtain the exports yourself and place
them as below; the curation then rebuilds the corpora byte for byte
([docs/reproducing.md](../docs/reproducing.md)).

```
data/
├── raw/                 database exports, never modified
├── external/            journal rankings for the curation allow-list
├── corpora/             curated corpora: the input of every run
├── curation/<study>/    curation logs and hand-made curation inputs
├── processed/           caches of the pipeline (Paper records, tokens)
├── outputs/<run_id>/    one directory per run; outputs/bibliometrics/<dataset>_<id>/
├── archive/             read-only copy of the two reported runs
├── benchmark/           benchmark results (scripts/benchmarks/)
├── tuning/              hyperparameter grids (scripts/tuning/)
└── logs/                logs of long script runs
```

## Inputs you provide

| Path | Content | Source |
|---|---|---|
| `raw/flow/Scopus_13.05.2026_Referenced Csikszentmihalyi.csv` | Scopus export, documents referencing Csikszentmihalyi, all fields including references (7,331 records) | Scopus |
| `raw/flow/wos.xls` | Web of Science export of the papers citing Csikszentmihalyi (1975); only for the legacy `flow_wos` dataset | Web of Science |
| `raw/wilden/scopus_secondary_article/<export>.csv` | Scopus export: citing list of the March (1991) record, document type Article, 1991–2016 (4,840 records). Exactly one CSV in this folder. | Scopus |
| `raw/wilden/scopus_advanced_search/`, `raw/wilden/wos_txt/`, `raw/wilden/wos_xls/`, `raw/wilden/wilden_march1991.xlsx` | The alternative exports compared by `scripts/replication/wilden_source_decision.py`; not needed for the runs | Scopus, Web of Science |
| `external/ft50_abs.xlsx` | FT50 list and ABS (AJG) Marketing ranks | Financial Times; Chartered ABS |
| `external/vhb_marketing_2024.csv` | VHB-Rating 2024, Marketing, transcribed from the published PDF | VHB |
| `external/scopus_marketing_q1.csv` | Scopus Marketing journals in quartile Q1 | SCImago Journal Rank |
| `curation/flow/no_abstract_recovery.csv` | **Hand-made.** The 28 records whose Scopus abstract is a placeholder, with the abstract recovered for 16 of them and its source; only text written by the authors or the journal is accepted | Publisher pages |
| `curation/wilden/wilden_appendix_a3.csv` | The 102 publications of the reference study's Appendix A3, parsed from its PDF by `scripts/replication/compare_wilden_to_published.py` | Wilden et al. (2018), online appendix |

The column names of the exports are mapped in `config/sources/`, so another
export with the same format works unchanged.

## Produced by the tool

| Path | Produced by |
|---|---|
| `corpora/csikszentmihalyi_curated_v4.csv` | `scripts/curation/curate_csikszentmihalyi.py` |
| `corpora/wilden_scopus_curated.csv` | `scripts/curation/curate_wilden.py` |
| `curation/<study>/` (except the two hand-made files) | the curation and replication scripts |
| `processed/`, `outputs/` | `litsynth run`, `temporal`, `diachronic`, `index`, `bibliometrics` |
| `benchmark/`, `tuning/`, `logs/` | the scripts in `scripts/benchmarks/`, `scripts/tuning/`, `scripts/robustness/` |

## Notes on the delivered data of the 2026 study

- The summary files written before the reorganisation (December 2026) record
  the paths of that time: `run_summary.json` names `config/base.yaml` and
  `data/raw/csikszentmihalyi_source_enhanced/…`, the curation summaries name
  `data/raw/…` and `data/curation/…` without the study folder. The content is
  unchanged; only files were moved. The run ids do not depend on paths.
- `data/processed/embeddings_specter.npy` is a shared cache of the most recent
  BERTopic fit on any corpus. Each run's own embeddings are in
  `outputs/<run_id>/bertopic/embeddings.npy`; use those.
