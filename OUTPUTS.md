# Computational research-synthesis pipeline — output guide

This is a guide to the contents of the run folders.

---

## Current runs

| Folder | Dataset | Source | Analysed | Year range |
|---|---|---|---|---|
| `acb63d619148/` | **Flow** (Csikszentmihalyi 1975) — WoS, first export | `data/raw/wos.xls` | 477 abstracts (from 544 raw) | 1976–2026 |
| `170311ea6f5a/` | **Wilden** (March 1991) replication — WoS enhanced | `data/raw/wilden_source_enhanced/` (6 .txt files) | 4,796 abstracts (from 5,111 raw) | 1991–2016 |
| `4c3f7a8047df/` | **Csikszentmihalyi (curated)** — Scopus, filtered per supervisor's criteria | `data/raw/csikszentmihalyi_source_enhanced/csikszentmihalyi_curated.csv` | **1,860 abstracts (from 7,331 raw)** | 1978–2026 |

Run the pipeline: `python scripts/run_pipeline.py --dataset {flow|wilden|csikszentmihalyi}`

---

## Curation of the Csikszentmihalyi dataset (`4c3f7a8047df`)

The raw Scopus export of papers citing Csikszentmihalyi (1975) contained
**7,331 records**. Two filters were applied per supervisor's instruction;
both must pass for a paper to be kept:

1. **Citation check** — paper must actually cite at least one work by
   Mihaly Csikszentmihalyi (case-insensitive regex search inside the
   `References` column, matching spelling variants).
2. **Journal quality filter** — paper's `Source title` must be in the union
   of four rankings (155 unique journals total):
   - FT50 (50 journals; `data/ft50_abs.xlsx`)
   - ABS Marketing 2024 with rank ≥ 3 (20 journals; same file)
   - VHB Marketing 2024 with rank A+/A/B (97 journals; transcribed to `data/curation/vhb_marketing_2024.csv`)
   - Scopus Marketing Q1 (57 journals; from SCImago export at `data/curation/scopus_marketing_q1.csv`)

**Drop accounting (5,471 papers dropped):**

| Reason | Count |
|---|---|
| Paper cited Csik but its journal isn't in any of the four allowlists | 5,111 |
| Neither cited Csik nor was in an allowlisted journal | 261 |
| Paper was in an allowlisted journal but didn't actually cite Csik | 97 |
| Duplicate uid (same DOI exported twice) — dropped after curation by the loader | 2 |

The 1,862 papers that passed both filters become 1,860 unique papers after
the ScopusLoader deduplicates two repeated DOIs. Full per-paper drop log
is in `data/curation/dropped_papers.csv`; the unified allowlist with
source attribution is in `data/curation/journal_allowlist.csv`; the
summary statistics are in `data/curation/curation_summary.json`.

Re-run the curation any time the raw export changes:
```bash
python scripts/curate_csikszentmihalyi.py
```

---

## Folder layout

```
{run_id}/
├── papers_index.csv          ← uid, title, authors, year, doi (corpus catalogue)
├── all_methods_papers.xlsx   ← ★ cross-method comparison table (one row per paper)
├── all_methods_papers.csv    ← same as above, plain CSV
├── run_summary.json          ← dataset, config, paper counts, vocab size
├── cooccurrence/             ← Track A — PMI co-occurrence + Louvain
├── classical/                ← Track C — LSA + LDA + NMF on a shared TF-IDF
└── bertopic/                 ← Track B — SPECTER → UMAP → HDBSCAN → c-TF-IDF
```

> **Temporal analysis and cross-track evaluation** (`temporal/`, `evaluation/`)
> are not included — those steps are deferred until the per-track topic fits
> are finalised.

---

## Track A — Co-occurrence (Wilden Leximancer replica)

Folder: `cooccurrence/`

| File | What it is |
|---|---|
| `concept_network.html` | **Interactive pyvis network** — open in any browser. Nodes = concepts, edges = PMI-weighted co-occurrence, colours = Louvain communities. A colour legend beneath the canvas labels each community. |
| `community_summary.json` | Per-community: `name`, `size`, `top_concepts`, `mean_pmi`, `doc_coverage_pct`. |
| `papers.csv` | Per-paper community assignment (derived — Track A clusters concepts, not papers): `primary_community`, `n_concepts_in_primary`, `total_concepts_matched`. |

---

## Track C — Classical (LSA + LDA + NMF on a shared TF-IDF)

Folder: `classical/`

| File | What it is |
|---|---|
| `coherence_grid.html` | Interactive Plotly chart — c_v coherence vs n_topics for LDA and NMF. |
| `{lsa,lda,nmf}_topic_words.json` | Top words per topic. |
| `{lsa,lda,nmf}_doc_topics.parquet` | Per-paper topic assignment with probabilities. |
| `{lsa,lda,nmf}_papers.csv` | Per-paper assignment joined to title + authors. Sorted by topic_id then by topic_prob desc. |

---

## Track B — BERTopic (SPECTER → UMAP → HDBSCAN → c-TF-IDF)

Folder: `bertopic/`

| File | What it is |
|---|---|
| `topic_barchart.html` | Interactive Plotly bar chart — top-N words per topic. |
| `topic_info.csv` | Per-topic: id, count, name, top words. |
| `topic_keywords.json` | Same, machine-readable. |
| `doc_topics.parquet` | Per-paper topic assignment with outlier flag. |
| `papers.csv` | Per-paper assignment joined to title + authors. |

**BERTopic hyperparameters** were grid-searched per dataset (script
`scripts/tune_bertopic.py`, reports in `data/tuning/`):

| Dataset | min_cluster_size | n_neighbors | min_samples | Topics | c_v |
|---|---|---|---|---|---|
| flow (477 abstracts) | 15 | 20 | 5 | 11 | 0.716 |
| wilden (4,796 abstracts) | 50 | 30 | 5 | 22 | 0.625 |
| csikszentmihalyi-curated (1,860 abstracts) | 20 | 20 | 5 | **23** | 0.600 |

`is_outlier = True` rows were originally HDBSCAN outliers and were
re-assigned to their nearest topic via
`reduce_outliers(strategy="distributions", threshold=0.1)`.

---

## Cross-method comparison table — `all_methods_papers.{xlsx,csv}`

One row per paper, one column group per method. Open in Excel (autofilter
already enabled) and sort/filter by any `*_topic_label` column.

| Column group | Columns |
|---|---|
| Paper identity | `uid`, `title`, `authors`, `year`, `doi` |
| Co-occurrence | `cooc_community`, `cooc_strength_pct` |
| LDA | `lda_topic_id`, `lda_topic_label`, `lda_topic_prob` |
| NMF | `nmf_topic_id`, `nmf_topic_label`, `nmf_topic_prob` |
| LSA | `lsa_topic_id`, `lsa_topic_label`, `lsa_topic_prob` |
| BERTopic | `bertopic_topic_id`, `bertopic_topic_label`, `bertopic_topic_prob`, `bertopic_is_outlier` |

Topic IDs are method-local — `lda_topic_id = 3` and `bertopic_topic_id = 3`
are unrelated. Always read the label columns, not IDs. Low probabilities
(< 0.20 LDA/NMF, < 0.30 BERTopic) flag uncertain assignments worth review.
`cooc_strength_pct < 50` means the paper's vocabulary spans multiple
communities.

---

## How the run identifier works

`{run_id}` = sha256 of (source_config_yaml_bytes ‖ source_file_bytes), first
12 hex chars. Same dataset + same source file → same folder; any change to
either produces a new folder. Re-runs are deterministic.
