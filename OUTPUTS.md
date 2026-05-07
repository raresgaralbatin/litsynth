# Computational research-synthesis pipeline — output guide

This is a guide to the contents of the run folder(s) attached.

## What was analysed

| Folder | Dataset | Analysed | Excluded | Year range |
|---|---|---|---|---|
| `acb63d619148/` | Web of Science papers citing **Csikszentmihalyi (1975)** — flow theory | **477 abstracts** | 67 (raw dataset has 544; 67 lacked an abstract) | 1976–2026 |
| `c458b5e77c57/` | Web of Science papers citing **March (1991)** — the Wilden et al. (2018) replication corpus | **3,829 abstracts** | 47 (raw has 3,876; 47 lacked an abstract) | 1991–2016 |

**Why fewer papers than the raw dataset?** All four methods are run on
abstracts (titles are only used as supplementary text alongside the
abstract). Papers without an abstract are excluded across the board so the
methods are directly comparable — topic models trained on titles alone
produce unstable assignments because a 10-word title is too short to give a
reliable lexical signal. The exact counts and the raw vs analysed numbers
are in `run_summary.json` at the top of each folder.

The Csikszentmihalyi run is the actual research corpus. The March 1991 run
is included as a *methodology check* — same Leximancer-style preprocessing
philosophy as Wilden et al. (2018), so you can sanity-check how this
pipeline's output compares to their published five-cluster result.

## Folder layout

```
{run_id}/
├── papers_index.csv          ← uid → title, authors, year, doi (corpus catalogue)
├── all_methods_papers.xlsx   ← ★ cross-method comparison table (one row per paper)
├── all_methods_papers.csv    ← same as above, plain CSV
├── run_summary.json          ← dataset, config, paper counts, vocab size
├── cooccurrence/             ← Track A — PMI co-occurrence + Louvain (Leximancer replica)
├── classical/                ← Track C — LSA + LDA + NMF on a shared TF-IDF
└── bertopic/                 ← Track B — SPECTER → UMAP → HDBSCAN → c-TF-IDF
```

> **Note on previously included folders:** the `temporal/` step (Wilden
> Appendix A5 connectivity tables across years) and the `evaluation/` step
> (cross-track coherence/diversity ranking) are intentionally **not
> included** in this delivery — we are still validating the per-method
> topic fits before introducing temporal trend analysis or
> cross-track quality comparisons. Both steps are implemented and can be
> re-enabled when method fit is settled.

---

## Track A — Co-occurrence (Wilden Leximancer replica)

Folder: `cooccurrence/`

| File | What it is |
|---|---|
| `concept_network.html` | **Interactive pyvis network** — open in any browser. Nodes = concepts, edges = PMI-weighted co-occurrence, colours = Louvain communities. A coloured **legend** beneath the canvas labels each community by its dominant concept. Drag, zoom, hover for tooltips; bottom-right buttons control zoom/pan. |
| `community_summary.json` | Per-community: `name`, `size`, `top_concepts`, `mean_pmi`, `doc_coverage_pct`. The community label in the visualization is the highest-degree concept in that community. |
| `papers.csv` | **Per-paper assignment.** Columns: `uid`, `title`, `authors`, `year`, `primary_community`, `primary_community_id`, `n_concepts_in_primary`, `total_concepts_matched`. Sorted alphabetically by community then by assignment strength. |

**On the per-paper assignment:** Track A clusters *concepts*, not papers,
so a per-paper assignment is a derived view. We compute it as the Louvain
community to which the largest number of a paper's filtered tokens belong.
The `n_concepts_in_primary / total_concepts_matched` columns let you judge
the strength of the assignment — a paper with `n_concepts_in_primary = 12,
total_concepts_matched = 14` is clearly in one community, while `2 / 5` is
ambiguous. Rows where `total_concepts_matched = 0` are papers whose
abstracts contained no concepts above the document-frequency threshold.

Communities of size < 5 are filtered out of the pyvis view to remove
visual noise from POS-filter slip-throughs; the full set is in
`community_summary.json`.

---

## Track C — Classical (LSA + LDA + NMF on a shared TF-IDF)

Folder: `classical/`

| File | What it is |
|---|---|
| `coherence_grid.html` | **Interactive Plotly chart** — c_v coherence vs n_topics for LDA and NMF, with the chosen optimum marked. Justifies the chosen number of topics for each method. (LSA is omitted from this chart because its score uses different units; LSA's optimum is recorded in its `_topic_words.json`.) |
| `lsa_topic_words.json`, `lda_topic_words.json`, `nmf_topic_words.json` | Top words per topic per method, machine-readable. |
| `lsa_doc_topics.parquet`, `lda_doc_topics.parquet`, `nmf_doc_topics.parquet` | Per-paper topic assignment with probabilities (parquet for downstream code; the supervisor-readable equivalents are the `_papers.csv` files below). |
| **`lsa_papers.csv`, `lda_papers.csv`, `nmf_papers.csv`** | **Per-paper assignment** — uid, title, authors, year, topic_id, topic_label (top keywords), topic_prob. Sorted by `topic_id` then by `topic_prob` desc, so the most representative paper for each topic appears at the top of its block. |

**Cross-model comparison (LDA vs NMF vs BERTopic side-by-side) is
intentionally omitted** from this folder — by your request the methods are
sent separately so you can compare them yourself. Use the top-level
`all_methods_papers.xlsx` for the cross-method paper-level view.

---

## Track B — BERTopic (SPECTER → UMAP → HDBSCAN → c-TF-IDF)

Folder: `bertopic/`

| File | What it is |
|---|---|
| `topic_barchart.html` | **Interactive Plotly bar chart** — top-N words per topic with their c-TF-IDF weights. The single best view of "what is each topic about". |
| `topic_info.csv` | Per-topic: id, count (number of papers), name (auto-generated label from top keywords), full top-word list, representative documents. |
| `topic_keywords.json` | Same info, machine-readable, with a `label_llm` slot reserved for hand-curated topic names. |
| `doc_topics.parquet` | Per-paper topic assignment with outlier flag (parquet for downstream code). |
| **`papers.csv`** | **Per-paper assignment** — uid, title, authors, year, topic_id, topic_label, topic_probability, is_outlier. Sorted by `topic_id` then by `topic_probability` desc. |

**On the BERTopic parameters:** the three hyperparameters that dominate
BERTopic fit on a small academic corpus (`umap.n_neighbors`,
`hdbscan.min_cluster_size`, `hdbscan.min_samples`) were grid-searched
against c_v coherence × topic-word diversity × topic-count penalty. The
winning configuration is documented inline in
[`config/models/bertopic.yaml`](config/models/bertopic.yaml) and the full
tuning report (24 configurations × four metrics) is in
`data/tuning/bertopic_tuning_{run_id}.{md,csv,html}` in the project root —
not bundled in this folder, but available on request.

The previous "over-fragmented 25-topic" output you flagged was caused by
the un-tuned defaults; the current settings produce ≈11 well-separated
themes on the flow corpus.

`is_outlier = True` rows were originally outliers under HDBSCAN and have
been re-assigned to their nearest topic via BERTopic's
`reduce_outliers(strategy="distributions", threshold=0.1)` — treat these
assignments with mild scepticism.

---

## Cross-method comparison table — `all_methods_papers.{xlsx,csv}`

This is the quick-view for comparing how LDA, NMF, LSA, and BERTopic
assign the same paper to topics. Open `all_methods_papers.xlsx` in Excel
or Numbers — autofilter is enabled.

**Structure (20 columns, one row per paper):**

| Column group | Columns |
|---|---|
| Paper identity | `uid`, `title`, `authors`, `year`, `doi` |
| Co-occurrence | `cooc_community` (Louvain community name), `cooc_strength_pct` (% of matched tokens in the primary community — 100 % means the paper's vocabulary is entirely in one community; lower = spans multiple) |
| LDA | `lda_topic_id`, `lda_topic_label` (top keywords), `lda_topic_prob` |
| NMF | `nmf_topic_id`, `nmf_topic_label`, `nmf_topic_prob` |
| LSA | `lsa_topic_id`, `lsa_topic_label`, `lsa_topic_prob` |
| BERTopic | `bertopic_topic_id`, `bertopic_topic_label`, `bertopic_topic_prob`, `bertopic_is_outlier` |

**Default sort:** `lda_topic_id` ascending, then `lda_topic_prob`
descending, so papers in the same LDA topic cluster together and the most
representative paper sits at the top of each block.

**How to use it for manual review:**

1. Filter or sort by `lda_topic_label` to focus on one theme at a time.
2. Check whether `nmf_topic_label` and `bertopic_topic_label` in those rows
   point to the same theme. When all three agree the finding is robust
   and method-independent. When they disagree the paper sits at the
   boundary between themes and may warrant manual re-coding.
3. `*_topic_prob` tells you how confidently the model placed the paper.
   A low probability (< 0.20 for LDA/NMF, < 0.30 for BERTopic) means the
   model was uncertain — good candidates for a closer look.
4. `cooc_strength_pct < 50` means the paper's vocabulary spans multiple
   co-occurrence communities; don't over-interpret its community label.
5. `bertopic_is_outlier = True` marks a paper HDBSCAN initially could not
   place; it was re-assigned to its nearest topic afterwards.

**Important:** each method discovers its own topic vocabulary
independently, so `lda_topic_id = 3` and `bertopic_topic_id = 3` are
unrelated. Always read the label columns, not the IDs, when comparing
across methods.

---

## How the run identifier works

`{run_id}` = sha256 of (config YAML bytes ‖ source file bytes), first 12
hex characters. So the same dataset + config always lands in the same
folder, and any change to either changes the folder name. This is the
reproducibility anchor — if a future re-run produces different content
under the same run_id, it's a bug, not a configuration drift.
