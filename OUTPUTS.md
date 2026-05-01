# Computational research-synthesis pipeline — output guide

This is a guide to the contents of the two run folders attached.

## The two runs

| Folder | Dataset | Papers | Year range |
|---|---|---|---|
| `acb63d619148/` | Web of Science papers citing **Csikszentmihalyi (1975)** — flow theory | 544 (477 with abstract) | 1976–2026 |
| `c458b5e77c57/` | Web of Science papers citing **March (1991)** — the Wilden et al. (2018) replication corpus | 3,876 (3,829 with abstract) | 1991–2016 |

The Csikszentmihalyi run is the actual research corpus. The March 1991 run is
included so you can compare this pipeline's output against the published
Wilden et al. (2018) five-cluster result — same dataset, same preprocessing
philosophy (Leximancer defaults + academic boilerplate stop list, focal
author "march" excluded, English journal articles 1991–2016).

Each folder is fully self-contained — config metadata, all CSVs, all
interactive HTML viewers, all PNGs. Both folders share the same five
subfolders:

```
{run_id}/
├── papers_index.csv          ← uid → title, authors, year, doi (plain corpus catalogue)
├── all_methods_papers.xlsx   ← ★ cross-method comparison table (one row per paper, one column group per method)
├── all_methods_papers.csv    ← same as above, plain CSV
├── run_summary.json          ← dataset, config, paper count, vocab size
├── cooccurrence/             ← Track A — co-occurrence + Louvain (Wilden Leximancer replica)
├── classical/                ← Track C — LSA + LDA + NMF on a shared TF-IDF
├── bertopic/                 ← Track B — SPECTER → UMAP → HDBSCAN → c-TF-IDF
├── temporal/                 ← Wilden Appendix A5 connectivity tables, four tracks
└── evaluation/               ← cross-track coherence/diversity/stability ranking
```

---

## Track A — Co-occurrence (Wilden Leximancer replica)

Folder: `cooccurrence/`

| File | What it is |
|---|---|
| `concept_network.html` | **Interactive pyvis network** — open in a browser. Nodes = concepts, edges = PMI-weighted co-occurrence, colours = Louvain communities. Drag, zoom, hover for tooltips. |
| `concept_network.gexf` | Same graph in Gephi format if you prefer Gephi for paper-ready static figures. |
| `concept_network.json` | Same graph as JSON for programmatic use. |
| `community_summary.json` | Per-community: `name`, `size`, `top_concepts`, `mean_pmi`, `doc_coverage_pct`. |
| `connectivity_table.csv` (+ `.parquet`) | Years × communities, % of papers per year that mention each community (the Wilden Appendix A5 visual). |
| `connectivity_heatmap.png` | The connectivity table as a heatmap. |
| **`papers.csv`** | **Per-paper assignment** — uid, title, authors, year, primary community (= the community to which the largest share of the paper's tokens belongs), plus `n_concepts_in_primary` / `total_concepts_matched` for transparency. A few papers have no matched concepts because all their tokens fell below the document-frequency threshold; those rows are blank in `primary_community`. |

Communities of size < 5 are filtered out of the pyvis view to remove visual
noise; the full set is in `community_summary.json`.

---

## Track C — Classical (LSA + LDA + NMF on a shared TF-IDF)

Folder: `classical/`

| File | What it is |
|---|---|
| `coherence_grid.html` | **Interactive Plotly chart** — c_v coherence vs n_topics for LDA and NMF, with the chosen optimum marked. (LSA omitted — different scale/units.) |
| `lsa_wordclouds.png`, `lda_wordclouds.png`, `nmf_wordclouds.png` | One word-cloud per topic, per method. |
| `lsa_topic_words.json`, `lda_topic_words.json`, `nmf_topic_words.json` | Top words per topic (machine-readable). |
| `lsa_doc_topics.parquet`, `lda_doc_topics.parquet`, `nmf_doc_topics.parquet` | Per-paper topic assignment with probabilities (parquet for downstream code). |
| **`lsa_papers.csv`, `lda_papers.csv`, `nmf_papers.csv`** | **Same per-paper assignment as the parquets, joined to title + authors.** Sorted by topic, then by topic_prob desc, so the most representative paper for each topic appears at the top of its block. |
| `coherence_grid_lsa.csv`, `coherence_grid_lda.csv`, `coherence_grid_nmf.csv` | Full grid-search results (per-seed coherence per n_topics). |
| `tfidf_matrix.npz`, `tfidf_feature_names.json` | Shared TF-IDF input — all three methods operate on this same matrix, so they're directly comparable. |

Cross-model comparison (LDA vs NMF vs BERTopic side-by-side) is intentionally
omitted from this folder — by your request the methods are sent separately so
you can compare them yourself.

---

## Track B — BERTopic (SPECTER → UMAP → HDBSCAN → c-TF-IDF)

Folder: `bertopic/`

| File | What it is |
|---|---|
| `topic_barchart.html` | **Interactive Plotly bar chart** — top-N words per topic. |
| `topic_heatmap.html` | Topic-similarity heatmap (cosine on c-TF-IDF). |
| `intertopic_distance.html` | 2-D topic embedding (LDAvis-style). |
| `topic_scatter.html` | UMAP-projected document scatter, coloured by topic. |
| `topic_wordclouds.png` | One word-cloud per topic (paginated PNG). |
| `topic_info.csv` | Per-topic: id, size, label, top words. |
| `topic_keywords.json` | Same info, machine-readable, with a `label_llm` slot for hand-curated names (filled when an Anthropic API key is available — labels are absent for the wilden run). |
| `doc_topics.parquet` | Per-paper topic assignment with outlier flag (parquet for downstream code). |
| **`papers.csv`** | **Same per-paper assignment as the parquet, joined to title + authors.** Sorted by topic, then by topic_probability desc. Every paper in the corpus appears here — papers without an abstract are embedded on title alone (SPECTER handles that fine). `is_outlier=True` rows were originally outliers under HDBSCAN and have been reassigned to their nearest topic via BERTopic's `reduce_outliers(strategy="distributions")`. |

**Input text:** all four tracks (cooccurrence, BERTopic, LSA, LDA, NMF) operate
on the same per-paper text — the title and abstract concatenated. Titles are
*not* used in isolation. For papers without an abstract the title alone is
fed in (the cooccurrence and classical tracks have always done this; BERTopic
now does too).
| `embeddings_2d.npy` | Cached UMAP coords (lets you regenerate the scatter without re-running embeddings). |
| `bertopic_model/` | Native BERTopic save (safetensors) — load with `BERTopic.load(path)` if you want to query the model interactively. |

---

## Temporal analysis (all four tracks)

Folder: `temporal/`

This is the Wilden Appendix A5 view: per-year, per-topic % share of papers,
across all four tracks.

| File | What it is |
|---|---|
| `wilden_table_cooccurrence.{csv,xlsx}` | Wilden Appendix A5 connectivity table — Track A. |
| `wilden_table_lda.{csv,xlsx}` | Same format — Track C (LDA). |
| `wilden_table_nmf.{csv,xlsx}` | Same format — Track C (NMF). |
| `wilden_table_bertopic.{csv,xlsx}` | Same format — Track B. |
| `connectivity_{track}.parquet` (+ `.csv`) | Same data in long form for downstream use. |
| `plots/connectivity_heatmap_{track}.html` | Years × topics heatmap, prevalence-sorted columns, integer % annotations. (Also `.png` for the flow run.) |
| `plots/topic_trends_{track}.html` | **Interactive Plotly** — top-8 topics over time, bold rolling-mean line + dimmed dotted raw line, right-side legend, 5-year x-tick interval. |
| `plots/four_panel_comparison.png` | Static 2×2 grid showing all four tracks side-by-side at the same colour scale. |

Optional artefacts that exist only in the **flow** folder (generated by the
notebook, not the pipeline): `plots/dynamic_bertopic_over_time.html`,
`plots/cross_track_correlation.html`, `plots/gini_over_time.html`,
`plots/llm_temporal_*.html`, `dynamic_bertopic_topics_over_time.parquet`,
`cross_track_agreement.json`, `findings_summary.json`, `gini_by_year.csv`,
`temporal_run_metadata.json`.

---

## Evaluation

Folder: `evaluation/`

Cross-model coherence + diversity + stability scoring with a composite
ranking. This is provided as a sanity check on model quality across tracks —
it's *not* the cross-track interpretive comparison (which we agreed you
would do yourself from the per-track outputs above).

| Subfolder | Content |
|---|---|
| `coherence/` | c_v, c_umass, c_npmi per model. |
| `diversity/` | Topic-diversity (Dieng et al. 2020) per model. |
| `stability/` | Coherence variance across random seeds per model. |
| `interpretability/` | Per-topic interpretability scoring. |
| `comparison/` | Composite ranking and per-metric tables. |
| `plots/` | `coherence_comparison.html`, `radar_chart.html`, `comparison_table_figure.html`, `stability_boxplot.html`, `per_topic_coherence_{track}.html`. |

---

## How to find which paper is in which topic / community

**Tracks B and C (BERTopic, LSA, LDA, NMF):** open the `papers.csv` /
`{method}_papers.csv` file in the relevant track folder. Every row is one
paper — `uid`, `title`, `authors`, `year`, `topic_id`, `topic_label`,
`topic_prob`. Rows are sorted by `topic_id` then by `topic_prob` desc, so
the most representative papers for each topic appear at the top of each
topic's block. Each paper is assigned to exactly one topic (its highest-
probability topic). For BERTopic, papers originally classified as outliers
have been reassigned to their nearest topic — the original outlier flag is
kept in the `is_outlier` column for reference.

**Track A (Co-occurrence):** open `cooccurrence/papers.csv`. Track A
clusters *concepts*, not papers, so a per-paper assignment isn't a native
output of the method. The CSV reports a *primary community* per paper,
defined as the community to which the largest number of that paper's
filtered tokens belong. The `n_concepts_in_primary` and
`total_concepts_matched` columns let you see how strong that assignment is —
a paper with `n_concepts_in_primary = 12, total_concepts_matched = 14` is
clearly in one community, while `2 / 5` is more ambiguous. Use this view as
a guide rather than a hard membership.

The top-level `papers_index.csv` in each run folder is a plain catalogue of
the corpus (uid, title, year, authors, doi) if you want a starting point
independent of any track.

---

## What about Track D (LLM extraction)?

Track D uses Claude's Batch API (or other LLM APIs) to pull structured fields (research question,
method, sample, key findings, theoretical framing) per paper into a strict
Pydantic schema. It is currently **not run for either dataset** — the
notebook (`notebooks/03d_llm_extraction.ipynb`) ships with a mock pipeline
that lets you inspect the schema without spending API budget. We will test real runs later on and compare frontline AI models.

---

---

## Cross-method comparison table — `all_methods_papers.{xlsx,csv}`

This is the quick-view for comparing how LDA, NMF, LSA, and BERTopic assign
the same paper to topics. Open `all_methods_papers.xlsx` in Excel or Numbers.

**Structure — 20 columns, one row per paper:**

| Column group | Columns |
|---|---|
| Paper identity | `uid`, `title`, `authors`, `year`, `doi` |
| Co-occurrence | `cooc_community` (Louvain community name), `cooc_strength_pct` (% of matched tokens that belong to the primary community — 100 % means the paper's vocabulary is entirely in one community; lower = span multiple) |
| LDA | `lda_topic_id`, `lda_topic_label` (top keywords), `lda_topic_prob` |
| NMF | `nmf_topic_id`, `nmf_topic_label`, `nmf_topic_prob` |
| LSA | `lsa_topic_id`, `lsa_topic_label`, `lsa_topic_prob` |
| BERTopic | `bertopic_topic_id`, `bertopic_topic_label`, `bertopic_topic_prob`, `bertopic_is_outlier` |

**Default sort:** `lda_topic_id` ascending, then `lda_topic_prob` descending,
so papers in the same LDA topic cluster together and the most representative
paper (highest probability) sits at the top of each block.

**How to use it for manual review:**

1. Enable column filters (already set in the xlsx). Filter or sort by
   `lda_topic_label` to focus on one theme at a time.
2. Check whether `nmf_topic_label` and `bertopic_topic_label` in those rows
   point to the same theme. When three methods agree, the finding is robust
   and method-independent. When they disagree, the paper sits at the
   boundary between themes and may warrant manual inspection.
3. `*_topic_prob` tells you how confidently the model placed that paper. A
   low probability (< 0.20 for LDA/NMF, < 0.30 for BERTopic) means the
   model was uncertain — those are good candidates for manual re-coding.
4. `cooc_strength_pct` < 50 on a paper means its vocabulary spans multiple
   co-occurrence communities equally; don't over-interpret its community label.
5. `bertopic_is_outlier = True` marks a paper that HDBSCAN initially could
   not place in any cluster and was later re-assigned to its nearest topic —
   treat these assignments with extra scepticism.

**Important note on topic labels:** each method discovers its own topic
vocabulary independently, so `lda_topic_id = 3` and `bertopic_topic_id = 3`
are unrelated. Always read the label columns, not the IDs, when comparing
across methods.

---

## How the run identifier works

`{run_id}` = sha256 of (config YAML bytes ‖ source file bytes), first 12
hex characters. So the same dataset + config always lands in the same
folder, and any change to either changes the folder name. This is the
reproducibility anchor — if a future re-run produces different content
under the same run_id, it's a bug, not a configuration drift.
