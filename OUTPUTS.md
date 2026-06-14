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

### Variant subfolders under `4c3f7a8047df/` (Phase L, 2026-06-04)

The curated run additionally hosts side-by-side BERTopic / NMF variants for
direct comparison. The standard `bertopic/` and `classical/` folders are
the *production* outputs from the original SPECTER + spaCy pipeline; the
suffixed folders are alternate-configuration runs that don't replace them.

| Subfolder | What it is | K | c_v (single-seed, tuned) | How produced |
|---|---|---|---|---|
| `bertopic/` | **Supervisor-approved canonical** — SPECTER + supervisor params; produced *before* Phase M n_jobs=1 fix and **not re-derivable** from current code (see `PROVENANCE.md` in folder + `../../archive/bertopic_k23/` mirror) | **23** | 0.602 (30-seed mean from benchmark) | `run_pipeline.py` (Phase G–H) |
| `bertopic_phase_m_nojobs1/` | **Deterministic reference** — same supervisor params (mc=15/nn=20/ms=5) but with the Phase M `n_jobs=1` / `core_dist_n_jobs=1` fix. Reproducible from source. K=25 confirms the K∈{23,24,25} drift empirically | **25** | 0.620 (single-seed, recomputed via `_coherence_cv`) | `run_bertopic_variant.py --embedding allenai-specter --loader-kind sbert --suffix phase_m_nojobs1 --no-tune --min-cluster-size 15 --n-neighbors 20 --min-samples 5 --seed 42` |
| `bertopic_specter_v1/` | **Backup** of `bertopic/` taken 2026-06-04 before any variant runs | same | — | `cp -r bertopic bertopic_specter_v1` |
| `bertopic_specter2/` | BERTopic + **SPECTER2** (Phase L winner candidate) | **9** | **0.707** | `run_bertopic_variant.py --embedding allenai/specter2_base --suffix specter2` (tuned mc=25/nn=15/ms=3) |
| `bertopic_minilm/` | BERTopic + MiniLM (lightweight reference) | 13 | 0.665 | `run_bertopic_variant.py --embedding sentence-transformers/all-MiniLM-L6-v2 --suffix minilm` (tuned mc=25/nn=20/ms=5) |
| `classical/` | Production: LDA + NMF + LSA on spaCy-tokenised corpus | 8 (NMF) | 0.566 (NMF) | `run_pipeline.py` |
| `classical_v1/` | Backup of `classical/` taken 2026-06-04 | same | — | `cp -r classical classical_v1` |
| `classical_nmf_gensim/` | NMF on **gensim simple_preprocess** tokenisation | 7 | 0.541 | `run_nmf_gensim_simple.py --dataset csikszentmihalyi` |

The single-seed c_v reported above is the *tuned-params* result — it differs
from the 30-seed mean in the benchmark (which uses the older fixed params for
comparability). For the publication-grade SPECTER2 vs SPECTER comparison
with paired Wilcoxon, refer to `data/benchmark/benchmark_methods.md`.

The two SPECTER rows (`bertopic/` and `bertopic_phase_m_nojobs1/`) are the
project's reproducibility split: the supervisor-approved K=23 partition is
the *paper reference* (cite by SHA-256 from its `PROVENANCE.md`); the K=25
deterministic baseline is the *engineering reference* anyone can refit
from source. |ΔK| = 2 between them is exactly the kind of drift the README
caveats describe and the new regression test asserts ≤ 3.

---

## Benchmarks (cross-method + cross-tokenizer ablations)

Folder: `data/benchmark/` (run on the curated Csikszentmihalyi corpus).

| File | What it is |
|---|---|
| `benchmark_methods.{md,csv,json,html}` | **Shared-config ablation (Ablation B).** All 6 BERTopic embedding variants (SPECTER, SPECTER2, SciNCL, SciBERT, mpnet, MiniLM) **use identical `BERTOPIC_FIXED` hyperparameters** (mc=20/nn=20/ms=5) so the comparison isolates the embedding choice. **30 paired seeds**, paired Wilcoxon signed-rank between every pair, full c_v mean ± 95 % CI. Also includes Top2Vec (30 seeds) + CTM (5 seeds) + LDA + NMF + LSA + cooccurrence. |
| `benchmark_methods_tuned.{md,csv,json,html}` | **Tuned-per-embedding ablation (Ablation A).** Each BERTopic embedding is **grid-searched for its own optimal UMAP/HDBSCAN** before the 30-seed stability run — "every method puts its best foot forward". Skips Top2Vec / CTM / classical / cooc (their results don't depend on BERTopic hyperparameters; cross-reference the shared-config report). |
| `benchmark_tokenizers.{md,csv,html}` | **Tokenizer × classical-algorithm ablation.** 7 tokenizer pipelines (spaCy lg/md/sm, scispacy en_core_sci_lg, NLTK + WordNet, Stanza, gensim simple_preprocess) × {LDA, NMF, LSA}. Stability seeds for stochastic methods (LDA, NMF); LSA is deterministic. |

**Bottom-line recommendation** (full justification in [`docs/reports/method_recommendation.md`](docs/reports/method_recommendation.md)):

- **Primary method**: BERTopic with `allenai/specter2_base` embedding.
  Three configurations to choose from based on desired topic granularity (single-run
  table in §4.5 of the report): K=15 c_v=0.614 (`mc=15/nn=20/ms=5`, ≈ what
  supervisor approved), K=9 c_v=0.707 (SPECTER2-tuned), K=14 c_v=0.631 (shared-config
  30-seed mean). All paired-Wilcoxon-significantly beat current SPECTER (p=0.007).
- **Cross-validation**: NMF + spaCy production tokenizer. c_v = 0.566,
  K=8 topics, deterministic, 0.15 s to fit. Independent algorithm family.
- **Replication anchor**: PMI co-occurrence + Louvain (the Wilden et al.
  2018 Leximancer replacement). c_v = 0.486, 5 communities, the only
  track with second-order paradigmatic similarity output.
- **Tested and rejected** (paper "methodological completeness" section):
  Top2Vec (c_v=0.383, ~0.2 below BERTopic), CTM (c_v=0.503, beats classical
  but loses to BERTopic), LDA (0.375), LSA (0.446), SciBERT (collapses to 2 topics),
  SciNCL (under-segments to 4 topics with 23/30 invalid seeds).

Re-run any benchmark on any dataset:
```bash
python scripts/benchmark_methods.py --dataset csikszentmihalyi      # 15 seeds × 6 embeddings
python scripts/benchmark_tokenizers.py --dataset csikszentmihalyi    # 7 tokenizers × 3 algorithms
```

For scispacy support, create a side-venv once:
```bash
python3.12 -m venv .venv-scispacy
.venv-scispacy/bin/pip install scispacy "spacy>=3.7,<3.8" click
.venv-scispacy/bin/pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_lg-0.5.4.tar.gz
```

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
| `concept_network.html` | **Interactive pyvis network** — open in any browser. Nodes = concepts, edges = PPMI-weighted co-occurrence (first-order / syntagmatic), colours = Louvain communities. Hover any node for **enriched tooltip**: doc frequency, community + cohesion quality, and top-3 paradigmatic neighbours with cosine scores (• = same community, ↗ = cross-community). Heading shows mean cohesion across visible communities; legend shows each community's `[cohesion ±X.XX, intra X.XX]`; footer reports the **stability bootstrap** (20 Louvain reruns → community count, modularity, mean ARI to displayed partition). |
| `community_summary.json` | Per-community: `name`, `size`, `top_concepts`, `mean_pmi`, `doc_coverage_pct`, plus **second-order coherence metrics**: `intra_cosine_mean` (how tight the community is in PPMI vector space), `nearest_community_name/sim` (most-similar other community), `cohesion_quality = intra − nearest_external` (silhouette-like; higher = internally tight and externally distinct), and `top_concept_neighbours` (top-3 paradigmatic neighbours per top concept, with `same_community` flag). |
| `concept_neighbours.csv` | **Top-10 paradigmatic neighbours per concept** — uses cosine similarity on PPMI row vectors (Jurafsky & Martin 2025, Ch. 5). Surfaces *second-order* (paradigmatic) similarity: concepts with similar neighbour profiles even when they don't directly co-occur. Columns: `concept, rank, neighbour, cosine_similarity, concept_community, neighbour_community, same_community`. Useful for finding theoretically related concepts that the network doesn't visually link (e.g. on wilden: `ambidexterity ↔ dynamic_capability`, `absorptive_capacity ↔ open_innovation`). |
| `stability_summary.json` | **Louvain bootstrap stability** — 20 reruns with different random seeds. Reports `n_communities` (mean, std, min, max), `modularity` (mean, std), `mean_ari_to_main` (Adjusted Rand Index to the displayed partition; 1.0 = identical, 0.0 = random), and `mean_intra_cosine`. Use this to judge how trustworthy the exact community membership is — high modularity stability with moderate ARI means the broad structure is robust but individual borderline concepts may switch communities between reruns. |
| `connectivity_table.csv` | **Years × communities — Wilden Appendix A5 analogue.** For each year, the % of papers whose abstract mentions ≥ 1 concept from each community. Use this to track theme evolution and compare to Wilden's A5 table (Wilden uses Leximancer "Connectivity" — importance relative to most central theme; ours is % of papers — year-on-year trends are comparable, absolute values are not). |
| `wilden_keyword_frequencies.csv` *(wilden + csikszentmihalyi runs only)* | **Wilden Figures 3a/3b/4a/4b data.** Long-form (year, family, n_papers, n_occurrences, n_papers_total_year, pct_of_year) covering: (Fig 3) exploration, exploitation, ambidexterity; (Fig 4a) March's exploration keywords (search, variation, risk-taking, experimentation, play, flexibility, discovery, innovation); (Fig 4b) March's exploitation keywords (refinement, choice, production, efficiency, selection, implementation, execution). `n_papers` = unique abstracts containing the family; `n_occurrences` = total stem matches (closer to Wilden's "number of relevant text sections"). |
| `figure3_core_terms.html`, `figure4a_exploration_keywords.html`, `figure4b_exploitation_keywords.html` | **Interactive Plotly line charts** of the keyword frequencies above — direct visual analogues of Wilden's published figures. y-axis = total occurrences per year. |
| `papers.csv` | Per-paper community assignment (derived — Track A clusters concepts, not papers): `primary_community`, `n_concepts_in_primary`, `total_concepts_matched`. |

**Methodology note (PMI vs PPMI):** edges in the network and the values in
the PMI matrix are non-negative — we drop edges with PMI < 0 at construction
time, so the matrix is effectively **PPMI** (Positive Pointwise Mutual
Information), the standard sparse-vector weighting recommended in Jurafsky
& Martin (2025, Ch. 5). The cosine-similarity in
`concept_neighbours.csv` is computed on the L2-normalised PPMI row vectors,
matching the textbook recipe for sparse count-based embeddings.

**Parameter tuning:** `scripts/tune_cooccurrence.py` runs an 80-cell grid
over `min_concept_freq × min_edge_weight × louvain_resolution` and scores
each cell on `modularity × max(0, mean_cohesion) × readability`. Output:
`data/tuning/cooccurrence_tuning_{run_id}.{md,csv,html}`. The current
production defaults (corpus-proportional floors + `louvain_resolution = 1.0`)
land near the tuner's optimum on every tested corpus, so we keep them — but
the script is available if a new corpus shows a degraded community
structure.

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
