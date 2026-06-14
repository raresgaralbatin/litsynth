# Glossary

Terms used in this project span four fields: machine-learning topic
modelling, statistics, management research, and cognitive psychology.
Definitions here are the project's working usage — they pin down which
sense applies when a term is overloaded, and anchor cross-disciplinary
discussion.

---

## Topic-modelling

| Term | Meaning here |
|---|---|
| **Topic** | Method-local. In BERTopic = a c-TF-IDF cluster of documents grouped by HDBSCAN. In LDA = a Dirichlet draw over the vocabulary. In NMF/LSA = a column of the factorisation. In cooccurrence = a Louvain community of *concepts* (not documents). Always read the method label, not the topic ID — `lda_topic_id=3` and `bertopic_topic_id=3` are unrelated ([OUTPUTS.md:228](OUTPUTS.md)). |
| **K** | Number of topics produced by a model. Method-chosen in BERTopic/HDBSCAN (density-driven), user-specified in LDA/NMF/LSA (grid-searched on c_v). |
| **c_v** | Coherence metric ([Röder, Both & Hinneburg 2015](https://dl.acm.org/doi/10.1145/2684822.2685324)). Combines NPMI + cosine over a reference corpus. Higher = words within a topic co-occur more than chance. The primary metric in our benchmarks. Cross-tokenizer values are *not strictly comparable* — each tokenizer uses its own reference dictionary ([docs/reports/method_recommendation.md:243-245](docs/reports/method_recommendation.md#L243-L245)). |
| **c_npmi, u_mass** | Alternative coherence metrics. Computed by [src/evaluation/coherence.py](src/evaluation/coherence.py) for triangulation. Not used as the primary ranking metric. |
| **Topic diversity** | Fraction of unique top-N words across topics. 1.0 = every topic uses different words; lower = topics share words. BERTopic ≈ 0.44, NMF ≈ 0.91, cooccurrence = 1.00 ([docs/reports/method_recommendation.md:343](docs/reports/method_recommendation.md#L343)). |
| **Outlier** | BERTopic / HDBSCAN-specific. A document HDBSCAN refused to assign to any density cluster. Labelled `-1`. The production pipeline runs `reduce_outliers(strategy="distributions", threshold=0.1)` to recover most outliers; survivors carry `is_outlier=True`. |
| **c-TF-IDF** | Class-based TF-IDF — BERTopic's vocabulary scoring step. Treats each cluster as a single document and ranks words by their TF-IDF within that "class document" vs the rest. |

## BERTopic stack components

| Term | Meaning here |
|---|---|
| **SPECTER** | `allenai-specter`. Academic-paper sentence-transformer trained on citation-graph triplets. Current production embedding. |
| **SPECTER2** | `allenai/specter2_base`. The successor; SciVec adapter family. Beats SPECTER under shared hyperparameters (p=0.007 over 30 paired seeds) but ties under per-embedding tuning ([docs/reports/method_recommendation.md:172-188](docs/reports/method_recommendation.md#L172-L188)). |
| **UMAP** | Uniform Manifold Approximation and Projection. Dim-reduction step in BERTopic. We run it twice: 5D for HDBSCAN clustering, 2D for scatter plots. |
| **HDBSCAN** | Hierarchical density-based clustering. Picks K automatically by density rather than requiring it as input. |
| **mc / nn / ms** | Shorthand throughout the codebase: `min_cluster_size` (HDBSCAN, minimum points to form a cluster) / `n_neighbors` (UMAP, controls local-vs-global structure) / `min_samples` (HDBSCAN, density-estimation parameter). The tuner grid-searches over these three. |
| **Tuned-per-embedding (Ablation A)** | Each embedding grid-searches its own optimal mc/nn/ms before the 30-seed run. The "apples-to-apples" comparison ([docs/reports/method_recommendation.md:154-160](docs/reports/method_recommendation.md#L154-L160)). |
| **Shared-config (Ablation B)** | Every embedding uses identical mc=20/nn=20/ms=5. Isolates the embedding as the only variable ([docs/reports/method_recommendation.md:76-78](docs/reports/method_recommendation.md#L76-L78)). |
| **Top2Vec, CTM** | Other neural topic models, added in v4 for methodological completeness. Top2Vec = BERTopic's closest architectural rival (doc2vec-style joint embeddings); CTM = CombinedTM, probabilistic neural model bridging LDA↔BERTopic. Both tested on this corpus and confirmed below BERTopic ([docs/reports/method_recommendation.md:93-150](docs/reports/method_recommendation.md#L93-L150)). |

## Classical topic models

| Term | Meaning here |
|---|---|
| **LDA** | Latent Dirichlet Allocation. Probabilistic, stochastic. K=19 on csikszentmihalyi, c_v=0.375. Strictly dominated by NMF on this corpus. |
| **NMF** | Non-negative Matrix Factorisation. Deterministic (init="nndsvd"), fast (0.15 s). K=8, c_v=0.566 — strongest classical baseline. |
| **LSA** | Latent Semantic Analysis (TruncatedSVD). Deterministic. K=7, c_v=0.446. |

## Cooccurrence track (Wilden Leximancer replica)

| Term | Meaning here |
|---|---|
| **PMI** | Pointwise Mutual Information. `log(P(a,b) / (P(a)·P(b)))`. Measures how much more often a concept pair appears together than chance. |
| **PPMI** | Positive PMI. PMI with all negative values clipped to 0. Standard for sparse-vector representations ([Jurafsky & Martin 2025, Ch. 5](https://web.stanford.edu/~jurafsky/slp3/)). Our cooccurrence network edges are PPMI ≥ 0 by construction. |
| **First-order similarity (syntagmatic)** | Direct co-occurrence: A and B appear in the same window. The PPMI matrix. Drives network edges. |
| **Second-order similarity (paradigmatic)** | Concepts with similar neighbour profiles even when they don't directly co-occur. Cosine on PPMI row vectors. Drives `concept_neighbours.csv` and per-community cohesion. Added in Phase H. |
| **Louvain** | Community-detection algorithm. Greedy modularity maximisation. Non-deterministic across runs — we report a 20-rerun bootstrap (mean ± std of community count, ARI to canonical partition). |
| **Modularity** | Louvain's optimisation target. Range roughly `[-0.5, 1]`; higher = communities have more internal edges than expected by chance. |
| **ARI** | Adjusted Rand Index. Agreement between two clusterings: 1.0 = identical, 0.0 = random. Used to measure Louvain stability across reruns. ARI ≈ 0.50 means half the borderline concepts switch communities between reruns — the broad structure is robust but boundaries aren't ([docs/reports/project_evolution.md:170](docs/reports/project_evolution.md#L170)). |
| **Cohesion quality** | Per-community: `intra_cosine_mean − nearest_external`. Silhouette-like; higher = community is internally tight and externally distinct from its closest neighbour. |
| **Connectivity table** | The Wilden Appendix A5 analogue. Years × communities matrix where each cell = % of papers in that year mentioning ≥1 concept from that community. |

## Statistics

| Term | Meaning here |
|---|---|
| **Paired Wilcoxon signed-rank** | Non-parametric paired test. We use it to compare two methods across the same N seeds: 30 paired c_v values per method, test whether one is systematically higher. Reported significance: p<0.05 *, p<0.01 **, p<0.001 ***. |
| **95% CI (t-distribution)** | Confidence interval for the mean c_v across seeds, using `t.interval(0.95, df=n-1)`. Half-width ≈ 0.37 × SD at n=30. |
| **30 seeds** | The reporting unit for any stochastic method (BERTopic, LDA, Top2Vec, CTM). Matches the [2024 BERTopic-optimisation-study](https://www.researchgate.net/publication/378991999) standard. NMF and LSA stay at 1 seed because both are deterministic. |
| **Lucky seed** | A single-seed result that landed in the favourable tail of the seed distribution. v1's SPECTER2 c_v=0.725 was a lucky seed; the proper 30-seed mean is 0.631 ([docs/reports/method_recommendation.md:435-444](docs/reports/method_recommendation.md#L435-L444)). |
| **Outlier %** | BERTopic-specific. Percentage of documents HDBSCAN refused to cluster (before `reduce_outliers`). Inversely correlated with K. |
| **Gini** | Inequality measure over per-year topic shares. 0 = uniform, ≈1 = one topic dominates the year. Used in temporal analysis. |

## Management-research and bibliometrics

| Term | Meaning here |
|---|---|
| **Wilden et al. (2018)** | The reference methodology paper. *Revisiting James March (1991): Whither Exploration and Exploitation?* Bibliographic coupling + Leximancer text-mining on papers citing March 1991. Our replication target ([docs/reports/project_evolution.md:17-27](docs/reports/project_evolution.md#L17-L27)). |
| **March (1991)** | *Exploration and Exploitation in Organizational Learning*. The focal reference work for the Wilden replication arm of this project. |
| **Leximancer** | Proprietary text-mining tool used by Wilden et al. (2018). Bayesian co-occurrence clustering, opaque parameters. Our Track A (PPMI + Louvain) is the open-source replacement. |
| **BibExcel** | Tool used by Wilden et al. (2018) for bibliographic-coupling computation. We replicate the coupling computation directly in Python (teammate's bibliometric/ folder, Phase A). |
| **Exploration / Exploitation / Ambidexterity** | March's three categories. Tracked in `wilden_keyword_frequencies.csv` as Figures 3a/3b/4a/4b reproductions for the Wilden corpus. |
| **FT50 ∪ ABS≥3 ∪ VHB-Marketing≥B ∪ Scopus-Q1-Marketing** | The four-ranking journal allowlist (155 unique journals) used to curate the csikszentmihalyi corpus from 7,331 → 1,860 papers. Files in `data/curation/` ([OUTPUTS.md:89-112](OUTPUTS.md#L89-L112)). |

## Flow theory (the focal domain for this run)

| Term | Meaning here |
|---|---|
| **Csikszentmihalyi (1975)** | *Beyond Boredom and Anxiety*. The focal reference work for the curated csikszentmihalyi corpus. |
| **Flow** | Csikszentmihalyi's concept: optimal experience of complete absorption in an activity. Should emerge as a topic on every track if preprocessing is healthy — use as a ground-truth check on output quality. |
| **Autotelic** | Activity done for its own sake. One of the canonical flow vocabulary terms. |
| **Challenge-skill balance** | Flow's necessary condition: perceived challenge matches perceived skill. |
| **Intrinsic rewards** | The opposite of extrinsic (external-reward) motivation. The phrase in the original 1975 title. |
| **FlowDimension, FlowEngagement, etc.** | Pydantic enum schemas in [src/llm/schemas.py](src/llm/schemas.py) that constrain LLM extraction outputs. The LLM extracts per-paper structured fields conforming to these enums. |

## Project-internal

| Term | Meaning here |
|---|---|
| **Paper** | The canonical Pydantic schema in [src/ingestion/base.py](src/ingestion/base.py). Single contract between ingestion and analysis. |
| **ProcessedCorpus** | The canonical preprocessed-data carrier. Single contract between preprocessing and the four analysis tracks. |
| **run_id** | `sha256(source_config_yaml_bytes ‖ source_file_bytes)[:12]`. Deterministic output address. Same dataset + same source file → same folder. |
| **Track A / B / C / D** | The four analysis tracks. A = cooccurrence (Wilden replica). B = BERTopic. C = classical (LDA/NMF/LSA). D = LLM extraction. |
| **Phase A / B / C / …** | Chronological project phases. See [docs/reports/project_evolution.md §2](docs/reports/project_evolution.md#L34-L51). Phase M is the most recent. |
