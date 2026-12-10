<!-- Provenance: Explore agent report, methods-review planning session, 2026-12-10.
     Saved verbatim, except that absolute home paths were shortened to repo-relative
     ones. File:line references refer to commit 5bf7a39 (tag v0.2-pre-review).
     Findings marked verified were checked by the agent; unmarked ones are leads, to be
     re-verified in their stage before any decision rests on them. -->

I found 19 likely defects and many places where comments, configs and code disagree. The most serious: Track C always uses seed 42, the c-TF-IDF config is ignored, the cross-track correlation pairs up unrelated topics, and the Leiden/medoid path that production uses has no tests.

**How this was gathered.** The code-review graph (CRG) points to an old checkout path (`~/...`), so its results do not describe this repo. The `graphify` command is broken: its script points to a Python interpreter in that old location. Every claim below therefore comes from reading the files directly. Where behaviour depends on a library, I read the installed source in `.venv`: bertopic 0.17.4, leidenalg 0.12.0, python-louvain 0.16, gensim 4.4.0, scikit-learn 1.8.0, umap-learn 0.5.11, hdbscan 0.8.42. Paths below are relative to ``. "cooc.py" means `src/litsynth/text_mining/cooccurrence.py`.

---

## A. Track A — `src/litsynth/text_mining/cooccurrence.py` (co-occurrence, the Leximancer replacement)

- **A1 Effective frequency floors.** `max(cfg.min_concept_freq, int(n_docs * cfg.min_concept_freq_pct))`, and the same for the edge floor (cooc.py:190-196). `n_docs = len(corpus.papers)`, which is only papers with an abstract (preprocessing/pipeline.py:256,347).
  - Params: 4 / 0.002 and 3 / 0.001 from `config/models/flow/cooccurrence.yaml:23-29`.
  - Tests: `test_defaults_apply` only checks the pydantic defaults. The test helper `make_extractor` overwrites both floors by hand (test_cooccurrence.py:53-54), so the scaling formula is **untested**.
  - [MISMATCH] yaml:19-22 says "flow (477 docs)"; the tests describe corpus v4 as 1,925 papers (test_temporal.py:29-30).

- **A2 Concept extraction.**
  - Text per paper: `title + " " + abstract` (cooc.py:403-409), passed through `nlp.pipe(batch_size=settings.preprocessing.batch_size)`.
  - For each noun chunk: `lemmas = [token.lemma_.lower() for token in chunk if token.lemma_.strip()]`, then `concept = "_".join(lemmas)`. The concept is kept only if it is in `corpus.vocab` (417-425).
  - Document frequency (DF) counts each concept once per paper (399, 429-431).
  - spaCy model comes from `resolve_spacy_model` with `disable=["ner"]` (606-618).
  - Tests: `FakeCNLP` turns every word into a one-token chunk (conftest.py:121-143). Real chunking and lemmatisation are **untested**.
  - [BUG?] Determiners and modifiers are not stripped. "The flow experience" becomes `the_flow_experience`, which is not in the stopword-filtered vocab, so it is silently dropped. A paper that only says "the flow" adds 0 to DF("flow"). This DF drives both the minimum-frequency filter and the top-200 cap.
  - [METHOD-Q] Concepts are selected by noun-chunk DF, but every later count (co-occurrence 286, connectivity 1159, coverage 1241) uses `tokenized_docs`. These are two different definitions of "concept".

- **A3 Concept stop list.** A concept is dropped if it is an exact entry, is a part entry, or contains a part entry as an underscore component (cooc.py:224-232, parser 351-377).
  - Params: `apply_concept_stoplist: true` (yaml:58); path is `config/stopwords/flow/concept_stoplist.txt` (config/flow.yaml:23).
  - Tests: **untested** (the pydantic default is False, cooc.py:84).
  - [MISMATCH] pydantic default False vs yaml true.

- **A4 `max_concepts` cap.** `sorted(concept_doc_freq.items(), key=lambda x: x[1], reverse=True)[: cfg.max_concepts]` (cooc.py:251-255), then the list is sorted alphabetically (268).
  - Param: 200 (yaml:40).
  - Tests: `test_max_concepts_cap_respected` asserts ≤50 on a 21-word vocab, so the cap is never triggered.
  - [METHOD-Q] Ties at the cut-off are broken by Counter insertion order, i.e. corpus order.

- **A5 Co-occurrence window.** The window is measured in positions after removing non-concept tokens: `concept_seq = [t for t in tokens if t in concept_vocab_set]` (cooc.py:286). Then for each focal position i and each j in [i−w, i+w], j≠i: `cooc_matrix[fi, ci] += 1.0` (294-303).
  - `tokenized_docs` is one flat list per paper (ingestion/base.py:12), so windows cross sentence boundaries.
  - Pairs are counted per window instance, not once per paper.
  - The matrix is symmetric because both focal sides count.
  - Repeats of the same concept land on the diagonal. The diagonal is included in `total_pairs = cooc_csr.sum()` (307) but never used.
  - Param: w = 5 (yaml:8).
  - Tests: no hand-worked window count; only smoke tests on `extract()`.
  - [MISMATCH] yaml:5 says "Number of tokens on each side of a focal token". It is concept positions, so the actual token span is unbounded.
  - [METHOD-Q] No distance weighting.

- **A6 PMI / PPMI.**
  - Formula: `p_ij = count_ij / total_pairs`, `p_i = count_i / total_tokens`, `pmi_val = math.log2(ratio)` (cooc.py:503-511).
  - A pair is skipped if `count_ij &lt; eff_min_edge_weight` (493) or `pmi_val &lt; cfg.min_pmi` (513). Only the upper triangle is computed, then copied (491, 517-518).
  - The marginals are concept token counts (290, 323).
  - **No smoothing** (no α=0.75 context-distribution smoothing, no add-k). Log base 2.
  - Tests: `test_pmi_formula_manual` checks a hand example (log2((4/8)/(0.5·0.5)) = 1.0). Also a threshold test, a symmetry test and an empty-input test. Nothing checks that `extract()` passes consistent `total_pairs` and `token_counts`.
  - [METHOD-Q] The joint probability is divided by `total_pairs`, the marginals by `total_tokens`. `total_pairs` is about 2w·T only when a sequence has at least 11 concepts. For short abstracts every window is truncated, so `total_pairs` is smaller than 2w·T. That pushes all PMIs up by log2(2wT / total_pairs), on top of a concept-specific distortion, so the PPMI zero point is off. The standard form uses the matrix's row and column sums for the marginals.
  - [MISMATCH] `min_pmi = 0` keeps PMI = 0 at line 513, but `_build_graph` adds an edge only if `pmi_val &gt; 0` (571).

- **A7 Graph construction.** Every concept becomes a node, including ones with no surviving edge (cooc.py:558-564). Edges carry `pmi_score` and `raw_count` (571-578).
  - Tests: edges have `pmi &gt; 0` and `raw_count ≥ 0`.
  - [METHOD-Q] Isolated nodes become singleton communities. They then appear as connectivity columns, count towards `total_communities`, and take part in every ARI comparison (ARI = adjusted Rand index, a partition-agreement score). Every run puts them alone, which inflates agreement. The count on production data is unverified.

- **A8 Leiden.** Built on an igraph copy with sorted vertices: `la.find_partition(g, la.RBConfigurationVertexPartition, weights="weight", resolution_parameter=self.config.louvain_resolution, seed=…)` (cooc.py:833-846). Weights are `pmi_score`, with a fallback of 1.0 (836).
  - Param: resolution 1.0 (yaml:49, under the key `louvain_resolution`).
  - [DEFAULT] `n_iterations=2` and `max_comm_size=0` are left at the library defaults (leidenalg/functions.py:21).
  - Tests: **untested**. The fixture never sets `community_algorithm`, so the default "louvain" is used (cooc.py:90).

- **A9 Louvain.** `community_louvain.best_partition(graph, weight="pmi_score", resolution=resolution, random_state=seed)` (cooc.py:1061-1066). The logged modularity uses `community_louvain.modularity(partition, graph, weight="pmi_score")` (1069, 1587). That function has no resolution parameter (community_louvain.py:95), so it always uses γ = 1.
  - Tests: run through `cluster()`. They check node coverage and integer ids; no modularity values are checked.

- **A10 Reported partition (medoid).** Production settings: `community_algorithm: both`, `main_algorithm: leiden`, `partition_selection: medoid`, `n_partition_seeds: 20` (yaml:69, 79, 86, 87).
  - Seeds: `[base_seed] + [s for s in range(1, n + 50) if s != base_seed][:n]` (947). With seed 42 that is [42, 1..20], so 21 runs.
  - Pairwise ARI uses sklearn `adjusted_rand_score` on label vectors over sorted nodes (950-955).
  - `mean_ari = (ari.sum(axis=1) - 1.0) / (k - 1)`, then `best = int(np.argmax(mean_ari))`; the first maximum wins (956-957).
  - Tests: **untested**.
  - [BUG?] With `n_partition_seeds = 0`, k = 1, the division is 0/0, the result is NaN, and argmax returns 0 with a warning. There is no validation.

- **A11 Comparison partition and stability.**
  - When Leiden is the main partition, Louvain at the configured seed is the comparison (cooc.py:693-696).
  - `_leiden_comparison` records the ARI between them, modularity from `nx.community.modularity(..., weight="pmi_score", resolution=...)` (859-861), and the number of internally disconnected communities in the **main** partition (909-913).
  - Stability is computed over the 20 non-selected runs (970-1002). The other stability paths hard-code `n_runs=20` (773, 780) and seeds 1..20 (1014, 1572).
  - [MISMATCH] yaml:66-68 says this field counts internally disconnected **Louvain** communities. With Leiden as main it measures Leiden, which by construction should always give 0.
  - Tests: the Leiden paths are untested. The Louvain bootstrap runs inside `cluster()`, but its output is never asserted.

- **A12 Community names.** Each community is named after its member with the highest weighted degree (by `pmi_score`) inside the community (cooc.py:864-871, 1081-1091). Untested.

- **A13 Connectivity table (year × community).** (Papers in year y with at least one token from community k) ÷ (papers in year y) × 100, rounded to 1 decimal (cooc.py:1153-1165). Papers without a year are dropped.
  - Period windows use the same formula (1170-1207), but `period_windows: []` (yaml:93), so this table is never produced.
  - Tests: shape (years × communities) and values in [0, 100] only. Period windows untested.
  - [METHOD-Q] This is document prevalence, not Leximancer connectivity (a theme's co-occurrence strength relative to the top theme). Singleton communities appear as columns.

- **A14 Community summaries.**
  - `top_concepts`: top-10 by weighted degree inside the community (1276-1281; yaml:44).
  - `mean_pmi`: mean PMI of edges inside the community (1284-1289).
  - `doc_coverage_pct`: share of papers containing at least one community concept (1292-1300).
  - Cohesion (1438-1504): `intra` = mean of the upper-triangle cosines; `nearest` = the other community with the highest mean cross-cosine; `cohesion_quality = intra - nearest`.
  - Neighbours per top concept: `k=3, min_sim=0.0` hard-coded (1256).
  - Tests: required keys present and coverage in [0, 100]. The cohesion maths is **untested**.

- **A15 Second-order similarity (`concept_neighbours`).**
  - Builds the PPMI adjacency matrix as float32, L2-normalises the rows, computes `cosine = ppmi_unit @ ppmi_unit.T`, and sets the diagonal to 1 (1372-1388).
  - `top_k_neighbours_table` takes a descending argsort excluding the concept itself and stops at the first value ≤ `min_sim` (1413-1435).
  - The CSV uses `k=10, min_sim=0.0` hard-coded (1701-1703).
  - Tests: **untested**.
  - [METHOD-Q] An isolated concept has a zero row, so its cosine with everything is 0. Self-PMI is 0, so two linked concepts do not count each other as shared context.

- **A16 Persistence and visualisation.**
  - Writes `community_membership.csv` (1659-1671) and the connectivity parquet (1744-1747).
  - The pyvis view uses hard-coded `min_community_size=5`, `max_visible_nodes=90`, `edge_pmi_quantile=0.60` (1774-1776).
  - [MISMATCH] The pyvis footer says "Louvain reruns" even when Leiden is the main algorithm (2113).
  - The module docstring (cooc.py:9-13) and the `ConceptClustering` docstring (629) still describe Louvain.
  - `_build_connectivity_heatmap` is only used by `scripts/figures/rerender_cooccurrence_viz.py:19,77`.

## B. `src/litsynth/text_mining/community_tables.py`

- Only communities of size ≥2 get a row (community_tables.py:42-43). Labels are cut to 40 characters; up to 25 `top_concepts` are shown, but the summary only holds 10 (46, 50).
- The header labelled "Modularity" shows `stability_summary.modularity_mean` (201). That is the mean over the 20 non-selected seeds, not the modularity of the reported partition. "Stability ARI" is `mean_ari_to_main` (202).
- [BUG?] `_write_year_activity` reads `connectivity_table.csv` (129-131). `save_outputs` stopped writing that file (cooc.py:1639), so `community_year_activity.html` is never produced. The module docstring (3-11) still promises four files.
- [MISMATCH] The column header says "sorted by PPMI rank" (100); the concepts are actually sorted by weighted degree.
- Tests: **untested**. The function runs as a side effect of `save_outputs` in tests, with no assertions.

## C. Track B — `src/litsynth/text_mining/bertopic_model.py`

- **C1 Input text.** Papers passing `has_abstract` (bertopic_model.py:232-233). Text is `" ".join([title, abstract])` (235-240).
  - [METHOD-Q] SPECTER expects `title [SEP] abstract`; here a plain space joins them.

- **C2 Embeddings.**
  - Model loading tries `SentenceTransformer(name)` for the primary model, then the fallback, catching any `Exception` (379-391).
  - `encoder.encode(texts, batch_size=32, show_progress_bar=True, convert_to_numpy=True)` (351-356).
  - [DEFAULT] `normalize_embeddings=False`. This does not matter for UMAP with cosine distance.
  - Cache: `run_output_dir/embeddings.npy` (308-309). The cache key is `n_docs`, sha256 of the first 10 uids (12 hex chars), and sha256 of the texts joined by U+241F (16 hex chars) (318-338).
  - [BUG?] The model name is saved in the cache metadata (364) but never compared (334-338), so an array from the fallback model (MiniLM, 384-d) can be reused silently. Any exception, such as a network error, switches to the fallback with only a warning.
  - Tests: `test_cache_creates_files` and `test_cache_hit_on_second_call` (arrays equal). Both use MiniLM and are skipped when the model is not cached locally. Cache invalidation on changed text is untested.

- **C3 UMAP.**
  - Clustering: `UMAP(n_neighbors=30, n_components=5, min_dist=0.0, metric="cosine", random_state=self.seed, n_jobs=1)` (422-429).
  - 2D view: `min_dist=0.1` hard-coded (441).
  - Config: yaml:37-52.
  - Tests: `test_no_nan_in_umap_output` (no NaN, correct shape).
  - [MISMATCH] The yaml:30-36 comment says n_neighbors = 20 and "~477 abstracts"; the value is 30. The module docstring (17-22) says 10 / 8 / 3. The pydantic defaults are 10 / 8 / 3 (75, 87-88).

- **C4 HDBSCAN.** `HDBSCAN(min_cluster_size=20, min_samples=5, cluster_selection_method="eom", prediction_data=True, core_dist_n_jobs=1)` (478-484).
  - [DEFAULT] Euclidean metric, `cluster_selection_epsilon=0`.
  - Hard-coded warning thresholds: fewer than 3 or more than 25 clusters (505, 510).
  - [MISMATCH] The yaml:56-60 and 62-65 comments say min_cluster_size = 15.

- **C5 BERTopic fit.** [MISMATCH/BUG?] The docstring (534-536) and comments (589-593, 616-618) say the pre-computed UMAP and HDBSCAN are not refit. In fact the code passes a **fresh, unfitted** `UMAP` (594-601) plus the already-fitted HDBSCAN. BERTopic 0.17.4 `fit_transform` always runs `_reduce_dimensionality` (calls `umap_model.fit_transform`, _bertopic.py:477, 3931) and `hdbscan_model.fit` (3986).
  - Consequences: the `umap_5d` argument is unused, and the labels from `_run_hdbscan` are only diagnostic.
  - Whether the result matches is unverified: it is identical only if UMAP is deterministic across two fits at the same seed.

- **C6 c-TF-IDF vectoriser.** `CountVectorizer(ngram_range=(1, 3), stop_words=list(custom_stops), min_df=2)` on raw text (572-576). All three are hard-coded literals.
  - Stop list: sklearn English plus `config/stopwords/flow/stopwords.txt` for **every** corpus (564; the code marks this as a known issue at 560-563).
  - [DEFAULT] lowercase, default `token_pattern`, no lemmatisation.

- **C7 `ClassTfidfTransformer`.** [BUG?/MISMATCH] It is never constructed; `ctfidf` is only referenced in the settings classes (93-99, 150).
  - `ctfidf.reduce_frequent_words: true` and `bm25_weighting` (yaml:79, 83) are therefore ignored.
  - BERTopic falls back to `ClassTfidfTransformer()` with `reduce_frequent_words=False` (_bertopic.py:256, and again in `update_topics` at 1559).

- **C8 Topic representation.** `MaximalMarginalRelevance(diversity=0.3, top_n_words=15)` (583-587); `BERTopic(..., top_n_words=15, calculate_probabilities=True)` (606-614).
  - Dead config keys: `top_n_words_display`, and all of `topic_reduction.*` (yaml:98, 107-113). No code reads them.

- **C9 Outlier reduction.** `reduce_outliers(texts, topics_, strategy="distributions", threshold=0.1)` (655-660).
  - In 0.17.4 this calls `approximate_distribution(outlier_docs, min_similarity=0.1)` with `window=4, stride=1`, and assigns the argmax if any value is non-zero (_bertopic.py:2489-2493, 1204-1214). It uses token-window c-TF-IDF similarity, not HDBSCAN probabilities.
  - Then `update_topics(texts, topics=new_topics, vectorizer_model=..., representation_model=...)` (661-666). c-TF-IDF **is** recomputed.
  - [DEFAULT] `update_topics` defaults `top_n_words=10` (_bertopic.py:1493), so `self.top_n_words` drops from 15 to 10. The keyword lists stay at 15 because MMR is given its own `top_n_words=15`.
  - `probabilities_` is not updated after reassignment.
  - [MISMATCH] yaml:116-122 and code comment 653-654 describe a "document-topic probability distribution". The threshold is actually a minimum cosine similarity.
  - [METHOD-Q] `topic_probability` for a reassigned paper (793-794) is its HDBSCAN soft membership in the new topic, not the evidence used to reassign it.

- **C10 Labels.** Topic labels are the `topic_info["Name"]` field (783). LLM labelling is disabled (yaml:103). The prompt hard-codes "Csikszentmihalyi's 1975 flow theory" for every dataset (735).
  - Tests overall: K within [2, 30], |K_a − K_b| ≤ 3, uid completeness, column presence. No checks on c-TF-IDF or outlier reduction.

## D. Track C — `src/litsynth/text_mining/classical.py` (LSA, LDA, NMF)

- **D1 Seed.** `self.seed: int = getattr(settings, "seed", 42)` (classical.py:283). `Settings` has only `paths`, `preprocessing` and `reproducibility` fields (config.py:119-133).
  - [BUG?] Track C always uses 42; `reproducibility.random_seed` never reaches it.
  - The tests hide this with a stub settings object that sets `seed = 42` (test_classical.py:97-102).

- **D2 TF-IDF.** `TfidfVectorizer(tokenizer=str.split, token_pattern=None, max_df=0.95, min_df=3, max_features=3000, ngram_range=(1, 1), sublinear_tf=True)` on space-joined tokens, papers in sorted uid order (305-319).
  - A raw count matrix over the same vocabulary is built for LDA (347-353).
  - [DEFAULT] `norm="l2"`, `smooth_idf=True`, `lowercase=True`.
  - [MISMATCH] pydantic defaults are 0.90 / 5000 / [1, 2] (103-107).
  - Tests: vocab overlap ≥80%, matrix shape, uid coverage.

- **D3 LSA.** `TruncatedSVD(n_components=K, algorithm="randomized", n_iter=10, random_state=seed)` on the TF-IDF matrix (414-420).
  - Top words: rank by absolute weight, keep positive weights, take 10 (977-982). This equals the top positive weights.
  - Document–topic weights: U·Σ, shifted by the row minimum and divided by the row maximum (472-474).
  - Assignment: argmax (1135).
  - [METHOD-Q] The argmax is over signed coordinates; for uncentred TF-IDF the first component is the all-positive direction. How many papers land on topic 0 is unverified.
  - Tests: shape, values in [0, 1], K within range.

- **D4 LDA.** `LatentDirichletAllocation(n_components=K, max_iter=200, learning_method="online", learning_offset=50.0, doc_topic_prior=0.1, topic_word_prior=0.01, random_state=seed, n_jobs=-1)` fit on counts (531-547).
  - [DEFAULT] `batch_size=128`, `learning_decay=0.7`, `max_doc_update_iter=100`, `mean_change_tol=1e-3`.
  - Tests use priors = None and `max_iter=20` (test_classical.py:54-64). They check rows sum to 1, and that the optimum is at least as good as K_min. The second check is circular: an argmax can never be worse than one of its candidates.

- **D5 NMF.** `NMF(K, init="nndsvda", solver="mu", l1_ratio=0.0, alpha_W=0.0, alpha_H=0.0, max_iter=500, tol=1e-4, random_state=seed)` (647-657). W rows are normalised to sum to 1 (706); assignment is argmax.
  - [METHOD-Q] The nndsvda initialisation and the "mu" solver are deterministic, so the three seeds give the same fit, std = 0, and "stability" = 1 trivially.
  - [MISMATCH] pydantic defaults are `solver "cd"` and alpha 0.1 (136-139).
  - Tests use `init="random"` and `solver="cd"`. The production NMF configuration is **untested**.

- **D6 Choosing the number of topics (K).**
  - Grid: `range(5, 21, 1)` (396-400, 513-517, 629-633).
  - Seeds per K: 3, `self.seed + seed_offset` (412-413).
  - Score: `CoherenceModel(topics=topics_list, texts=tokenized_docs, dictionary=Dictionary(tokenized_docs), coherence="c_v", topn=10, processes=1)` (1105-1113). The reference texts are the same tokenized corpus (intrinsic coherence).
  - [DEFAULT] c_v sliding window 110 (gensim coherencemodel.py:83-84).
  - Rule: `optimal_n = max(means, key=means.__getitem__)` (439, 564, 675). Ties go to the smallest K. There is no elbow or penalty term. The final model is refit at the base seed, not at the best-scoring seed.
  - [BUG?] Any exception during scoring returns 0.0 (1114-1116), which then silently enters the argmax.
  - Tests: no check of the selection rule or of any c_v value.

- **D7 `compare_all`.** It is **not called** by `runner._classical` (runner.py:202-235) or by any script.
  - So the `extra_coherence`, `diversity` and `stability` fields written to `*_topic_words.json` are just the dataclass defaults (classical.py:1286-1288).
  - `comparison.jaccard_threshold` (yaml:105) is unused; the code hard-codes 0.20 (1165) and 0.10 (1203).
  - The "IRBO" score is `Σ w_k·overlap@k / Σ w_k` with `w_k = (1−p)p^{k−1}` (1061-1069). This is a normalised, truncated RBO similarity. "IRBO" in the literature usually means *inverted* RBO, a diversity measure.
  - BERTopic keywords are converted with `" "→"_"`. gensim then drops words not in its dictionary, and raises if a topic has no known words at all, which turns that metric into NaN (coherencemodel.py:445-453).
  - Tests: diversity hand example = 1.0; IRBO on identical lists = 1 and on disjoint lists = 0; value ranges and table shapes.

- [MISMATCH] Which methods production runs:

  | Source | What it says |
  |---|---|
  | classical.yaml:22-26 | production runs NMF only |
  | classical.yaml:35 | all three methods enabled |
  | classical.py:194-200 | production set is `["nmf"]` |
  | temporal.py:269-272 | production is NMF-only |

## E. Temporal — `src/litsynth/text_mining/temporal.py` and `src/litsynth/pipeline/temporal.py`

- **E1 Years.**
  - Source: the papers parquet, which holds only papers with an abstract. Rows without a year are dropped (temporal.py:230-245). The year range comes from the data (196-198).
  - Low-confidence years are those with fewer than 3 papers (`ppy &lt; 3`; config/temporal.yaml:13). They are flagged only, never excluded (252-256).
  - [MISMATCH] The log message says "&lt;=%d" (287); the code uses `&lt;`.
  - Tests: `test_low_confidence_years_flagged` recomputes the same expression, so it is circular. It needs run 65fb1dd7b268's files and skips otherwise.

- **E2 Track A table in temporal.** Reads the co-occurrence parquet and keeps the top 10 columns by mean (330-345).
  - [METHOD-Q] Track A means are over years that have papers; the model-track means include zero-paper years (395-399).

- **E3 Model tracks.** `count / n_total * 100`, rounded to 2 decimals (403-404). BERTopic outliers are removed from the numerator only (379-382).
  - [MISMATCH] The docstring (370-373) says outliers are excluded from the denominator, then says the denominator is always all papers.
  - Tests: BERTopic row sums ≤100.05.

- **E4 Dynamic BERTopic.**
  - Loads the saved model (482-487).
  - Windows: per-dataset windows if present, else the default list (489); there is a contiguity check (494-496).
  - Each paper's timestamp is the start year of its window, with `nr_bins=None` (499-501).
  - Call: `topics_over_time(docs, timestamps, global_tuning=True, evolution_tuning=True, nr_bins)` (507-513).
  - [BUG?] pipeline/temporal.py:116-119 passes the **abstract only**, for papers that have a year. BERTopic builds a table pairing `docs` with `self.topics_` position by position. If any abstract paper lacks a year, the lengths differ and a `ValueError` aborts `run_temporal` before the trend charts are written; the runner catches and logs it (runner.py:122). Even when lengths match, these texts differ from the title+abstract texts the global c-TF-IDF was fit on, and the two are averaged.
  - Whether MMR is reapplied after loading the saved model is unverified.
  - Tests: column presence; `nr_bins == settings.nr_bins`, which passes only because the 10 explicit windows happen to equal `nr_bins` = 10.

- **E5 Cross-track agreement and Gini.**
  - Pearson r per year between two tracks' vectors, each truncated to the shorter length (703-712).
  - [BUG?/METHOD-Q] The columns are different topics from different models, each ordered by prevalence; nothing aligns them. r measures how similar the two prevalence profiles look, not whether the tracks agree on themes.
  - The comment at 682 ("union of all topics, outer join") is false.
  - Hard-coded agreement cut-offs: 0.7 and 0.4 (751-756).
  - Gini at 171-183.
  - The pipeline never calls any of this.
  - Tests: r in [−1, 1]; Gini hand values ([100, 0, 0] ≈ 2/3; uniform ≈ 0).

- **E6 Wilden-style table.** "—" below 5.0, 0 decimals, asterisk on low-confidence years, years descending (781-805). Used only in tests.

## F. Diachronic — `src/litsynth/text_mining/diachronic.py`

- **F1 Vocabulary.** The sorted node ids of `concept_network.json` (979-985), including isolated nodes. Fallback: `community_summary.json` `top_concepts`.

- **F2 Central terms.** The configured terms that exist in the vocab; otherwise the top 5 by DF (174-195).

- **F3 Windows.** Explicit inclusive windows `[[1984,2010],[2011,2018],[2019,2026]]` (config/diachronic.yaml:42-45), converted to `(a, b+1)` (205-211). Fallback: size/step 5 (212-220).

- **F4 Per-window PPMI row.**
  - Co-occurrence at paper level. `pmi = math.log(c_co) + log_n - math.log(c_df) - log_term`, kept only if &gt; 0 (266-281).
  - `n_papers` counts every paper in the window, including those with no concepts (246).
  - Natural log. No smoothing and no minimum co-occurrence count.
  - [MISMATCH] The docstring (237-240) says this is the same definition as the Track A co-occurrence graph. It is not: Track A uses ±5 concept-position windows, log base 2 and token-count marginals.
  - [METHOD-Q] A neighbour seen together with the term only once gets PMI ≈ ln(n / term_df), the maximum possible. Such one-off co-occurrences can dominate the top-K neighbours.

- **F5 Making windows comparable.** All windows share one fixed concept index, so no alignment step is needed.
  - Cosine between the term's rows (288-294).
  - Baseline: the first window where the row is non-zero **and** `term_df ≥ min_baseline_df` (5) (370-374).
  - Previous: the immediately preceding window, whatever its df (380-383).
  - Either cosine is NaN if a vector is all zero.

- **F6 Neighbours.** `top_k = 15`; stop at the first value below `min_pmi` (0.0) or ≤0 (344-362).

- **F7 LLM narrative step.**
  - `llm.enable: true` (diachronic.yaml:69). The runner passes `None`, so the config decides (runner.py:48-49; pipeline/diachronic.py:67-68, 82-83).
  - Cache key: `sha256(provider.name + "::" + prompt)[:16]` (457-459).
  - [MISMATCH] The docstring says "sha256(prompt+model)" (429-430).
  - [BUG?] The prompt labels each neighbour window as `ws + window_size_years - 1` (542). With explicit windows, 1984–2010 is labelled "1984-1988". The constellation subplot titles (657-669) and the plot title "5-year windows" (836) make the same mistake.
  - [MISMATCH] bertopic.yaml:103 says "no language model anywhere in the pipeline"; the diachronic step's LLM is enabled.
  - [MISMATCH] pipeline/diachronic.py:13 lists `viz/drift_timeline.html`; the code writes constellation files instead, and a test asserts that `drift_timeline.html` is *not* written.
  - Tests: baseline cosine = 1.0; synthetic drift gives a minimum below 0.5. Not tested: hand-computed PMI, the `min_baseline_df = 5` rule (the fixture sets 1), explicit windows, `_build_prompt`.

## G. Pipeline orchestration

- **Stage order** (`src/litsynth/pipeline/runner.py`:75-145):
  1. Ingestion
  2. Preprocessing (cached per run)
  3. Track A co-occurrence → Track C classical → Track B BERTopic
  4. Temporal, only if BERTopic's `topic_keywords.json` exists
  5. Diachronic, only if Track A's `community_summary.json` exists
  6. Paper index, only if BERTopic output exists

  Stages 4–6 run inside `_guarded`, which logs and swallows exceptions (172-179).

- **Skip rules.**

  | Stage | Skipped when this file exists |
  |---|---|
  | Track A | `community_summary.json` (runner.py:184) |
  | Track C | `nmf_topic_words.json` (206) |
  | Track B | `topic_barchart.html` (240; written by visualization/topic_plots.py:663) |
  | 4, 5, 6 | never skipped; always re-run |

- **Resume problems.** [BUG?]
  1. `community_summary.json` is written (cooc.py:1687) before the connectivity parquet (1744). A crash in between leaves Track A "complete", so the rerun skips it and temporal then fails on the missing parquet (temporal.py:261-263).
  2. An earlier NMF-only run leaves `nmf_topic_words.json` behind. A later `--research-classical` run is skipped, so LDA and LSA are never produced.
  3. Temporal is gated only on BERTopic output, but it also needs Track A's parquet and the NMF parquet.

- **Seed threading.**
  - Track A: `settings.reproducibility.random_seed` (cooc.py:662, 1056).
  - BERTopic: `self.seed` reaches all three UMAP calls (427, 443, 599). HDBSCAN uses no random generator. The encoder is not bit-identical across processes (comment at 303-307).
  - Track C: always 42 (D1).
  - Stability seeds: 1..20, hard-coded.
  - Temporal and diachronic: deterministic, no seed.
  - `run_summary.json` records the configured seed (runner.py:161), which may not be the seed Track C actually used.

- **What each downstream stage reads.**
  - Temporal: `papers_{run_id}.parquet`; Track A `connectivity_table.parquet`; BERTopic `doc_topics.parquet`, `topic_keywords.json` and the saved model; LDA parquet (optional); NMF parquet (temporal.py:230-281; pipeline/temporal.py:82, 98-99).
  - Diachronic: the cached processed corpus plus Track A's `concept_network.json` (pipeline/diachronic.py:61-62).
  - Paper index: all of the above, plus `community_membership.csv`, `concept_network.gexf` and `tokenized_{run_id}.json` (paper_index.py:283-305).

- **Paper → primary community** (`src/litsynth/pipeline/paper_index.py`).
  - `Counter(partition[tok] for tok in tokens if tok in partition)`, then `most_common(1)` (332-336). This counts token occurrences, although the column is named `n_concepts_in_primary`. Ties go to the first community seen.
  - `cooc_strength_pct = n_primary / total × 100` (393-397).
  - Legacy fallback: Louvain re-run with `random_state=42` (319-321).
  - [MISMATCH] The docstring (21-22) says BERTopic covers papers with no abstract; `fit` filters them out with `has_abstract`.
  - Tests: none.

---

## (a) Hard-coded numeric literals

- **cooc.py:**
  - 773, 780: `n_runs=20`
  - 947: `range(1, n + 50)`
  - 1014, 1572: stability seeds start at 1
  - 1165, 1204: rounding to 1 decimal
  - 1256, 1816: `k=3`
  - 1702: `k=10`
  - 1256, 1702: `min_sim=0.0`
  - 1532-1533: defaults `n_runs=20`, `resolution=1.0`
  - 1774-1776: `5`, `90`, `0.60`
  - 836: fallback weight `1.0`
  - visual constants: 1849-1855, 1906-1940, 1947 (`12`, `30`), 1993 (`4`), 2051
- **community_tables.py:** 42 (`2`), 46 (`40`), 50 (`25`), 145 (`100.0`).
- **bertopic_model.py:**
  - 441: `min_dist=0.1`
  - 428, 444, 600: `n_jobs=1`; 483: `core_dist_n_jobs=1`
  - 505 / 510: `3` / `25`
  - 573-575: `(1, 3)` and `min_df=2`
  - 319-323: uids `[:10]`, hashes `[:12]` / `[:16]`
  - 713, 719: `10`, `50`
- **classical.py:**
  - 283: default seed `42`
  - 337: top `20` (logging only)
  - 474, 706, 786: `1e-10`
  - 1165: `0.20` (duplicates the config value, which is unused)
  - 1203: `0.10`
- **temporal.py:** 80-97 (fallback defaults copied from the yaml); 404 (round to 2); 447 (`9999`); 751, 753 (`0.7`, `0.4`).
- **diachronic.py:** 81-94 (fallbacks); 349 (`-1.0`); 615 (`top_k=8`); 851 (`6`).
- **paper_index.py:** 320 (`random_state=42`).

Pydantic defaults that differ from the shipped yaml:
- cooc.py: 84, 90, 94, 103
- bertopic_model.py: 75, 87-88, 118
- classical.py: 103-107, 118, 121-122, 136-139, 200

## (b) Public or pipeline functions with no assertion-level test

- **cooc.py:** `compute_concept_similarity`, `top_k_neighbours_table`, `community_cohesion_separation` and `bootstrap_louvain_stability` (they run inside `cluster()` but nothing is asserted). All Leiden and medoid methods. `_compute_connectivity_windows` (runs, but never with windows). `_load_concept_stoplist` and real noun-chunk extraction.
- **community_tables:** `write_community_tables`.
- **bertopic_model.py:** `_reduce_outliers` and `_fit_bertopic` content; `_generate_llm_labels` (runs only with an API key). The test classes are skipped when the MiniLM model is not cached.
- **classical.py:** production NMF and LDA configs; the K-selection rule.
- **temporal.py:** `_select_top_topics`, `save_temporal_metadata`, `_write_wilden_xlsx` (also unused). The whole module's tests need run 65fb1dd7b268 on disk and skip otherwise.
- **diachronic.py:** `generate_narratives` (only the disabled path is tested), `_build_prompt`, `_build_neighbor_rank_flow` (also unused), explicit windows.
- **pipeline/:** `run_pipeline`, `run_temporal`, `run_diachronic`, `build_paper_index`, `_save_cooccurrence_papers`, `_assign_paper_ids`, `_build_combined_methods_table` — all **untested**. `tests/pipeline/` only contains `test_bibliometrics.py`.

## (c) Where tracks depend on each other

- `classical.compare_all` takes a `BERTopicResult` (type import at classical.py:88; body 729-941), but the pipeline never calls it.
- Diachronic is built entirely on Track A output: it uses Track A's vocabulary from `concept_network.json`.
- Temporal reads all three tracks' outputs (temporal.py:261-281), and its cross-track correlation mixes them directly.
- The paper index reads all three tracks.
- `runner.py`: temporal and the paper index are gated on BERTopic output (119, 137).
- Shared inputs:
  - every track uses the same `ProcessedCorpus`;
  - BERTopic imports `has_abstract` from preprocessing (bertopic_model.py:232);
  - BERTopic uses the flow stop list for every corpus (bertopic_model.py:564).
