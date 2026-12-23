<!-- Provenance: Explore agent report, methods-review planning session, 2026-12-10.
     Saved verbatim, except that absolute home paths were shortened to repo-relative
     ones. File:line references refer to tag v0.2-pre-review.
     Findings marked verified were checked by the agent; unmarked ones are leads, to be
     re-verified in their stage before any decision rests on them. -->

# Evidence inventory: evaluation layer, evidence scripts, LLM track and RAG

All paths are under . Each section gives the full path once, and the bullets under it cite `Lnn` in that file.

**How this was gathered.** CRG returned 0 nodes for both `semantic_search_nodes` and `query_graph tests_for`. `.venv/bin/graphify` does not run because its shebang points at an old checkout path. `~/.local/bin/graphify query` ran but returned no EXTRACTED rows for these modules. So everything below comes from reading the files in full, plus grep. I checked library behaviour in the installed gensim 4.4.0 source. I checked model, API and pricing facts against the bundled claude-api skill docs.

## 1. Evaluation layer

### src/litsynth/evaluation/coherence.py

**Topic coherence (c_v, c_npmi, u_mass)**
1. What it computes: topics are cut to topn, then passed to gensim. `topics_list = [filtered[k][: self.cfg.topn] for k in topic_ids_sorted]` → `CoherenceModel(topics=topics_list, texts=tokenized, dictionary=self._gensim_dict, coherence=metric, topn=self.cfg.topn, processes=self.cfg.processes)`. The reference texts are every document in `corpus.tokenized_docs`, title-only ones included. The dictionary is `Dictionary(tokenized)` with no `filter_extremes`.
2. Location:
   - Main logic L128-167. Topic −1 is dropped (L129). Empty input gives a score of 0.0 (L130-132).
   - If per-topic scoring fails, every topic gets the mean (L158-160). Any other exception sets the whole model to NaN (L161-167).
   - Reference corpus loaded at L306-307.
3. Parameters:
   - metrics, topn=10 and processes=1 come from config/evaluation.yaml L16-18.
   - Sliding windows are gensim defaults: c_v 110, c_npmi 10, u_mass uses document co-occurrence (gensim coherencemodel.py L83-89). [DEFAULT]
4. Tests: tests/evaluation/test_coherence.py has test_c_v_score_range (0 ≤ c_v ≤ 1, not NaN), test_per_topic_scores_count, test_outlier_excluded, test_empty_topic_words_returns_zero, test_all_metrics_present, plus loader shape tests. They need a real run and skip without one (tests/evaluation/conftest.py L26-52). No test checks a hand-computed value.
5. Flags:
   - [MISMATCH] `reference_corpus: processed` (evaluation.yaml L19) is never read by `CoherenceConfig.from_yaml` (L44-53).
   - [DEFAULT][BUG?] gensim `_ensure_elements_are_ids` (coherencemodel.py L445-453) silently drops top words that are not in the dictionary. If a whole topic is out of vocabulary, it raises ValueError, and the model becomes NaN.
   - Multi-word phrases: the BERTopic loader joins them with "_" (L251); the cooccurrence loader does not (L289).
   - In run 65fb1dd7b268, BERTopic `topic_keywords.json` holds unlemmatised forms ("employees", "tourists", "emotions affect"). These are out of vocabulary against the lemmatised reference corpus and get dropped. NMF and cooccurrence words are lemmas. So BERTopic is scored on fewer than 10 words and the others on 10. [METHOD-Q]
   - [METHOD-Q] Models are compared on c_v across different K, and the same corpus is used both to fit and to score.

### src/litsynth/evaluation/diversity.py

**Proportion of unique words**
1. Computes `total = n_topics * topn; proportion_unique = len(set(all_words)) / total`.
2. L91-93.
3. topn=25, from evaluation.yaml L31.
4. Tests: none for the denominator.
5. [BUG?] The denominator uses the configured topn, not the actual list length. NMF and cooccurrence lists have 10 words (checked in 65fb1dd7b268), so their maximum is 0.4. BERTopic lists have 30 words cut to 25, so their maximum is 1.0.

**Pairwise Jaccard diversity**
1. Mean over all topic pairs of `1 − |A∩B|/|A∪B|`. Returns None when there are fewer than 2 topics.
2. L96-110.
3. Same topn=25.
4. Tests: tests/evaluation/test_diversity.py checks identical topics → 0 and disjoint topics → 1 (both hand-computable), single topic → None, and outlier excluded.
5. [METHOD-Q] BERTopic is measured on 25-word sets and NMF and cooccurrence on 10-word sets, so the scores are not comparable.

### src/litsynth/evaluation/stability.py

**Coefficient of variation across seeds**
1. `std = float(np.std(arr, ddof=1)); cv = std / (abs(mean) + 1e-10)`. Models in `_DETERMINISTIC_MODELS = frozenset({"cooccurrence", "bertopic", "llm"})` get CV = 0.
2. Location:
   - L30 and L85-105.
   - Classical per-seed scores are read from `coherence_grid_{method}.csv` at K = len(topic_words.json) (L158-170).
   - `_load_cooccurrence_score` and `_load_bertopic_score` return [] (L177-185).
3. Parameters: the epsilon 1e-10 is hardcoded. [MISMATCH] evaluation.yaml `n_seeds: 3` and `seeds: [42,43,44]` (L22-23) are not used here.
4. Tests: UNTESTED.
5. Flags:
   - [METHOD-Q] BERTopic is labelled deterministic, but the repo's own 10-seed sweeps give K from 14 to 24 (comment in config/models/flow/bertopic.yaml).
   - [BUG?] Any model with ≤ 1 score gets `is_deterministic=True` (L87).
   - [METHOD-Q] CV is computed on the same c_v grid that chose K.

### src/litsynth/evaluation/interpretability.py

**Human ratings**
1. Asks for a 1-5 rating per topic with `input()` (L130-136), validates it (L141), appends it to a CSV (L223-231) and summarises mean and SD (L198-209).
2. Location as above.
3. `enabled: false` and `rater_id` in evaluation.yaml L40-41.
4. Tests: UNTESTED.
5. Flags:
   - [METHOD-Q] One rater only; there is no inter-rater reliability.
   - [BUG?, cosmetic] `print("='*60")` prints the literal string (L122).

### src/litsynth/evaluation/comparison.py

**Composite score**
1. Formula: `composite = w_coh*coh + w_stab*stab + w_div*div + w_human*human`, where:
   - `coh = max(0, min(1, c_v))`, or 0 if NaN
   - `stab = max(0, min(1, 1 − cv))`
   - `div = Jaccard`
   - `human = mean_rating/5`
2. L278-337. The docstring at L12-18 matches the code.
3. Weights 0.40 / 0.25 / 0.25 / 0.10 (evaluation.yaml L54-57). Primary metric c_v (L44).
4. Tests: tests/evaluation/test_comparison.py has test_composite_score_range (result in [0,1]), test_ranking_consistent_with_scores and a discovery test. None checks a hand-computed composite.
5. Flags:
   - With no human ratings, `w_human = 0` and the other weights are NOT renormalised, so the maximum is 0.90.
   - If Jaccard is None, the weights are renormalised over coh + stab + human (0.533 / 0.333 / 0.133) and then human is set to 0, so the maximum is 0.867. Single-topic models therefore have a different ceiling. [METHOD-Q]
   - c_v is only clamped, although a comment calls it "normalised". c_npmi and u_mass are not used.
   - [METHOD-Q] Models marked deterministic get stab = 1.0 automatically.
   - [BUG?] A non-deterministic model with no seed scores falls back to a one-seed list, which gives CV 0 (L254-257).
   - [MISMATCH] `rank_ascending` and `highlight_threshold` are loaded (L111-112) but never used.
   - [METHOD-Q] `_generate_recommendation` contains hardcoded text recommending BERTopic (L423-433).

## 2. Tuning scripts

### scripts/tuning/tune_bertopic_seedaware.py

1. What it computes: `score = cv * dv * topic_count_penalty(k_med) * max(0.0, stability)`. These are mean c_v, mean diversity, the median K across seeds and the mean pairwise AMI. The penalty returns 1 inside [8,30], `k/8` below 8 and `max(0, 2 − k/30)` above 30.
2. Location: GRID L56, constants L58-60, penalty L63-69, score L118-124. Selection is `usable = df[df["n_collapsed"] == 0]; best = (usable if len(usable) else df).iloc[0]` (L139-140).
3. Parameters:
   - Grid hardcoded: n_neighbors [15,20,30,50] × min_cluster_size [10,15,20,30] × min_samples [5], 16 cells. [MISMATCH] This differs from experiments.yaml L9-17.
   - Seeds: the first 5 of experiments.yaml (L57, L75).
   - TOPN 10, COLLAPSE_K 3, TARGET_K (8,30).
   - AMI is `sklearn.adjusted_mutual_info_score` with its default arithmetic normalisation. [DEFAULT]
   - The embedded text is title + " " + abstract (L92, L100-101).
4. Tests: UNTESTED.
5. Flags:
   - [BUG?] `import bertopic_stability_sweep as sweep` (L79) fails. That module has been in scripts/robustness/ since the move to one package, and no .pth file or PYTHONPATH entry covers it.
   - It inherits `sweep._fit` and the missing stopword list (see §3).
   - [METHOD-Q] Selection uses c_v and diversity on the same corpus that the benchmark later evaluates.

### scripts/tuning/tune_bertopic.py (single seed, legacy)

1. What it computes: score = c_v × diversity × penalty. The penalty is `n/8` below 8 and `max(0.2, 30/n)` above 30.
2. Location: penalty L98-104, score L209-213, selection (highest score &gt; 0) L279-286.
3. Parameters:
   - GRID: mc [8,12,15,20] × nn [10,15,20] × ms [3,5] (L73-77); GRID_EXTENDED at L80-84.
   - min_dist 0.0, n_components 5, random_state 42, top_n_words 10 (L88-91).
4. Tests: UNTESTED. tests/text_mining/test_bertopic_model.py:134 only mentions it in a comment.
5. Flags:
   - [MISMATCH] It uses BERTopic's default CountVectorizer (no stopwords), no MMR and no outlier reduction (L174-180), so it does not match production.
   - c_v has no out-of-vocabulary filter (L129-137).
   - [MISMATCH] Above K = 30 its penalty differs from the seed-aware script's.

### scripts/tuning/tune_cooccurrence.py

1. What it computes: `score = max(0.0, modularity) * max(0.0, mean_quality) * readability`. Readability is the product of three scores. Each is 1 inside its target range; outside it is `max(0.2, 1 − |v − mid|/((hi − lo)·2))`.
2. Location: readability L76-86, score L236-241, medoid Leiden partition `clusterer._medoid_leiden_partition(sub, base_seed=...)` L216-218, selection `df.head(5).iloc[0]` L273-274.
3. Parameters:
   - Grid: mcf [3,4,6,9,12] × mew [2,3,4,6] × resolution [0.8,1.0,1.3,1.6] (L62-66).
   - Targets: communities (4,12), nodes (50,130), mean community size (5,50) (L69-71).
   - `max_concepts = max(300, …)` (L142-149).
   - Edges are kept only if `pmi_score &gt; 0` (L188).
   - Graphs with &lt; 5 nodes or &lt; 3 edges score 0 (L193).
4. Tests: UNTESTED.
5. Flags:
   - [METHOD-Q] `stability_ari` is computed but not scored (L223).
   - [METHOD-Q] The readability targets are the author's choice.

## 3. Robustness scripts

### scripts/robustness/bertopic_stability_sweep.py

1. What it computes, per cell × seed:
   - pairwise AMI across seeds and AMI against seed 42
   - K mean and SD (`np.std`, ddof 0)
   - collapse counts
   - c_v on topics with out-of-vocabulary words removed (topics with &lt; 2 words dropped, L161-169)
   - diversity, divided by the real list length
2. Location: metrics L238-262, `_fit` L135-158, embedding cache check (n_docs + uid_hash + model_name) L97-117.
3. Parameters:
   - DEFAULT_GRID "20:20,50:20,50:10", all 10 seeds, TOPN 10 (L72-74).
   - UMAP: 5 components, min_dist 0.0, cosine, n_jobs 1. HDBSCAN: eom.
   - Outlier reduction: "distributions" strategy, threshold 0.1.
4. Tests: UNTESTED.
5. Flags:
   - [BUG?] `_vectorizer` reads `PROJECT_ROOT/"src"/"preprocessing"/"stopwords.txt"` (L128). That file was deleted in the move to one package; it was identical to config/stopwords/flow/stopwords.txt (510 lines, checked with diff). The script now silently uses only sklearn's ENGLISH_STOP_WORDS.
   - [MISMATCH] It is described as production-equivalent, but it has no MMR, no reduce_frequent_words, and top_n_words 10 instead of 15.

### scripts/robustness/bertopic_embedding_stability.py

1. What it computes: AMI within one embedding (the seed effect) and AMI across embeddings at the same seed. A run counts as collapsed at K ≤ 3 (L168).
2. Location: encoder subprocesses L60-77, metrics L151-176.
3. Parameters: grid "50:20,20:20", 3 embeddings (L101-102).
4. Tests: UNTESTED.
5. Flag: it reuses `sweep._fit`, so it has the same missing stopword list.

### scripts/robustness/classical_stability.py

1. What it computes:
   - ARI and AMI on argmax(W) for each pair of seeds (L186, L192-193)
   - greedy matched Jaccard of top words (L88-105)
   - SD of c_v (ddof 0)
2. Location: `_top_words` L84-85, seed list L167.
3. Parameters: `--seeds 30`, `--lda-seeds 10` (L142-143).
4. Tests: UNTESTED.
5. Flags:
   - [BUG?] `seeds_all = list(DEFAULT_SEEDS) + [1000 + i for i in range(20)]` (L167). DEFAULT_SEEDS already contains 1000, so seed 1000 appears twice. The `fits` dict overwrites the first fit, the rows are duplicated, and `combinations` produces a (1000, 1000) pair with ARI = 1, which inflates agreement.
   - [METHOD-Q] Topic matching is greedy and order-dependent rather than Hungarian.
   - [METHOD-Q] For LSA, argmax runs over signed SVD components.
   - `_top_words` sorts LSA loadings without abs, while benchmark_tokenizers uses abs (L339).

## 4. Benchmarks

### scripts/benchmarks/benchmark_methods.py

**Coherence comparability**
1. What it computes: `_filter_topics_to_dict(min_words_per_topic=2)` removes out-of-vocabulary words and drops topics left with fewer than 2 words. It then computes c_v, c_npmi and u_mass with gensim.
2. L176-199 and L202-235.
3. TOPN 10 (L134); the minimum of 2 is hardcoded.
4. Tests: UNTESTED.
5. [METHOD-Q] This is the only step taken to make methods comparable. There is no K matching (K ranges from 3 to 23 in the outputs), no common vocabulary, and the windows are gensim defaults.

**Embeddings**
1. Variants: `allenai-specter` (sentence-transformers); `allenai/specter2_base` loaded with plain SentenceTransformer, so no adapters and a default mean-pooling layer; scincl and scibert via raw transformers with mean pooling and L2 normalisation (max_length 512, batch 16); mpnet; MiniLM. The embedded text is title + " " + abstract.
2. L114-121, L242-274, L1089-1092.
3. All hardcoded.
4. Tests: UNTESTED.
5. Flags:
   - [METHOD-Q] SPECTER2 is used without its adapters. Unverified: that the model card expects them, and which pooling the SciNCL card recommends.
   - [BUG?] `_production_specter_embeddings` accepts a cached file when only its row count matches n_docs (L280-298). It does not check the uid hash or the model.
   - [BUG?] `_production_vectorizer` uses the same missing stopwords path (L301-310).
   - `_fit_bertopic_like_production` has no MMR (L313-344).

**Seed aggregation and confidence intervals**
1. Mean, SD (ddof 1), and a t-interval using `tdist.ppf(0.975, n−1)` with 1.96 as fallback; also the median.
2. L347-400.
3. N_SEEDS 30 (L129-133).
4. Tests: UNTESTED.
5. [METHOD-Q] The interval reflects seed variance only. There is no bootstrap over documents.

**Tuned-configuration selection**
1. `pen = 1.0 if 8 &lt;= k_med &lt;= 30 else (k_med / 8 if k_med &lt; 8 else max(0.2, 30 / k_med))`; `score = cv*dv*pen*max(0, stab)`. The pick is the best score among cells with no collapse and score &gt; 0.
2. L403-405 and L440-461.
3. TUNE_SEEDS = first 5, TUNE_MIN_SAMPLES 5, TUNE_COLLAPSE_K 3. The grid comes from experiments.yaml (L66), but min_samples is ignored, so it runs 20 cells.
4. Tests: UNTESTED.
5. Flags:
   - [MISMATCH] experiments.yaml says 40 cells; the script runs 20.
   - [MISMATCH] The docstring says it uses the same rule as the seed-aware script, but above 30 it uses `max(0.2, 30/k)` instead of `max(0, 2 − k/30)`.
   - [METHOD-Q] Selection and the final comparison use the same c_v on the same corpus.

**Paired Wilcoxon test**
1. `wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")`. Stars at 0.05 / 0.01 / 0.001; "=" when the arrays are allclose.
2. L900-910.
3. Thresholds hardcoded.
4. Tests: UNTESTED.
5. Flags:
   - [METHOD-Q] No multiple-comparison correction across the all-pairs matrix, and no effect sizes.
   - [METHOD-Q] Runs are paired by seed index across different methods and embeddings. CTM is paired on its first 5 seeds through `zip`.
   - [MISMATCH] The docs say "Empty cell = not significant", but the cells always show the p-value.

**Other baselines**
- Top2Vec (L609-616): 30 seeds; UMAP n_neighbors 15, n_components 5; workers 4, min_count 2, speed "learn". It uses its own vocabulary and HDBSCAN defaults. [DEFAULT]
- CTM (L663-773): 5 seeds, fixed K = 10, 15 epochs, MiniLM contextual embeddings, contextual_size fallback 384.
- Classical methods (L776-805): scored once from the cached topic_words.json, with no seed variance. Their K was originally chosen by c_v. [METHOD-Q]
- Cooccurrence: only communities of size ≥ 5 count (L823-824).

**Results** (data/benchmark/benchmark_methods.csv):

| Method / variant | c_v | 95% CI | K |
|---|---|---|---|
| SPECTER | 0.4266 | [0.4212, 0.4320] | 17 |
| MiniLM | 0.4193 | | 23 |
| mpnet | 0.4184 | | 23 |
| SciBERT | 0.4063 | | 15 |
| SPECTER2 | 0.4044 | | 13 |
| SciNCL | 0.3542 | | 3 |
| Cooccurrence | 0.4590 | | 5 |
| LDA | 0.4365 | | 7 |
| LSA | 0.4761 | | 7 |
| NMF | 0.6075 | | 7 |

In the tuned run (benchmark_methods_tuned.md), SPECTER reaches 0.4346 at K = 15.

### scripts/benchmarks/benchmark_tokenizers.py

1. What it computes: for each tokenizer, LDA (30 seeds), NMF and LSA (1 seed each) at a fixed K, scored by c_v against that tokenizer's own reference corpus.
2. Location: N_TOPICS L76-80; seeds L85-88 and L510; TOPN, MIN_TOKEN_FREQ and MAX_VOCAB L89-91; TF-IDF settings from classical.yaml L489-495.
3. Parameters: K 7/7/7, TOPN 10, minimum frequency 2, vocabulary 50,000.
4. Tests: UNTESTED.
5. Flags:
   - [BUG?] STOPWORDS_PATH (L109) points at the missing file, so `_load_stopwords` returns an empty set.
   - [BUG?] The scispacy shim path `scripts/_scispacy_tokenize.py` (L222) is wrong; the file is in scripts/benchmarks/. Also .venv-scispacy is absent, so that tokenizer is skipped.
   - [METHOD-Q] Tokenizers are compared on c_v against different reference corpora. The file acknowledges this.
   - [MISMATCH] SD is reported as 0.0 when n_seeds == 1 (L535-536).
   - [MISMATCH] The markdown says seeds apply to "LDA + NMF", but the code only seeds LDA.
   - [MISMATCH] The HTML subtitle says "3 seeds".
   - [MISMATCH] A comment gives the NMF init as "nndsvd", but production uses nndsvda.

## 5. Analysis and replication scripts

All of these are UNTESTED.

- **scripts/analysis/method_agreement.py**
  - Pairwise AMI and ARI on papers both methods assigned, excluding BERTopic −1, with row-percentage crosstabs (L42-92).
  - No confidence interval and no significance test.
- **scripts/analysis/compare_runs.py**
  - AMI and ARI on shared uids. The headline figure counts −1 as a cluster; a variant without it is also reported (L84-102).
  - The crosswalk uses the argmax share.
  - [METHOD-Q] The "AMI ≥ ~0.7" threshold is a heuristic (L207).
- **scripts/analysis/connectivity_normalise.py**
  - Divides each row by its maximum and multiplies by 100; min_papers defaults to 5 (L35, L45-49).
- **scripts/replication/compare_wilden_to_published.py**
  - `match_corpus` (L159-211): matches on first-author surname (`surname_scopus` L88-98, `_INITIALS_RE` L84) and year within ±1 (YEAR_TOLERANCE L60). The second author must also match when there are ≥ 2 authors.
  - Matching is greedy and one-to-one, in 4 passes [(multi,0), (single,0), (multi,1), (single,1)], each picking the most-cited free candidate.
  - It reports Spearman and Pearson correlations and the median ratio (L284-287). The published figures are hardcoded (L56-58).
  - [BUG?] `pd.to_numeric(...) or 0` (L204): NaN is truthy, so it is not replaced by 0.
  - The top-500 list comes from `head(500)`, so ties are broken arbitrarily.
- **scripts/replication/compare_wilden_text.py**
  - TABLE1_CONCEPTS, LEMMA and DICTIONARY are hardcoded (L58-79). `contains` matches a whole token or a part of an underscore-joined token (L87-93).
  - It reports AMI, ARI and purity (L216-227).
  - [METHOD-Q] Spearman is computed over pooled concept × cluster pairs, which are not independent (L207-208).
  - [BUG?] Division by zero when a cluster recovers no papers (L180).
  - The `pdftotext` call is not checked (L98).
- **scripts/replication/wilden_keyword_frequencies.py**
  - Uses regex word-stem families (L60-86).
  - [METHOD-Q] `explor\w*` also matches "exploratory", the product pattern matches "productivity", and `select\w*` matches "selected".
  - [MISMATCH, acknowledged in the file] It searches title + abstract, while Wilden used abstracts only.
  - A guard refuses to run on any dataset other than wilden (L159-169).
- **scripts/replication/wilden_source_decision.py**
  - A reference counts as citing March (1991) if one reference string contains "march", "1991" and "explor" or "exploit" (L84-89). The WoS version also accepts "organ sci" (L92-104).
  - verified_pct is a mean over raw records (L163).
  - The record key is the DOI, otherwise the normalised title (L126-132).
  - Bibliographic coupling is marked possible when refs_pct &gt; 50 (L187).

## 6. LLM track

### src/litsynth/llm/extractor.py

1. What it computes: one synchronous request per paper, `client.messages.create(model=api.model, max_tokens=api.max_tokens, temperature=api.temperature, system=self._system_prompt, messages=[...])`. JSON is pulled out of the reply text by brace depth (`_parse_json_object`, L584-618) and then validated with Pydantic.
2. Location: live loop L404-445; mock backend (SHA-256, confidence 0.55-0.94) L308-374; uid-keyed JSONL cache L218-251; `build_batches(size=50)` L298; `run()` defaults to `mock=True` L455.
3. Parameters, all from config/llm_extraction.yaml:
   - model claude-sonnet-4-5, max_tokens 2048, temperature 0.0, timeout 60, max_retries 3, backoff 2.0 (L18-24)
   - min_abstract_chars 100, max_papers_per_run 600 (L30-36)
   - price $3.00 / $15.00 per million tokens, 3.5 chars per token, 400 expected output tokens (L47-54)
4. Tests: tests/llm/test_extractor.py covers settings loading, cost determinism (output = 400 × n), filter split, mock determinism, cache round-trip, an end-to-end mock run, and `_parse_json_object` on noisy input. The live path is UNTESTED.
5. Flags:
   - [MISMATCH vs project rule] The Batch API is not used; this is deliberate per the module docstring (L4-30) and the yaml (L14-17). Grep finds no `message_batches` or `cache_control` anywhere in src/ or scripts/. The skill docs say batch requests cost 50% of the standard price.
   - [MISMATCH] `timeout_seconds` and `retry_backoff_seconds` are loaded but never used. The client is created as `anthropic.Anthropic(api_key=api_key)` (L406), and the retry loop never sleeps.
   - [DEFAULT] The SDK's own default retries stack on top of the manual retry loop.
   - [BUG?] `payload.setdefault("uid", p.uid)` (L426): a uid returned by the model overrides the paper's.
   - Not used: structured outputs, prompt caching.
   - [METHOD-Q] The cache key is the uid only. It does not include the model or prompt_version.
   - **Model status** (claude-api skill, shared/models.md L107/L147): `claude-sonnet-4-5` was retired on Anthropic-operated platforms on Nov 30, 2026. Live first-party calls would fail today. This was not run, so it is unverified at runtime.
   - **API version**: version 2026-10-21 rejects `temperature` with a 400 error (shared/api-version-migration.md L99). The extractor (L418) and provider.py (L132) both send it. This only bites if the SDK or the version header moves to 2026-10-21; the installed SDK version is unverified.
   - The configured price applies to a retired model.
   - Only tests and notebooks/03d_llm_extraction.ipynb use LLMExtractor.

### src/litsynth/llm/prompts.py and schemas.py

- [MISMATCH] The prompt says "these SEVEN canonical dimensions" (prompts.py L34). schemas.py L15-29 describes six, plus challenge-skill balance.
- [MISMATCH] The prompt limits extraction_notes to ≤ 200 characters, but the schema allows `max_length=400` (schemas.py L242).
- `estimate_tokens = round(len/3.5)` (prompts.py L130-139).
- The schemas are frozen with `extra="forbid"`; key_constructs is capped at 5, with deduplication; confidence must be in [0, 1].
- [METHOD-Q] extraction_confidence is self-reported and uncalibrated. There is no gold set and no human validation anywhere.
- Tests: tests/llm/test_schemas.py checks round-trip, required fields, enums, bounds, the cap, deduplication, frozen models and forbidden extra fields.

### src/litsynth/llm/provider.py

- Default models: anthropic "claude-sonnet-4-5" (L116), openai "gpt-4o", ollama "llama3.2". LLMSettings defaults: max_tokens 1024, temperature 0.0.
- `complete()` always sends temperature (L132).
- Tests: tests/llm/test_provider.py covers the factory, availability checks, environment and .env precedence, and the synthesizer's mock fallback. The `.complete()` methods are UNTESTED.

## 7. RAG

### src/litsynth/rag/retriever.py

**BM25**
- `BM25Okapi(tokens, k1=1.5, b=0.75)` (rag.yaml L28-30), built on the lemmatised `tokenized_{run_id}.json` for papers with an abstract (L94-98, L352-356).
- epsilon is the rank_bm25 default, 0.25. [DEFAULT]
- IDF is computed over the whole corpus; filters are applied only before ranking (L159-175). Papers with no year are excluded when a year filter is active.

**Query tokeniser**
- `[t.lower() for t in query.split() if t.isalnum() or any(c.isalpha() for c in t)]` (L410).
- [BUG?] It does no punctuation stripping, lemmatisation or phrase joining. So "flow?" does not match "flow", "games" does not match "game", and underscore-joined corpus phrases can never be hit.
- tests/rag/test_rag.py `test_drops_pure_punctuation` locks this behaviour in: it expects `["vr?"]`.

**Dense retrieval**
- Cosine similarity between L2-normalised SPECTER vectors and the encoded query (L195-218).
- Model allenai-specter, fallback all-MiniLM-L6-v2 (rag.yaml L34-36).
- [BUG?] The fallback produces 384-dimensional vectors against a 768-dimensional corpus, so using it would raise a matmul shape error (L211-217).
- [METHOD-Q] SPECTER is a document-to-document model, used here to embed questions.
- Embeddings are accepted only if the row count matches and the uid_hash of the first 10 uids matches (L358-397).

**Reciprocal rank fusion**
- `score += 1.0 / (rrf_k + rank)` for each of the two rankers, then `ordered[:fused_k]` (L289-317).
- per_ranker_k 30, fused_k 10, rrf_k 60 (rag.yaml L21-26). Whether ranks start at 0 or 1 is unverified.

**Cross-encoder rerank**
- `cross-encoder/ms-marco-MiniLM-L-6-v2` scores (query, title + ". " + abstract) (L251) with `n = min(top_k, len(fused))` (L248). It is called after fusion has already cut the list to fused_k (L147).
- [MISMATCH] `top_k: 30` (rag.yaml L40-43) has no effect, because only 10 items reach the reranker.
- The "+10-15 pp recall@5" claim (settings.py L34, retriever.py L228) is unverified; it is not measured locally.

**Snippets**: the best sentence is picked with the cross-encoder or by word overlap (L262-283). UNTESTED.

**Tests** (tests/rag/test_rag.py, 5-paper synthetic corpus with stub encoders): settings defaults, tokenisation, a VR retrieval case, year and topic filters, descending RRF order, an empty filter result, rerank reordering with a stub, embedding selection and rejection, the mock synthesizer, and `answer()` end to end. No test checks a hand-computed RRF value.

### Other RAG modules

- **src/litsynth/rag/synthesizer.py**
  - Returns a mock answer when `synthesis.mock` is set and `RAG_USE_LLM` is not, or when no provider is available (L65-92).
  - `temperature=0.0` is hardcoded (L149).
  - [MISMATCH vs rag.yaml] `synthesis.model` is ignored on purpose; the comment explains why (L139-143).
  - The prompt numbers papers [i] and gives title, year, first 3 authors, DOI and abstract (L159-180). The system prompt has 5 rules (rag.yaml L46-76).
  - [METHOD-Q] Nothing checks that a cited [N] is between 1 and K, or that the claims are grounded in the cited papers. Grep found no such check.
- **settings.py**:
  - `SynthesisSettings.mock` defaults to False, while the yaml sets true.
  - `SnippetSettings.enabled` defaults to True and has no yaml key.
  - rag.yaml `seed: 42` (L100) is never used.
- **api.py**:
  - The default run_id "fed396d79c96" is hardcoded (L74-76).
  - [BUG?] The cache key `f"{run_dir}|{processed_dir}|{run_id}"` (L55) ignores the settings, so a later call with a different config reuses the old retriever.
  - rerank_score and top_snippet are not logged (L157-169).
- **bibtex.py**:
  - The DOI is not escaped.
  - [MISMATCH, minor] The docstring mentions an abstract field that is never exported.
  - Cite key = surname + year + first word of ≥ 3 letters, with suffixes a–p on collision.
- **Retrieval quality is not evaluated anywhere.** Grep finds no recall@k, nDCG or MRR and no labelled query set.

**tests/conftest.py** provides the `requires_model` skip marker and Paper and WoS fixtures.

## (a) Hardcoded hyperparameter literals

- **stability.py**: epsilon 1e-10 (L105).
- **tune_bertopic_seedaware.py**: GRID (L56), TOPN 10, COLLAPSE_K 3, TARGET_K (8,30) (L58-60).
- **tune_bertopic.py**: GRID and GRID_EXTENDED (L73-84); UMAP 0.0 / 5 / 42 and TOP_N 10 (L88-91); penalty 8, 30 and 0.2 (L98-104).
- **tune_cooccurrence.py**:
  - grid (L62-66) and targets (L69-71)
  - readability floor 0.2 and factor 2 (L76-86)
  - max_concepts floor 300 (L142-149)
  - PMI &gt; 0 (L188)
  - degeneracy limits 5 and 3 (L193)
- **bertopic_stability_sweep.py**:
  - DEFAULT_GRID and TOPN 10 (L72-74)
  - UMAP 5 / 0.0 and outlier threshold 0.1 (L135-158)
  - minimum 2 words per topic (L161-169)
- **bertopic_embedding_stability.py**: grid and 3 embeddings (L101-102); collapse ≤ 3 (L168).
- **classical_stability.py**: 30 and 10 seeds (L142-143); `1000+i` for 20 (L167).
- **benchmark_methods.py**:
  - embedding variants and max_length 512, batch 16 (L114-121, L242-274)
  - N_SEEDS 30 and TOPN 10 (L129-134)
  - minimum 2 words (L176)
  - tuning: 5 seeds, min_samples 5, collapse 3 (L403-405); penalty 8 / 30 / 0.2 (L448)
  - Top2Vec 15 / 5 / 4 / 2 (L609-616)
  - CTM K 10, 15 epochs, size 384 (L663-773)
  - community size ≥ 5 (L823-824)
  - significance levels 0.05 / 0.01 / 0.001 (L905-910)
- **benchmark_tokenizers.py**: K 7 (L76-80); 30 seeds (L85-88); 10, 2 and 50,000 (L89-91).
- **compare_runs.py**: the 0.7 threshold (L207).
- **connectivity_normalise.py**: 5 (L35).
- **compare_wilden_to_published.py**: YEAR_TOLERANCE 1 (L60).
- **wilden_source_decision.py**: 50% (L187).
- **extractor.py**: batch size 50 (L298); mock confidence 0.55-0.94 (L308-374).
- **prompts.py**: 3.5 characters per token (L130-139).
- **synthesizer.py**: temperature 0.0 (L149); 3 authors (L159-180).
- **retriever.py**: 10 uids hashed for the fingerprint (L358-397).
- **api.py**: run_id (L74-76).

## (b) Public functions and classes with no test

- **Evaluation**:
  - StabilityEvaluator (all of it).
  - InterpretabilityEvaluator (all of it).
  - `ModelComparator._composite_score`: only its range is tested, not a value.
  - `_generate_recommendation`.
- **Scripts: every function in every script.** Examples: `topic_count_penalty` (both versions), `readability_bonus`, `_matched_jaccard`, `_top_words`, `match_corpus`, `surname_scopus`, `contains`, `cites_march_scopus`, `_aggregate_seed_runs`, the Wilcoxon matrix builder, `_filter_topics_to_dict`, `_production_specter_embeddings`, `_fit`, `_coherence`, `_diversity`.
- **LLM**: `LLMExtractor.extract_batch_live`; the `complete()` method of AnthropicProvider, OpenAIProvider and OllamaProvider.
- **RAG**:
  - `Synthesizer._real_answer` and `_build_prompt`.
  - `to_bibtex` and the rest of bibtex.py.
  - `ask.main`.
  - `_add_snippets`, `_best_sentence_by_overlap`, `_split_sentences`.
  - `RagWidget`.
  - `api._log_to_disk` and `_resolve_filters` (only exercised indirectly).

## (c) Script → output file → production setting

1. **Flow BERTopic: production does not follow the script's own selection rule.**
   - tune_bertopic_seedaware.py ran on run 0db38048f9aa (1,925 docs, 16 cells × 5 seeds) and wrote data/tuning/bertopic_seedaware_0db38048f9aa.{csv,md}.
   - Its rule picks nn = 20, mc = 30 (score 0.2638, K 4–13).
   - config/models/flow/bertopic.yaml uses nn = 30, mc = 20, which ranks 4th (score 0.2384, K 15–23, AMI 0.7593). Its comment says the choice was "confirmed over 10 seeds — K 14–24, pairwise AMI 0.77". That 10-seed output was not found (unverified).
   - [MISMATCH] Older comments in the same yaml still mention nn = 20 and mc = 15. The final production run is 65fb1dd7b268, not the run that was tuned.
2. **Wilden BERTopic: production matches the recommendation.** bertopic_seedaware_5e16a7b09676 (4,709 docs) recommends nn = 30, mc = 30, which is what config/models/wilden/bertopic.yaml uses (L37, L61).
3. **Cooccurrence: the recommendation was not adopted.** cooccurrence_tuning_0db38048f9aa.md recommends mcf 12, mew 6, resolution 1.0. config/models/flow/cooccurrence.yaml uses mcf 4 (L23), mew 3 (L28), resolution 1.0 (L49). [MISMATCH]
4. **Embedding model: kept, and consistent with the benchmark.** data/benchmark/benchmark_methods.{csv,md} and benchmark_methods_tuned.md rank SPECTER first, and rag.yaml and the BERTopic configs keep allenai-specter.
5. **Tokenizer K = 7**: comments in benchmark_tokenizers.py say it comes from the production c_v grid on run 45b2eb8f2142 (unverified).

`★ Insight ─────────────────────────────────────`
- Several problems come from one cause: the commit that made one package moved the scripts into subfolders and deleted `src/preprocessing/stopwords.txt`. Three evidence scripts now quietly run without the project stop list, and one cannot import its sibling module. The published evidence may have been produced before that commit, but these scripts cannot reproduce it now.
- The coherence numbers depend on settings nobody chose explicitly: gensim's default windows (110 for c_v, 10 for c_npmi), silent removal of out-of-vocabulary words, and the topn denominator. Together these mean scores are not comparable across methods whose topic words have different forms (unlemmatised BERTopic keywords vs lemmas) or different list lengths.
`─────────────────────────────────────────────────`
