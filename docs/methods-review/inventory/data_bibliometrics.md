<!-- Provenance: Explore agent report, methods-review planning session, 2026-12-10.
     Saved verbatim, except that absolute home paths were shortened to repo-relative
     ones. File:line references refer to tag v0.2-pre-review.
     Findings marked verified were checked by the agent; unmarked ones are leads, to be
     re-verified in their stage before any decision rests on them. -->

# Evidence inventory: data foundation and bibliometrics layers of `litsynth`

**Navigation layers 1–2 were unusable, so every claim below rests on direct file reads.** The CRG graph indexes another checkout (`<old iCloud checkout>/`). The `.venv` wrapper scripts point at that path too, so `graphify` fails to start. I read every in-scope module and test in full. Where a check says "verified", I ran a read-only Python check with `PYTHONPATH=src`.

## A. Curation

**A1. Citation check** (`src/litsynth/curation/citations.py:46-76`; driver `scripts/curation/curate_csikszentmihalyi.py:135-139`)
- What it does: the references are split on `"; "` (l.61). Three rules are tried in order:
  - (a) surname: a token matching `[a-z]{10,22}` in `frag[:author_field_chars]` with `levenshtein(tok, surname) &lt;= max_surname_edits` (l.63-67). The Levenshtein function is written in-house (`text.py:37-45`).
  - (b) swapped name: `re.search(swapped_name_pattern, frag[:80])`.
  - (c) author-less title: the reference starts with a work title followed by `[,;(]`.
- Parameters, all from `config/curation/flow.yaml:19-28`: surname=csikszentmihalyi, max_surname_edits=4, author_field_chars=45, swapped_name_pattern, and work_titles (19 titles).
- Hardcoded: `[a-z]{10,22}` (l.31), `[:80]` (l.69), `[:120]` evidence (l.67/70/75).
- Tests: `tests/curation/test_curation.py::TestCitationMatch::test_rules` (7 cases: one or more per rule, plus two non-matches), `::test_evidence_is_the_matching_reference`, `::test_empty`, `TestText::test_levenshtein` (2 asserts). `load_work_titles` has no test.
- Flags:
  - [METHOD-Q] An edit tolerance of 4 on a 16-letter surname rests on an audit described only in a comment (`flow.yaml:21-22`). The false-positive rate is unverified.
  - [BUG?] The token regex has the surname's length built in. Reused with a short surname such as "march" (5 letters), rule (a) could never fire.

**A2. Journal allowlist** (`journals.py:15-68`; driver l.145-147)
- What it does: exact equality of `normalize_source_title(Source title)` against the union of four lists.
- Hardcoded, not in config: sheet names `"FT50 (2016)"` and `"ABS Marketing (2024)"` (l.32, 36); ABS levels `["3","4","4*"]` (l.37); VHB levels `["A+","A","B"]` (l.43); title-column guesses (l.51).
- Missing optional lists are skipped with only a warning (l.41-60).
- Verified on the data files:
  - The ABS column has dtype object with values '1','2','3','4','4*'.
  - The VHB file contains only A+/A/B, so its filter does nothing.
  - `scopus_marketing_q1.csv` has 57 rows and the columns Title/Issn/SJR/Publisher, with no quartile column. Q1 membership therefore cannot be checked from the file.
- Tests: none for `build_allowlist`. `TestText::test_titles` covers the normalisers.
- [METHOD-Q] No fuzzy title matching: 5,328 records were dropped for the journal alone (`data/curation/flow/curation_summary_v4.json`).

**A3. Abstract rule and recovery** (`abstracts.py:15-52`; driver l.160-187)
- Rule: an abstract fails if it is a sentinel string or shorter than `min_chars`.
- Parameters: sentinels and min_chars=60 (`flow.yaml:40-42`; `wilden.yaml:14-15`). Only recovery rows whose status starts with "RECOVERED" are put back.
- Tests: `TestAbstracts::test_has_real_abstract` (5 cases, run with min_chars=20, not 60). `load_abstract_recovery` has no test.
- [MISMATCH] The sentinel set is copied by hand into `pipeline.py:47-51` ("Mirrors", `flow.yaml:39`), and no test checks the two copies agree. The preprocessing version has no length rule.

**A4. Near-duplicates** (`duplicates.py:30-67`)
- What it does:
  - Blocks on `first_author_surname` (`text.py:48-53`).
  - Sorts by Cited by descending, then original order.
  - Compares pairs: `abs(year diff) &lt;= year_tolerance`, and either the title keys are equal or `SequenceMatcher(None, a, b).ratio() &gt;= title_similarity`.
  - Greedy: rows already marked as duplicates are skipped both as anchor and as candidate (l.54-58), so matching is not transitive.
- Parameters: year_tolerance=1, title_similarity=0.9 (`flow.yaml:47-49`).
- [DEFAULT] `SequenceMatcher` uses autojunk=True.
- [BUG?] `first_author_surname` deletes non-ASCII letters instead of transliterating them: "Csíkszentmihályi" becomes "cskszentmihlyi". The same paper written with and without accents therefore lands in different blocks and is never compared. `strip_accents` (`text.py:32`) exists but is not used here.
- Tests: `TestDuplicates::test_title_key_drops_reprint_prefix_and_footnote`; `::test_higher_cited_record_kept`, whose duplicate pair has equal keys. The 0.9-similarity branch is never exercised.

**A5. Canonical rank, which defines paper_id** (`ranking.py:22-56`)
- What it does: sorts by Cited by DESC, References_count DESC, Year DESC, DOI ASC, Title ASC, using a stable mergesort with missing values last.
- [MISMATCH] `count_references` splits on `";"` (l.19), so it counts author fragments, not references. On the flow corpus that is 384,274 fragments versus 172,831 references. The ingestion layer splits differently (`scopus.py:182`).
- The `assert` at l.55 is removed under `python -O`.
- Test: `test_rank_order`.

**A6. Drivers**
- `curate_wilden.py` has no frozen-output guard and no dry-run option.
- [MISMATCH] The summary on disk (`data/curation/flow/curation_summary_v4.json`) names input `data/raw/csikszentmihalyi_source_enhanced/...` and recovery table `data/curation/no_abstract_recovery.csv`. The current config points elsewhere (`flow.yaml:7, 43`). Whether the current layout reproduces it is unverified.

## B. Ingestion

**B1. Paper model** (`ingestion/base.py:65-95`): `extra="forbid"`, `frozen=True`, and a `raw: dict` field holding the source row.

**B2. run_id digest** (`base.py:293-365`)
- Formula: sha256 of source YAML bytes, data bytes, and the bytes of the three stop-list files (l.337-339; a missing keep or concept file contributes `b""`). Then canonical JSON of the preprocessing settings and of each model YAML. `random_seed=N` is appended only if the seed is not 42 (l.40, 356-358), and the spaCy model name only when a fallback model is loaded (l.360-363). The result is cut to `[:12]`.
- Tests: `test_wos.py::TestComputeRunId` (5 tests), `::TestRunIdSeedAndModel` (3), `test_stopwords.py::test_run_id_changes_when_stopwords_change`, and `test_datasets.py::test_final_run_ids_reproduce` (skipped when the data is absent).
- [BUG?] Because file bytes are hashed, edits that touch only comments change the run_id. See C8.

**B3. Scopus adapter** (`ingestion/scopus.py`)
- uid is `doi:{DOI}`, else `scopus:{EID}` (l.113-120). DOI case is not normalised.
- `load()` drops repeated uids, keeping the first (l.76-79). `iter_papers()` does not deduplicate (l.92-98).
- Reference split (l.181-183): `delimiter = re.escape(self._delim.get("references","; ").strip())`, then `re.split(rf"(?&lt;=\(\d{{4}}\)){delimiter}\s*", str(val))`.
- Verified on flow v4: 172,831 references. 7 do not end in "(YYYY)". 135 contain two or more "(YYYY)"; spot-checked examples are titles quoting years, e.g. "...Reply to Eisenberger... (1999), Psych. Bull., ..., (1999)".
- [MISMATCH] `config/sources/scopus.yaml:23-25` says "split on '; ' and trim". The configured whitespace is also discarded by `.strip()`.
- [BUG?] A title containing "(YYYY); " would be cut in the middle (frequency not measured). The lookbehind accepts any four digits, while `parse_reference` accepts only `(19|20)\d{2}`.
- Tests: `test_scopus.py::TestReferences` (4 tests). The Scopus uid, year and citation mapping is untested.

**B4. WoS adapter** (`ingestion/wos.py:181-192`)
- uid fallback: DOI, then UT, then `wos:hash_` + sha256(title|year|authors)[:12].
- [MISMATCH] The module docstring (l.11) and the `load()` docstring (l.82) say a missing UT means the row is skipped.
- Tests: `test_missing_ut_uses_content_hash_uid`, `test_content_hash_uid_is_deterministic`, `test_load_all_rows_when_ut_column_empty`. `_parse_wos_plain_text` (l.310-360) is untested.

**B5. paper_ids** (`paper_ids.py:34-48`): raises if any row fails to map to a Paper. Tested by 4 tests in `tests/ingestion/test_paper_ids.py`.

**[MISMATCH]** The `optional_list_fields` and `optional_scalar_fields` keys in both source YAMLs are read nowhere (grep finds nothing in `src/` or `scripts/`).

## C. Preprocessing

`src/litsynth/preprocessing/pipeline.py`, order of `_compute` (l.239-353):

1. `has_abstract` filter (l.256)
2. copyright cut (l.276-287)
3. heading cut (l.294-309)
4. text = title + " " + abstract, HTML stripped, NFKC (l.436-448). **Both title and abstract are used, but a title-only paper is dropped.**
5. spaCy (l.362)
6. token filter (l.363-373)
7. bigram Phrases (l.390-395), then trigram Phrases (l.409-414)
8. top-N vocabulary (l.425-429), then filter tokens to it (l.328-330)

**C1. `has_abstract`** (l.159-167): no direct test.
- [MISMATCH] `test_pipeline.py:108` expects survivors to be `p.abstract or p.title`. The code requires an abstract; the test passes only because the fixture has no title-only paper.

**C2. Copyright trailer** (l.64-101)
- Cuts from the first marker to the end if the marker sits at or beyond 25% of the text (`_COPYRIGHT_MIN_POSITION = 0.25`, l.77, hardcoded).
- Switch: `preprocessing.strip_copyright_trailer`.
- Tests: `test_copyright_strip.py` (6 tests: ©, the CC licence form, the Emerald comma form, "Copyright ©", "Copyright YYYY", early marker, None). The `(c) YYYY`, "All rights reserved", "Copyright of the" and "Copyright the author(s)" branches are untested.

**C3. Structured headings** (l.113-156)
- [MISMATCH] The comment (l.110-112) and docstring (l.145-147) say a label needs ":" or a dash. Compound labels also match on whitespace followed by a capital, or directly before a capital with no separator (l.127).
- Tests: `test_heading_strip.py` (5 tests). The glued and whitespace-capital forms are untested.

**C4. spaCy model**
- `en_core_web_lg`, falling back to md and sm (`config/flow.yaml`); parser and NER disabled (l.480); batch_size=64.
- [MISMATCH] The module docstring (l.13-16) and the default in `config.py:74` say `en_core_sci_lg`. The flow.yaml comment cites a tokenizer ablation; I did not verify it.

**C5. Token filter** (l.363-373): keep `lemma_.lower()` if POS is in `["NOUN","PROPN","ADJ"]`, `not token.is_stop`, not punctuation or space, `len(lemma_) &gt;= 3`, the lemma is not in the custom stop list, and `lemma_.isalpha()`.
- [BUG?] `not token.is_stop` (l.367) applies spaCy's built-in stop list no matter what the keep-list says. Verified: en_core_web_lg tags "Top" as ADJ with is_stop=True. The Wilden keep-list keeps "top" "so the phrase can form", yet neither `top` nor `top_management*` is in the vocabulary of run f8c3cb7fbe18. The flow keep words (computer, system, interest) are not spaCy stop words and are present.
- [METHOD-Q] `min_token_length=3` removes VR, AR, AI, IT and UX.
- Tests: `FakeNLP` (`test_pipeline.py:50-60`) tags every token NOUN with is_stop=False. So POS filtering, `is_stop`, lemmatisation and lemma length are untested. `test_stopwords_filtered_from_tokens` checks only the custom set.

**C6. Phrases**
- Calls: `Phrases(docs, min_count=5, threshold=10.0, connector_words=ENGLISH_CONNECTOR_WORDS)`, then `Phrases(bigrammed, min_count=3, threshold=8.0, ...)`, all values from `config/flow.yaml`.
- [DEFAULT] `scoring="default"` (Mikolov), `delimiter="_"`, and gensim's own vocabulary cap are left at library defaults.
- [METHOD-Q] The bigram values equal gensim's defaults. The trigram values 3/8.0 have no stated criterion. The trigram pass over bigrams can produce 4-grams.
- [METHOD-Q] Phrases run after stop-word and POS removal, so they can form across removed words. `connector_words` has no effect because the connector words are already gone.
- [DEFAULT/BUG?] The `except (ImportError, TypeError)` fallback (l.396-403, 415-421) silently drops `connector_words`.
- Verified: 1,741 of 9,349 flow vocabulary entries contain "_".
- Tests: `_apply_phrases` is replaced by an identity function in every test, so it is untested.

**C7. Vocabulary** (l.425-429): `Counter.most_common(max_vocab_size=50000)`, then sorted.
- Verified: vocabulary sizes are 9,349 (flow) and 13,231 (Wilden), so the cap never applies. There is no min-count or min-df filter: in flow, 2,908 types occur once and 4,244 appear in a single document. [METHOD-Q]
- Tests: `test_vocab_size_respects_max`, `test_vocab_is_sorted`.

**C8. How the stop lists were built** (`scripts/preprocessing/build_stopwords.py`)
- Components, all chosen by hand:
  - `ORIGINAL_CUSTOM`: 46 boilerplate words plus the focal surname (l.36-47).
  - `PROMOTED`: 6 academic-residue words and 65 geographic words, promoted from earlier co-occurrence filter lists (l.62-81).
  - `GENRE_RESIDUE`: 30 words "found by the corpus-v4 stop-list audit", with phrase collisions checked by hand (l.83-110).
  - Plus the sklearn, spaCy and gensim public lists (l.130-140), minus the keep-list.
- Keep-list:
  - Flow (computer, system, interest): "Seeded from stopword_comparison.json (≥9 corpus occurrences AND in ≥1 public list)", i.e. a frequency rule picked the candidates and the final choice was by hand.
  - Wilden: adds `top` (261 occurrences), plus `relationship` and `effect`, justified by Table 1 of the reference study.
  - Concept stop list: hand-consolidated, used by the co-occurrence track only.
- No statistical criterion is implemented in code.
- [BUG?] The default paths `src/preprocessing/stopwords*.txt` (l.29-30) do not exist.
- [BUG?] `--check` compares full text including `# Build date: {date.today()}` (l.177). Verified: `--check` with the correct `--out`/`--keep-file` reports "drift detected" for flow. The diff is 14 header/comment lines and the word sets are identical for both corpora. Because B2 hashes bytes, regenerating the files would change both reported run_ids with no change in any word.
- No CI call of `--check` was found (Makefile, .github).
- [MISMATCH] The flow keep-list header still cites `scripts/build_stopwords.py` and `src/preprocessing/stopwords.txt`.
- [MISMATCH] `config/wilden.yaml:17-21` documents that the final Wilden run loaded the flow keep-list (documented as kept for reproducibility).
- Tests: `test_stopwords.py` (7 tests, flow only: union contains each public list, custom spot-check, keep words absent, run_id sensitivity, size ≥300). `_render` and `main` are untested.

## D. Bibliometrics

**D0. Frame** (`bibliometrics/data.py`)
- `papers_to_frame` (l.41-83) accepts Scopus only. `deduplicate_records` (l.86-103) keeps the first row for each EID.
- Tests: `test_data.py` (7 tests).

**D1. Reference parsing** (`bibliometrics/references.py:71-134`)
- Year: a trailing `\(((?:19|20)\d{2})\)`, else the last bare year (l.76-83).
- Author block: the first comma segment, if at least half of its `;` chunks end in 1–4 uppercase letters (l.52-68).
- Tail metadata peeled by `_TAIL_RE`, roman numerals and month names (l.29-49). With two or more segments left, the last is the source and the rest the title.
- Key: `normalize_author(first author).replace("|"," ")`, or "anonymous", then `|year|`, then `normalize_text(title)[:150]`. Rejected if the title is under 5 characters or has no letter (l.129, hardcoded).
- [METHOD-Q] References from before 1900 are discarded.
- Verified on the full flow corpus: 172,831 references, 170,578 keys, 2,253 discarded.
- Tests: `test_references.py`: TestParseReference (2), TestReferenceKeys (4), TestNormalisation (3).

**D2. Fuzzy deduplication** (`references.py:149-180`)
- Blocks on the first author token; year and initials are ignored. Singleton blocks and the "anonymous" block are skipped.
- Within a block, items are sorted by `(-len(title), key)`, then `process.cdist(titles, titles, scorer=fuzz.token_sort_ratio, workers=-1)`. Greedy leader: each item joins the first representative scoring ≥ threshold, otherwise it becomes a representative. Not transitive, order-dependent, and the canonical key takes the representative's year.
- Parameters: `dedup_threshold: 85`, `enable_dedup` (`config/bibliometrics/flow.yaml:28-30`).
- Verified (full corpus): 117,224 keys become 101,908 (15,316 merged, 3,351 of them across different years). 4,508 anonymous keys are never deduplicated.
- [METHOD-Q] The claim that 85 "keeps distinct papers of the same author and year apart" (flow.yaml:26-27) is untested at 85. The tests use thresholds 60 and 50, and the test's merge pair scores 73.2 under `token_sort_ratio`, so it would not merge at 85.
- [METHOD-Q] Deduplication runs per period (`pipeline/bibliometrics.py:153`), so co-citation node keys can differ between periods.

**D3. Coupling and co-citation** (`networks.py:21-74`)
- Binary CSR matrix A; coupling M = A·Aᵀ, co-citation M = Aᵀ·A.
- Salton cosine: `vals / np.sqrt(diag[rows]*diag[cols])`, with the diagonal counted within the period. Switch: `normalize_weights: true`.
- Tests: `test_networks.py::TestNetworkMatrix` (5 tests: raw counts, cosine, co-citation counts, bad mode, empty input).

**D4. Thresholds and k-core** (`networks.py:130-142`)
- Keeps edges with `weight_raw &gt;= min_weight`, then nodes with `nx.core_number &gt;= min_node_degree`.
- Values per period: `flow.yaml:21-23` (3/2/4/2; 9/3/8/2; 10/3/10/2).
- Hardcoded defaults: `min_node_degree=4` (l.130) and `min_weight=5, min_node_degree=4` (`pipeline/bibliometrics.py:81`).
- [METHOD-Q] The values were "read off" a sweep whose output is not stored in the repo (unverified). The rule ("%_giant ~80-90%", `diagnostics.py:22-23`) is qualitative.
- No unit test.

**D5. Centralities** (l.150-152): weighted degree is strength on the cosine weights. [DEFAULT] Betweenness is unweighted, exact and normalised.

**D6. Leiden** (`networks.py:117-127`)
- Call: `leidenalg.find_partition(g, RBConfigurationVertexPartition, weights="weight", resolution_parameter=0.9, seed=42, n_iterations=-1)`. The weights are the cosines. One run with one seed; no consensus or stability check.
- [MISMATCH/METHOD-Q] The figure label "modularity" (`bibliometric_plots.py:210`) shows `nx.community.modularity(..., resolution=0.9)` (l.156-157), which is not standard Q (γ=1).
- `run_metadata.json` records only the networkx and pandas versions, not leidenalg, igraph, rapidfuzz or sklearn (`pipeline/bibliometrics.py:233-242`).
- No unit test; covered only by the regression CSVs.

**D7. TF-IDF themes** (`themes.py:16-49`)
- One document per cluster (titles plus abstracts). `TfidfVectorizer(stop_words=sklearn ∪ extra, max_df=0.8, max_features=1000)`; the top 3 terms come from `argsort`. Parameters from `flow.yaml:39-47`.
- [DEFAULT] Unigrams, `\w\w+` tokens, l2 norm, smooth idf, no lemmatisation.
- [METHOD-Q] `max_df` is a fraction of clusters. With one cluster, `fit_transform` raises (whether through the min_df/max_df check or because no terms remain), and every cluster becomes "insufficient text" (l.38-41).
- [BUG?] Abstracts come from `Paper.abstract` without the copyright or heading cuts (`data.py:75`; the Preprocessor never runs in this path). Words such as "elsevier", "emerald", "limited", "reserved" and "originality" can therefore become theme words. Whether any did is unverified.
- [BUG?] If a cluster has fewer than 3 non-zero terms, zero-weight words are emitted as labels.
- No test.

**D8. Internal citation DAG** (`main_path.py:19-66`)
- Corpus papers are indexed by (first-author surname, year ±1), each with `title_fingerprint(title, 30)`. The citing paper's `ref_keys_raw` (keys before deduplication) are matched when `ref.startswith(cited) or cited.startswith(ref) or cited in ref`. An edge is kept only if the cited year ≤ the citing year. Parameter: `citation_year_tolerance: 1`.
- Hardcoded: 30 (l.32); 2000 as the default year for a missing year (l.41/47/63).
- [BUG?] Short or missing titles cause false matches. A corpus title "Flow" (fingerprint "flow") matches every same-surname ±1-year reference containing "flow". A missing title becomes the string "nan" and matches references containing "financial" or "maintenance".
- [METHOD-Q] The ±1 tolerance widens matching, but direction is checked with corpus years, so an online-first citation (citing 2010, cited 2011) is matched and then dropped.
- Only citations within the period are used (`pipeline/bibliometrics.py:193`).
- No test. Main-path results are written only as PNGs, so the CSV regression tests do not cover them.

**D9. Cycles** (`main_path.py:69-90`): `nx.condensation`. Each cycle is replaced by its earliest paper, with ties broken by paper_id as a string ("10" &lt; "9"). The other members disappear from all paths. Test: `test_cycle_condensed_to_earliest_paper`.

**D10. SPLC** (l.93-107): N⁻(n) = 1 + ΣN⁻(pred), N⁺ = 1 at sinks, else ΣN⁺(succ); SPLC(u,v) = N⁻(u)·N⁺(v). Test: `test_splc_values` (diamond graph: 1, 1, 2, 2).

**D11. Main path** (l.110-135)
- `nx.dag_longest_path(weight="splc", default_weight=0)` gives the single global path with the maximum SPLC sum.
- There is no local (forward greedy) main path, no key-route search, and no multiple main paths.
- Per-cluster paths use SPLC recomputed on each Leiden-coupling cluster's induced subgraph. Papers outside the filtered coupling network get cluster −1.
- Test: endpoints and path length only. Cluster paths are untested.

**D12. Corridor** (`main_path.py:138-162`; `bibliometric_plots.py:580-595`)
- Keeps edges with B[u] + splc + F[v] ≥ (1−tol)·optimum.
- `tol=0.05` is hardcoded in the plotting function's signature, not in config.
- Test: `test_tied_optimal_routes_are_counted` (optimum 3, two tied paths).

**D13. Orchestration**
- [BUG?] `pipeline/bibliometrics.py:171-172` (`if G is None: continue`): when the coupling network is empty after filtering, the co-citation network and the main path for that period are skipped as well, though neither needs coupling output.
- `bib_id` (l.67-73) hashes the corpus, the source YAML and the config, but not the code or library versions.

**D14. Diagnostics** (`diagnostics.py:18-61`)
- Grids (3,5,7,9,11,15,20) and (3,4,6,8,10,15) with `min_node_degree=2` are hardcoded defaults. It only prints; nothing is saved.
- Two periods use `min_node_degree=3`.
- No test.

**Regression tests** (`tests/pipeline/test_bibliometrics.py`)
- `::test_synthetic_outputs_unchanged`: a 46-paper synthetic corpus; 6 CSVs compared with rtol 1e-9.
- `::test_flow_outputs_byte_identical`: sha256 of every output CSV; skips without the corpus.
- Both guard against changes relative to the code that still read the corpus CSV directly. Neither checks correctness.

## (a) Hardcoded numeric and threshold literals

- **Curation**
  - `citations.py:31` `{10,22}`; `:65` `+1`; `:67/70/75` `[:120]`; `:69` `[:80]`
  - `journals.py:32,36` sheet names; `:37` `["3","4","4*"]`; `:43` `["A+","A","B"]`
  - `duplicates.py:25-26` reprint and footnote regexes
  - `config.py:28` `"RECOVERED"`
- **Ingestion**
  - `base.py:40` `_REPORTED_RUNS_SEED = 42`; `base.py:365` and `wos.py:191` `[:12]`
  - `scopus.py:182` `\d{4}`
- **Preprocessing**
  - `pipeline.py:77` `0.25`; `pipeline.py:66-67` `(19|20)\d{2}`
  - `config.py:68-76` defaults (3, 50000, 5, 10.0, 3, 8.0, 64), which `flow.yaml` overrides
- **Bibliometrics**
  - `references.py:59` initials length 1–4; `:68` `len(chunks)//2`; `:76,81` `(19|20)\d{2}`; `:129` `&lt; 5`; `:32` `\d{1,4}`; `:47` `{1,7}`
  - `main_path.py:32` `30`; `:41,47,63` `2000`
  - `networks.py:122` default weight `1`; `:130` `4`
  - `diagnostics.py:19,43-44` grids and `2`
  - `labels.py:94` `0.7`; `:43,45,47` 4/4/3
  - `pipeline/bibliometrics.py:81` `5`, `4`
  - `bibliometric_plots.py:581` `tol=0.05`

## (b) Public or method-critical functions with no direct test

- **Curation:** `load_work_titles`, `load_abstract_recovery`, `build_allowlist`, `CurationConfig.input_file`, the `title_similarity` branch of `find_near_duplicates`; `count_references` and `first_author_surname` are exercised only indirectly.
- **Ingestion:** Scopus uid/year mapping, `ScopusLoader.load` deduplication, `_parse_wos_plain_text`.
- **Preprocessing:** `has_abstract`, `_tokenize_batch` (real spaCy), `_apply_phrases`, `_build_vocab` (only size and sort order), `_load_nlp`, `build_stopwords._render` and `main`.
- **Datasets:** `resolve_run_id`.
- **Bibliometrics:** `prepare_reference_data`, `build_canonical_key_map` at 85, `build_node_table`, `build_cocitation_node_table`, `deterministic_subgraph`, `detect_communities`, `build_analyzed_network`, `extract_cluster_themes`, `create_internal_citation_dag`, per-cluster main paths, `sweep_thresholds`, `diagnose_thresholds`, `bibliometric_run_id`, `run_network_analysis`. `run_periods` is covered only by the regression tests.

## (c) Places where downstream code goes around the ingestion → Paper contract

1. `bibliometrics/data.py:59-68` reads `Paper.raw["Source title"]` and `Paper.raw["EID"]`, configured through `raw_columns`.
2. Bibliometrics accepts only `source_db == "scopus"` (`data.py:33, 54-58`) and re-parses `Paper.references` with Scopus-specific rules, so `references` is not format-neutral.
3. **Two different paper_id mechanisms and deduplication keys:**
   - Bibliometrics numbers rows through `iter_papers` without deduplication (`paper_ids.py:41`), then deduplicates on EID (`data.py:96-102`).
   - The text track uses `loader.load()` (`pipeline/runner.py:79`), which deduplicates on uid with case-sensitive DOIs. It then re-attaches paper_id by matching DOI or Title against the raw CSV, which it reads directly with pandas (`pipeline/paper_index.py:134-160`).
4. The two halves see different abstract text: preprocessing cleans copies of the Papers (`pipeline.py:282, 302`), while bibliometrics reads the uncleaned `Paper.abstract` (`data.py:75`).
5. The "has an abstract" rule exists twice: curation requires at least 60 characters; preprocessing has no length rule.
6. Scopus `research_areas` is always `[]` (`scopus.py:149`). Scopus keeps NaN values in `raw` (`scopus.py:151`), while WoS cleans them (`wos.py:213-216`).
