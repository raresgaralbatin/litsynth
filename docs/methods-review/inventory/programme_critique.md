<!-- Provenance: Plan agent report, methods-review planning session, 2026-12-10.
     Saved verbatim, except that absolute home paths were shortened to repo-relative
     ones. File:line references refer to commit 5bf7a39 (tag v0.2-pre-review).
     Findings marked verified were checked by the agent; unmarked ones are leads, to be
     re-verified in their stage before any decision rests on them. -->

The plan's stage-level defect findings mostly hold up. The main problems are in validation design, stage ordering, statistics and sizing. Graphify could not be used: `.venv/bin/graphify` hard-codes the old iCloud interpreter path. Everything below comes from ripgrep and Read.

## Amendments

**1. No sealed confirmation corpus.**
(a) Defaults are tuned and evaluated on flow, wilden and flow-open. flow-open has the same focal work as flow, so all reported results are in-sample.
(b) Evidence: `config/datasets.yaml` (flow = Csikszentmihalyi citers); plan l.53, l.195–197.
(c) In S1, build a 4th corpus from OpenAlex with a different field and focal work, defined by a keyword query rather than by citation. Record its hash in the ledger and open it only in S12. Headline claims come from this corpus plus V1. This also tests the "any researcher's corpus" claim, which three citing-literature corpora cannot.

**2. The OpenAlex adapter is under-specified and may not be able to feed V1 or S9.**
(a) OpenAlex gives references as ID lists, but the bibliometrics code only parses Scopus strings. Some publishers have withdrawn abstracts from OpenAlex.
(b) Evidence: `docs/architecture.md:129-130` ("Reference parsing reads the Scopus format only; a corpus from another source raises").
(c) Add an S1 gate. Measure flow-open's abstract coverage against flow, and change the open corpus if coverage is low. Define a canonical ID-based reference model in S1 for S9 to consume. Extend V7 to OpenAlex. Record the snapshot date.

**3. V1 has confounds.**
(a) OpenAlex subfield/topic labels come from a classifier that reads titles and abstracts, so text methods "recover" labels made from text (circular). Distinct subfields are far easier to separate than within-field themes; flow is one field, business and marketing journals (`README.md:47`). "True K" is ill-defined.
(c)
- Use a difficulty ladder: across subfields, then topics within one subfield, then planted vocabulary themes injected into real flow abstracts at controlled doses.
- Prefer labels from outside the text (venue, citations).
- Score at several granularities.
- Generate ≥20 corpora and treat them as the "datasets" for Demšar/Benavoli comparisons.

**4. The outlier convention biases AMI.**
(b) BERTopic's −1 papers are dropped before AMI is computed: `scripts/analysis/method_agreement.py:43-47`, `scripts/replication/compare_wilden_text.py:221`.
(c) S3 fixes the convention in advance: −1 counts as its own class, and coverage is reported separately. Port both scripts to it.

**5. V10 (the LLM judge) is not yet valid.**
(a)
- There is one rater, so no human–human ceiling.
- The domain expert is a prospective co-author (plan l.8), so not independent.
- About 40 topics gives a wide α confidence interval.
- "Blind" fails: BERTopic keywords are unlemmatised, and underscores reveal co-occurrence and NMF output.
- The judge may prefer output from its own model family (e.g. TopicGPT).
- API models retire (plan l.522).

(c)
- Add a second human rater on ≥50% of items.
- Use ≥100 topics, or justify the number with a power calculation.
- Show all methods in one display form.
- Use a judge model from a different family than any LLM topic model, plus an open-weight replica through the existing Ollama provider (`llm/provider.py:201`).
- Pre-register α ≥ 0.667; below that, criterion 5 is dropped.

**6. The held-out coherence design needs specifying.**
(a) A held-out split of about 400 short abstracts leaves most top-word pairs at zero co-occurrence. Bootstrap duplicates inflate co-occurrence counts and phrase detection. Palmetto needs a large Wikipedia index.
(c)
- Name the external reference corpus: a versioned OpenAlex field dump of ≥50k abstracts.
- Report whether method rankings agree across reference corpora.
- Use subsampling without replacement, not the bootstrap, for every text resample.
- Use hand-computable NPMI fixtures as the fallback for V8 if Palmetto cannot run.

**7. Statistical decision rules are missing.**
(a) The plan never says what "better" means when criteria conflict. Seeds measure only algorithmic variance; with 3 corpora, nothing can be inferred about corpora in general. The current grid is still ranked by a composite (`config/experiments.yaml`: "c_v × topic diversity × topic-count penalty"), and there are only 10 seeds.
(c)
- One primary endpoint per decision (V1 AMI). The other criteria are guardrails with pre-set non-inferiority margins.
- Fix a smallest effect size of interest (SESOI) and use TOST to claim equivalence.
- The Holm family is the primary-endpoint comparisons within one decision.
- Ties go to the simpler or current default.
- Score "transparency" with a rubric written before experiments.
- Replace the scoring in `experiments.yaml`.

**8. There is no compute budget.**
(b) UMAP and HDBSCAN are forced to `n_jobs=1` for determinism (`bertopic_model.py:428,444,483,600`). A 40-cell grid × 30 seeds × resamples × 3 corpora comes to hundreds of CPU-hours on a Mac.
(c)
- Each pre-registration states its compute budget.
- Use two phases: screen with 10 seeds on subsamples, then confirm the top 3 with 30 seeds.
- In S2, parse once with spaCy, cache the result, and apply filters after the parse.
- Run a random sample of specifications rather than the full multiverse.

**9. Ordering and dependencies.**
(a)
- S2 is judged with S3's ruler: S2 is "scored on the downstream stability" (l.230), but stability and V1 are built in S3 (l.292).
- S7 needs S9's clusters (l.436), yet S9 is only "parallel" in what is in practice a sequential, one-person programme.
- No stage builds V2–V8.
- The judge appears in both S3 and S10.
- Decisions are made one stage at a time, so stage order shapes the defaults.

(c)
- Split S2: S2a (defects and harness) now, S2b (the decision) after S3.
- Schedule S9 before S7.
- S3 builds a shared validation kit (V1–V7).
- S3 owns the judge.
- Add a final joint robustness check over preprocessing × track defaults in S12.

**10. Track A's stability measure is circular.**
(b) The medoid is chosen by maximum mean ARI (`cooccurrence.py:956-957`). The same quantity is then reported as stability (`:983`), so it is the maximum by construction. It varies only the seed on a fixed graph, yet it is called "bootstrap" (`:758-777`).
(c) In S4, measure stability on document subsamples and compute it on draws not used to select the medoid. Remove the Louvain and "both" paths (`:1049-1061`, `:1527`, `paper_index.py:310-320`) and the python-louvain dependency.

**11. V9 (Wilden) cannot validate the text methods.**
(a)
- Wilden 2018 is an SSRN working paper (`README.md:117-119`).
- Wilden's corpus is WoS 2017 (3,949); ours is Scopus 2026 (4,709).
- The A3 appendix lists only 102 papers, and its clusters are bibliographic-coupling clusters of the 500 most-cited papers. Text-vs-A3 AMI therefore measures how far text and citation structure diverge, not method quality.
- Wilden checked keyword hits by hand; our counts match word stems (`wilden_keyword_frequencies.py` docstring).

(c)
- Call V9 reproduction evidence, not validation.
- Report a permutation null and bootstrap CI for AMI at n≈100.
- Put the top-500 most-cited selection into `config/bibliometrics/wilden.yaml`.
- Assign `scripts/replication/*` and `scripts/analysis/*` to S7, with tests.
- Fix the stale `fed396d79c96` defaults (`compare_runs.py:20`, `rag/api.py:74-76`).

**12. Analytic steps no stage covers.**
(b)
- Dendrogram docstring says Ward; the code uses average linkage (`topic_plots.py:503` vs `:526`).
- The intertopic map uses centroids in 2-D UMAP (`topic_plots.py:410-423`).
- Network layout uses `spring_layout` with k=5 and 800 iterations (`bibliometric_plots.py:91`).
- Thresholds differ per period (`config/bibliometrics/flow.yaml`, `time_periods`), so periods cannot be compared.
- "flow" is hard-coded in the theme stop words (same file).
- Reference keys come from `bibliometrics/text.py` (`normalize_author`, `title_fingerprint`).
- The abstract recovery table is hand-made (`curation/abstracts.py`).

(c) Give each step a method card in its owning stage. Figures get cards stating which statistic and distance they show.

**13. Run identity does not enforce the "new defaults → new id" policy.**
(b)
- The digest excludes code, library versions and Hugging Face model revisions (`ingestion/base.py:293-364`; `architecture.md`: "The id identifies the inputs, not the code").
- `hf_models.py:106` loads models by name with no revision pin.
- Golden tests skip in CI because `data/` is not versioned (`docs/testing.md`).

(c)
- Append a register/methods version and pinned model revisions to the digest, only when they differ from the reported runs, as is already done for the seed.
- Golden tests run on flow-open and synthetic data, with numeric tolerances across macOS and Linux.

**14. S0 under-states the environment repair.**
(b) The repo's own `.venv` launchers also exec the deleted path (`.venv/bin/litsynth` line 2; `pyvenv.cfg` `command=`). Virtual environments cannot be moved.
(c) Recreate `.venv` from `requirements/lock.txt` rather than only running `pip install -e .`.

**15. Sizing is too low, and the tool release has no cut point.**
(a) Realistic sizes: S1 3, S3 3–4, S6 3, S9 3–4, S12 3. That is about 30–34 sessions in total.
(c)
- JOSS release after S0, S1, S2a and S3, plus a cross-track sweep of fixes that leave results unchanged, plus a slimmed S12 (licence, open example, CI, docs, JSON CLI).
- Defer to the methods paper:
  - the MCP server;
  - FASTopic, CTM and TopicGPT;
  - local and key-route main paths;
  - dynamic BERTopic;
  - Leximancer;
  - the Track D rebuild (mark it experimental);
  - the LLM narrative (turn it off).
- Limit mutation testing to the pure-math functions.

**16. What would get the work rejected.**
- **No licence** (`README.md:129-132`). Resolve it in S0, not S12: a refusal forces a rewrite of the bibliometric half.
- **Authorship.** Disclose AI assistance and add a CRediT contribution statement.
- **Install.** The lock file is macOS arm64 only (`requirements/README.md`) and `requires-python` is 3.12 only (`pyproject.toml:10`). Add a Linux lock, a PyPI release and a Zenodo DOI.
- **Pre-registration timestamps.** Push each pre-registration as its own commit (or use OSF) so the timing can be verified.
- **"Best available option."** Restate it as "best among a pre-registered candidate set".
- **Scopus data.** Reviewers cannot reproduce flow or wilden. Say so, and ship the derived non-text outputs.

### Critical Files for Implementation
- ~/.claude/plans/fuzzy-sprouting-moon-of-cc9e5210-24ea-4e3c-aa57-d9ec3c9b5f07.md
- src/litsynth/ingestion/base.py
- src/litsynth/text_mining/cooccurrence.py
- scripts/replication/compare_wilden_text.py
- config/experiments.yaml
