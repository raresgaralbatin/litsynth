# computational-research-synthesis

Reproducible, transparent, open-source pipeline for computational literature
synthesis. Replicates and extends Wilden et al. (2018)'s quantitative
literature-review methodology using Csikszentmihalyi (1975) *Play and Intrinsic
Rewards* as the focal reference work.

Current curated corpus: **1,860 Web of Science / Scopus citing articles
(1984–2026)**, filtered per FT50 ∪ ABS≥3 ∪ VHB-Marketing≥B ∪ Scopus-Q1-Marketing.

---

## What's in here

| Layer | What it does |
|---|---|
| `src/ingestion/` | Adapters for WoS, Scopus, OpenAlex, Crossref → canonical `Paper` Pydantic model |
| `src/preprocessing/` | spaCy + bigram pipeline producing the shared tokenised corpus |
| `src/text_mining/` | Four parallel analysis tracks: co-occurrence (PMI + Louvain), BERTopic, classical (LSA / LDA / NMF), LLM extraction |
| `src/evaluation/` | Coherence (c_v / c_npmi / u_mass), topic diversity, Jaccard stability, IRBO, multi-metric comparison |
| `src/visualization/` | Plotly + matplotlib renderers (topic plots, temporal plots, evaluation plots) |
| `scripts/` | End-to-end orchestrator (`run_pipeline.py`) plus per-feature runners (variant ablations, benchmarks, supervisor-facing exports) |
| `config/` | All hyperparameters in YAML; no magic numbers in code |
| `docs/reports/` | Methodology recommendation, project evolution timeline, code-review trail |

The full output catalogue is in [`OUTPUTS.md`](OUTPUTS.md). The current methodology recommendation is at [`docs/reports/method_recommendation.md`](docs/reports/method_recommendation.md).

---

## Two install paths

This is the **only** repository-level decision a new user has to make.

### Path R — Reproduce the published results

Use exactly the pinned library versions and the persisted outputs to get
bit-identical numbers to what's in our paper / report.

```bash
git clone https://github.com/<you>/computational-research-synthesis.git
cd computational-research-synthesis
uv sync --frozen                  # respects uv.lock, no version drift
# OR:  pip install -e .            (no lockfile guarantee)

# The persisted run outputs are already in data/outputs/{run_id}/.
# To inspect:
ls data/outputs/4c3f7a8047df/    # csikszentmihalyi (curated) — production run
```

The numbers in `docs/reports/method_recommendation.md` and the per-track
artefacts in `data/outputs/4c3f7a8047df/bertopic/`, `.../classical/`,
`.../cooccurrence/`, `.../cooccurrence_combined_v2/`, etc. are the
**ground truth**. Don't re-fit from scratch unless you want to (see the
caveat at the bottom about BERTopic internal nondeterminism).

### Path F — Apply the pipeline to your own corpus

```bash
uv sync                           # solves dependencies fresh from pyproject.toml
# or:  pip install -e .

# 1. Drop your raw corpus into data/raw/
cp my_corpus.csv data/raw/

# 2. Tell the loader how to read it (add a new YAML in config/sources/)
cp config/sources/scopus.yaml config/sources/my_source.yaml
# edit my_source.yaml — set the column-name → Paper-field mapping for your CSV

# 3. Tell the pipeline which focal paper, which corpus, which seed
cp config/base.yaml config/my_focal_paper.yaml
# edit my_focal_paper.yaml — point at your raw file, set random_seed,
#                             pick spaCy model / tokenizer

# 4. Run
python scripts/run_pipeline.py --dataset my_focal_paper
```

The pipeline is fundamentally **config-driven** — every hyperparameter
(model choices, seeds, paths, corpus filters, BERTopic UMAP/HDBSCAN
parameters, classical-model K-search ranges, etc.) lives in YAML. Your
outputs land in `data/outputs/{run_id}/` where `run_id = sha256(config_hash
+ input_hash)[:12]`, so different configs never overwrite each other.

Your results will be reproducible **within your own run** at the same
random seed. They are not bit-identical to ours because the corpus is
different — and that's the right behaviour.

---

## Quick smoke test

```bash
# Smallest possible sanity run on the bundled flow corpus:
python scripts/run_pipeline.py --dataset flow --only-fast
# ~30 seconds on a recent laptop. Skips BERTopic + LLM tracks.
```

---

## Two important reproducibility caveats

1. **BERTopic — artifact preservation, not algorithmic re-derivation.**
   The persisted artefacts in `data/outputs/4c3f7a8047df/bertopic/` are
   the canonical **K=23** partition our supervisor reviewed. Treat them
   as ground truth; **do not refit to "verify"**. Provenance details
   (SHA-256 hashes, library versions, hyperparameters) are in
   [`data/outputs/4c3f7a8047df/bertopic/PROVENANCE.md`](data/outputs/4c3f7a8047df/bertopic/PROVENANCE.md).

   These artifacts were produced **before** the Phase M (2026-06-14)
   determinism fix. At that time UMAP's `n_jobs=-1` and HDBSCAN's
   `core_dist_n_jobs=-1` defaults broke ties in thread-scheduling order
   even at fixed `random_state`, which produced run-to-run drift in the
   range K ∈ {23, 24, 25} with ~12 boundary papers shifting. Phase M
   pinned `n_jobs=1` on UMAP and `core_dist_n_jobs=1` on HDBSCAN
   ([src/text_mining/bertopic_model.py](src/text_mining/bertopic_model.py),
   [scripts/run_bertopic_variant.py](scripts/run_bertopic_variant.py)),
   so future fits are substantially more deterministic — but the
   determinism point moved, and current code will fit *a* valid 23-ish
   partition that is **not these specific 23 topics**. Residual
   nondeterminism from BERTopic's c-TF-IDF tie-breaking and
   `reduce_outliers` is property of the algorithm and not a per-user
   knob; the regression test
   ([tests/text_mining/test_bertopic_model.py::test_refit_topic_count_within_bounds](tests/text_mining/test_bertopic_model.py))
   asserts |ΔK| ≤ 3 across refits at the same seed.

   The deterministic cross-validation anchor for any user who needs
   bit-identical re-derivation is **NMF + spaCy** in
   `data/outputs/4c3f7a8047df/classical/` (K=8, c_v=0.566; see
   [`docs/reports/method_recommendation.md`](docs/reports/method_recommendation.md)).
2. **Library versions are documented in `pyproject.toml` and pinned in
   `uv.lock`.** As of June 2026 the production environment was:
   `bertopic 0.17.4`, `umap-learn 0.5.11`, `hdbscan 0.8.42`,
   `sentence-transformers 5.3.0`, `gensim 4.4.0`, `scikit-learn 1.8.0`,
   `numpy 2.4.4`, `torch 2.12.0` (Python 3.14, macOS arm64). The full
   transitive closure is in `uv.lock`.

---

## Where to look next

- **What this project actually does and why:** [`CLAUDE.md`](CLAUDE.md) (the design contract for AI agents working on the repo; also makes a fine human onboarding doc).
- **How methodology choices evolved (Phase A through M):** [`docs/reports/project_evolution.md`](docs/reports/project_evolution.md).
- **Final method recommendation with statistics:** [`docs/reports/method_recommendation.md`](docs/reports/method_recommendation.md).
- **What's in each output folder:** [`OUTPUTS.md`](OUTPUTS.md).
- **For AI agents / Claude Code:** the codebase graph in `graphify-out/`. Use `graphify query "<question>"` instead of grepping for faster answers.

---

## Citing

If this code is useful to your work, please cite the paper (forthcoming) and
the underlying methodology references:

- Wilden, R., Hohberger, J., Devinney, T. M., & Lavie, D. (2018). *Revisiting James March (1991): Whither Exploration and Exploitation?* SSRN Working Paper 3266456. — the reference study.
- Wilden, R., Akaka, M. A., Karpen, I. O., & Hohberger, J. (2017). *The evolution and prospects of service-dominant logic*, Journal of Service Research. — the Leximancer precedent the reference study cites.
- Csikszentmihalyi, M. (1975). *Beyond Boredom and Anxiety*. Jossey-Bass.
- Grootendorst, M. (2022). *BERTopic: Neural topic modeling with a class-based TF-IDF procedure*. arXiv:2203.05794.
- Röder, M., Both, A., & Hinneburg, A. (2015). *Exploring the space of topic coherence measures*. WSDM.
