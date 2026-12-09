# Reproducing the reported results

The 2026 project study reports two text-mining runs. Every number in the report
traces to one of these directories:

| Study | Dataset | Run id | Papers | Years | BERTopic | NMF | Co-occurrence |
|---|---|---|---|---|---|---|---|
| Flow theory: papers citing Csikszentmihalyi (1975) | `flow` | **`65fb1dd7b268`** | 1,925 | 1984–2026 | 15 topics | 7 topics | 5 communities |
| Exploration–exploitation: papers citing March (1991), after Wilden et al. (2018) | `wilden` | **`f8c3cb7fbe18`** | 4,709 | 1991–2016 | 29 topics | 13 topics | 6 communities |

Earlier run ids that appear in [development/](development/) are superseded
(older corpus versions, configurations or a since-fixed embedding cache).

## 1. Environment

Install from `requirements/lock.txt` ([getting-started.md](getting-started.md)).
The lock is the environment of the reported runs: Python 3.12 on macOS arm64.
On another platform the code runs the same, but floating-point results of the
neural and stochastic steps can differ in the last digits, which can move
papers that sit on a cluster boundary.

## 2. Inputs → run id

The run id is a digest of the corpus, the source-format YAML, the three stop
lists, the preprocessing settings and the model settings
([architecture.md](architecture.md#run-identity)). If your inputs hash to the
reported ids, you are running on exactly the reported inputs:

```bash
litsynth datasets                                     # flow -> 65fb1dd7b268, wilden -> f8c3cb7fbe18
pytest tests/test_datasets.py -k final_run_ids        # the same check as a test
```

**Never edit `config/stopwords/**` or `config/sources/*.yaml`, not even a
comment**: they are hashed as bytes, so any edit changes the run id. Comments in
the other YAML files are safe to edit (they are hashed as parsed values).

## 3. Corpus curation

The two corpora are rebuilt from the raw Scopus exports by the curation drivers.
With the exports listed in [data/README.md](../data/README.md) in place, both
reproduce the delivered corpora byte for byte:

```bash
python scripts/curation/curate_csikszentmihalyi.py    # 7,331 → 1,925 papers
python scripts/curation/curate_wilden.py              # → 4,709 papers
shasum -a 256 data/corpora/*.csv                      # compare with your copy of the delivered corpora
```

The per-step funnel and every dropped paper with its reason are written to
`data/curation/<study>/`.

## 4. Re-deriving a run

The pipeline skips every stage whose outputs exist, so running it on the
reported inputs only re-uses the reported outputs. To re-derive a run from
scratch, move its directories aside first and compare afterwards:

```bash
mv data/outputs/65fb1dd7b268 data/outputs/65fb1dd7b268_reported
mkdir -p data/processed/reported && mv data/processed/*_65fb1dd7b268.* data/processed/reported/
litsynth run flow
python scripts/analysis/compare_runs.py --old 65fb1dd7b268_reported --new 65fb1dd7b268
```

`compare_runs.py` reports the agreement of the two BERTopic partitions (AMI,
ARI), the co-occurrence communities and the NMF selection side by side.

What to expect:

- **Co-occurrence and classical models** are deterministic at the configured
  seeds: the same communities and topics.
- **BERTopic** runs UMAP and HDBSCAN single-threaded at a fixed seed
  (`n_jobs=1`, `core_dist_n_jobs=1`), which removes the thread-scheduling
  nondeterminism of their parallel modes. The run's SPECTER embeddings are
  stored with it (`bertopic/embeddings.npy`, with a fingerprint of the text
  they were computed from), so a re-run on the same platform reuses them.
  Re-encoding on another platform changes the embeddings at the
  floating-point level, and HDBSCAN can then split or merge a boundary topic.
  The seed sweep in `bertopic_stability/` shows the spread to expect.

## 5. Bibliometrics

`litsynth bibliometrics flow` reproduces the coupling, co-citation and main-path
tables (CSV) of the original notebook exactly. The rendered figures (PNG) can
differ in pixel detail between machines (fonts, layout state), not in content.

## 6. Benchmarks and robustness checks

The benchmark, tuning and robustness scripts behind the method chapter are in
`scripts/` ([scripts/README.md](../scripts/README.md)); their outputs go to
`data/benchmark/`, `data/tuning/` and the run directory. They are seeded and
can be re-run, but several take hours (up to 30 seeds × several embeddings).
