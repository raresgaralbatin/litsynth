# Testing guide

Practical reference for running, writing, and debugging tests in this
project. Read this before adding a new test or trying to make a failing
test green.

---

## Tiers

Tests fall in three tiers by their data dependency. Run accordingly.

| Tier | What it needs | How to run | Behavior on missing data |
|---|---|---|---|
| **Unit** | Nothing on disk; uses synthetic fixtures in [tests/text_mining/conftest.py](tests/text_mining/conftest.py) (`FakeCNLP`, `sample_corpus`). | `pytest tests/text_mining/test_cooccurrence.py -q` | always runs |
| **Integration (flow)** | The `acb63d619148` flow-corpus run on disk in `data/outputs/`. | `python scripts/run_pipeline.py --dataset flow` *once*, then `pytest tests/text_mining/test_temporal.py` | `pytest.skip` with actionable message |
| **Benchmark / LLM** | API key or `csikszentmihalyi` curated run. | gated by `RUN_LLM_TESTS=1` env or `pytest --benchmark`; see [tests/text_mining/test_bertopic_model.py:337](tests/text_mining/test_bertopic_model.py#L337) for the `skipif` pattern. | skipped by default |

Default `pytest` runs **unit + integration**. Benchmark/LLM tests require
explicit opt-in.

---

## The Phase H runtime/config split

Some Phase H tests broke twice for the same reason — worth pinning here.

`CooccurrenceSettings` carries the **declared** floors
(`min_concept_freq`, `min_edge_weight`). At `extract()`-time
`ConceptExtractor` computes **effective** floors that scale with corpus
size and stores them on `self._eff_min_concept_freq` and
`self._eff_min_edge_weight` ([src/text_mining/cooccurrence.py:151-155](src/text_mining/cooccurrence.py#L151)).
`_compute_pmi()` reads the `_eff_*` attributes, not the config.

Consequence: any test that calls `_compute_pmi()` (or any internal that
reads `_eff_*`) **without** going through `extract()` first must set both
attributes manually. The pattern is in `make_extractor()` at
[tests/text_mining/test_cooccurrence.py:42-56](tests/text_mining/test_cooccurrence.py#L42-L56). Copy it; don't
reinvent it.

---

## Tests that need data on disk

The temporal tests load cached per-track outputs from
`data/outputs/{run_id}/`, which `.gitignore` excludes. A fresh clone
won't have them.

Pattern: skip with a clear regen command.
See [tests/text_mining/test_temporal.py:37-65](tests/text_mining/test_temporal.py#L37-L65) — `_require_run_dir()` checks
both the directory and the specific required artefacts, and skips with
the regen command embedded in the message.

Add a new data-dependent test by:
1. Declaring required artefact paths up top (constant list).
2. Calling the existing `_require_run_dir()` helper from the fixture.

Don't write a test that *errors* on missing data — skip cleanly.

---

## The pyvis "no visible nodes" trap

`save_outputs()` calls `_build_pyvis_html()` with default
`min_community_size=5` — production-tuned for the supervisor-facing
network ([src/text_mining/cooccurrence.py:1300](src/text_mining/cooccurrence.py#L1300)). The
synthetic test corpus has 3 concepts, so every community is below the
threshold and the writer returns early without writing a file.

Two options when testing the writer on small fixtures:

1. **Call `_build_pyvis_html` directly** with
   `min_community_size=1`. Used at
   [tests/text_mining/test_cooccurrence.py:530-549](tests/text_mining/test_cooccurrence.py#L530).
2. **Use a fixture corpus large enough** that production thresholds pass.
   We don't currently do this — synthetic data takes more LOC than the
   direct-call workaround.

---

## BERTopic determinism

Even with a fixed seed, BERTopic had observable run-to-run drift —
K=23 ↔ K=25 on the production csikszentmihalyi corpus — because UMAP and
HDBSCAN ran with all cores by default and threading order broke ties
non-deterministically ([docs/reports/audit_2026-06-14.md:90-98](docs/reports/audit_2026-06-14.md#L90-L98)).

The Phase M post-audit fix pins `n_jobs=1` on UMAP and
`core_dist_n_jobs=1` on HDBSCAN in both
[src/text_mining/bertopic_model.py](src/text_mining/bertopic_model.py)
and
[scripts/run_bertopic_variant.py](scripts/run_bertopic_variant.py).
This is slower (~1× wall-clock) but eliminates the thread-scheduling
nondeterminism.

A regression test asserts that two refits at the same seed produce K
within `[2, 30]` and |Δ K| ≤ 3 — strict equality would still flake
because c-TF-IDF tie-breaking and `reduce_outliers` have residual
nondeterminism. See
[tests/text_mining/test_bertopic_model.py::test_refit_topic_count_within_bounds](tests/text_mining/test_bertopic_model.py#L249).

**If you tighten this assertion**, first verify that BERTopic itself is
deterministic on your platform — it isn't, on macOS arm64 + Python 3.14
with the pinned library versions. See the README's reproducibility
caveat.

---

## The `.venv-scispacy/` subprocess pattern

scispacy needs spaCy 3.7.x and refuses to build on Python 3.14, so the
main `.venv312/` can't host it. The benchmark spawns scispacy
tokenisation in a sidecar venv via subprocess at
[scripts/benchmark_tokenizers.py:227](scripts/benchmark_tokenizers.py#L227).

Tests do not exercise this path (no scispacy fixture, no subprocess
mocking). If you change the subprocess shim, add a test that asserts the
emitted command is a list (no `shell=True`).

---

## Counts and timings

- **161 tests** (after Phase M); ~41 s wall-clock on Apple silicon
- **Three fixture sources**: `tests/conftest.py` (project-wide),
  `tests/text_mining/conftest.py` (FakeCNLP + synthetic 10-paper corpus),
  per-file local fixtures
- Tests mirror `src/` structure:
  `src/text_mining/bertopic_model.py` → `tests/text_mining/test_bertopic_model.py`

---

## When tests break

Triage order:
1. **Is it a fixture failure?** Look at the error line: `FileNotFoundError`
   on `data/outputs/...` means missing data, not broken code — re-read
   the "Tests that need data on disk" section above.
2. **Did Phase H come into play?** Any cooccurrence test exercising
   `_compute_pmi()` directly needs the `_eff_*` setup from
   `make_extractor()`.
3. **Is it BERTopic K-drift?** If the new K is outside `[2, 30]` or
   |Δ K| > 3, n_jobs may have unpinned. Grep
   `src/text_mining/bertopic_model.py` for `n_jobs=1`.
4. **Did config defaults shift?** Tuner-chosen `min_cluster_size` etc.
   live in `config/models/bertopic.yaml` — tests should range-check
   (`2 <= value <= 50`), not equality-check. Pattern at
   [tests/text_mining/test_bertopic_model.py::test_loads_from_yaml](tests/text_mining/test_bertopic_model.py#L123).
