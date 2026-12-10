# Baseline before the methods review

State: tag `v0.2-pre-review` (commit 5bf7a39), 2026-12-10, macOS arm64, Python 3.12.13,
environment rebuilt from `requirements/lock.txt`.

| Check | Result |
|---|---|
| `pytest -q` | 353 passed, 1 skipped (needs `ANTHROPIC_API_KEY`), 61 warnings, 137 s |
| `ruff check src tests scripts` | all checks passed |
| `litsynth datasets` | flow `65fb1dd7b268`, wilden `f8c3cb7fbe18`, flow_wos `2605b25fe1fc` |
| Outputs on disk | `data/outputs/65fb1dd7b268` (101 files), `data/outputs/f8c3cb7fbe18` (93 files) |

`golden_sha256_<run_id>.txt` lists the SHA-256 of every file of a reported run. To check
a run folder later: `cd data/outputs/<run_id> && shasum -a 256 -c
../../../docs/methods-review/baseline/golden_sha256_<run_id>.txt`.

The test log is `pytest_baseline.txt`. CI (`.github/workflows/ci.yml`) has never run.
