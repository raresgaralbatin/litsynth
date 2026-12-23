# Locked environments

| File | What it is |
|---|---|
| `lock.txt` | The exact environment of the reported runs (Python 3.12, macOS arm64): every package pinned, including the spaCy models and the gensim commit that supports NumPy 2. |
| `lock-linux.txt` | The same versions for Linux, Python 3.12 and 3.13, with CPU PyTorch. Used by CI and the Docker image. |
| `lock-macos-py313.txt` | The same versions for macOS arm64 (14 or later), Python 3.13. Used by CI. |
| `lock-dashboard.txt` | Six more packages for `litsynth dashboard`. Install it after one of the files above; it changes none of their versions. |
| `lock-scispacy.txt` | A separate environment for `scripts/benchmarks/_scispacy_tokenize.py` only. scispaCy needs an older spaCy that conflicts with `lock.txt`, so that one benchmark runs in its own virtual environment. |

Install the environment of the reported runs:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements/lock.txt          # or the file for your platform
pip install -e . --no-deps
```

`lock-linux.txt` and `lock-macos-py313.txt` leave out the spaCy transformer model
`en_core_web_trf`, which no configuration uses: one of its dependencies has no wheel for
Python 3.13. Python 3.14 needs newer versions than these locks pin (hdbscan, for example), so
it waits for an upgrade of the environment, which can change results and is decided separately.

`pyproject.toml` states compatible version ranges for installing `litsynth` as a
library; the lock files are what reproduces the reported run identifiers
(`docs/reproducing.md`). Regenerate `lock.txt` with `pip freeze --exclude-editable`
from a clean environment, then give the other two the same versions:
`tests/test_lockfiles.py` fails until they agree.
