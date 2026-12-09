# Locked environments

| File | What it is |
|---|---|
| `lock.txt` | The exact environment of the reported runs (Python 3.12, macOS arm64): every package pinned, including the spaCy models and the gensim commit that supports NumPy 2. |
| `lock-scispacy.txt` | A separate environment for `scripts/benchmarks/_scispacy_tokenize.py` only. scispaCy needs an older spaCy that conflicts with `lock.txt`, so that one benchmark runs in its own virtual environment. |

Install the main environment:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements/lock.txt          # Linux: add --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e . --no-deps
```

`pyproject.toml` states compatible version ranges for installing `litsynth` as a
library; the lock files are what reproduces the reported run identifiers
(`docs/reproducing.md`). Regenerate a lock with `pip freeze --exclude-editable`
from a clean environment.
