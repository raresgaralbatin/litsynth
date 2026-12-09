"""Project-level paths: the single place that knows where the repository root is.

litsynth is used from a clone of the repository (``pip install -e .``): the
configuration lives in ``config/`` and the data in ``data/`` next to the
package, and every relative path in a YAML file is resolved against the
project root. Set ``LITSYNTH_ROOT`` to use another project directory (e.g. a
non-editable install, or a container with the data mounted elsewhere).
Modules import these constants instead of counting
``Path(__file__).parents[...]`` themselves, so moving a module can never
silently change what it treats as the root.
"""

from __future__ import annotations

import os
from pathlib import Path

# src/litsynth/paths.py -> parents[0] = src/litsynth, [1] = src, [2] = repository root
PROJECT_ROOT: Path = Path(
    os.environ.get("LITSYNTH_ROOT") or Path(__file__).resolve().parents[2]
).resolve()

CONFIG_DIR: Path = PROJECT_ROOT / "config"
DATA_DIR: Path = PROJECT_ROOT / "data"
OUTPUTS_DIR: Path = DATA_DIR / "outputs"


def resolve(path: str | Path) -> Path:
    """Return ``path`` as an absolute path, interpreting relative paths from the project root."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p
