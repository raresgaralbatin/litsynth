"""The derived lock files pin the same versions as requirements/lock.txt.

lock.txt is the environment of the reported runs (macOS, Python 3.12). CI on other
platforms says something about that environment only while the versions agree.
"""

from __future__ import annotations

import re

import pytest

from litsynth.paths import PROJECT_ROOT

REQUIREMENTS = PROJECT_ROOT / "requirements"
TRANSFORMER_MODEL = {"en-core-web-trf", "spacy-curated-transformers", "curated-transformers",
                     "curated-tokenizers"}
# Lock file -> (packages it leaves out, packages it adds), as its header states.
DERIVED = {
    "lock-linux.txt": (TRANSFORMER_MODEL | {"appnope"}, {"jeepney", "secretstorage"}),
    "lock-macos-py313.txt": (TRANSFORMER_MODEL, set()),
}

pytestmark = pytest.mark.skipif(not REQUIREMENTS.is_dir(), reason="lock files not in this checkout")


DASHBOARD = "lock-dashboard.txt"  # installed on top of the others


def read_pins(name: str) -> dict[str, str]:
    """Return package -> pin ('==1.2' or '@ url') with normalised package names."""
    pins = {}
    for line in (REQUIREMENTS / name).read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([A-Za-z0-9._-]+)\s*(==\S+|@ \S+)", line.strip())
        if match:
            pins[re.sub(r"[-_.]+", "-", match[1]).lower()] = match[2]
        else:
            assert not line.strip() or line.startswith(("#", "--")), f"{name}: unpinned line {line!r}"
    return pins


@pytest.mark.parametrize("name", sorted(DERIVED))
def test_derived_lock_matches_reported_environment(name: str) -> None:
    left_out, added = DERIVED[name]
    reference, derived = read_pins("lock.txt"), read_pins(name)
    assert set(reference) - set(derived) == left_out
    assert set(derived) - set(reference) == added
    different = {p: (reference[p], derived[p]) for p in reference.keys() & derived.keys()
                 if reference[p] != derived[p]}
    assert different == {}


@pytest.mark.parametrize("name", ["lock.txt", *sorted(DERIVED)])
def test_dashboard_lock_adds_packages_only(name: str) -> None:
    assert read_pins(DASHBOARD).keys().isdisjoint(read_pins(name))
