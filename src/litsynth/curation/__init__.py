"""Corpus curation: from a raw database export to the analysis corpus.

The steps a study applies to its raw export before any analysis, each a
small, separately testable function whose parameters come from
``config/curation/<study>.yaml``:

- ``citations``  — does a record really cite the focal work? (fuzzy surname,
  swapped-name and author-less title rules, robust to Scopus misspellings)
- ``journals``   — journal-quality allowlist from FT50 / ABS / VHB / Scopus Q1
- ``abstracts``  — placeholder-abstract detection and hand-verified recovery
- ``duplicates`` — near-duplicate records (re-indexed DOIs, reprints)
- ``ranking``    — the canonical citation-rank order; row N of the curated
  file is ``paper_id`` N (see ``litsynth.ingestion.paper_ids``)

Which steps a study uses, and in which order, is decided by its driver script
in ``scripts/curation/`` (the flow corpus applies all five; the Wilden
replication only the last three, because the reference study applied no
citation or journal criterion).
"""

from litsynth.curation.config import CurationConfig, load_curation_config

__all__ = ["CurationConfig", "load_curation_config"]
