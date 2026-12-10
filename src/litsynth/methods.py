"""Version of the method defaults, shared by the run id and the method register.

A run id hashes the corpus and every configuration file, but a result can also change
because the *code* of a method changed while no configuration did (for example a
corrected formula). ``METHODS_VERSION`` counts such result-changing code decisions.

- Version 0 is the code of tag ``v0.2-pre-review``, which produced the reported runs
  65fb1dd7b268 (flow) and f8c3cb7fbe18 (wilden).
- The methods review (docs/methods-review/) bumps it with each decision that changes
  results without a config change, and ``docs/methods/register.yaml`` carries the same
  number under ``version`` (tests/test_methods.py checks that they agree).
- ``DataLoader._digest_run_inputs`` appends it to the run-id digest only when it is
  not 0, so the reported run ids stay valid.
"""

from __future__ import annotations

METHODS_VERSION: int = 0
