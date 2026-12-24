"""One order for tied values on every platform.

numpy and pandas promise no order for equal values, and for numbers numpy picks its default
sort by processor: AVX2 or AVX-512 code on Intel and AMD, a plain quicksort on Apple silicon.
A "top N" with ties therefore differed between macOS and Linux. Python objects always get the
plain quicksort, so sorting them gives every platform the order of the reported runs (macOS
arm64). Which of two tied values comes first stays arbitrary; a meaningful rule would change
reported labels and is a stage S9 decision (docs/methods-review/stages/S9.md).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def platform_stable[Values: (np.ndarray, pd.Series)](values: Values) -> Values:
    """The same values as Python objects: a sort key whose ties fall alike on every platform."""
    return values.astype(object)
