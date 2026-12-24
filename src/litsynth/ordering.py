"""One order for tied values on every platform.

numpy and pandas promise no order for equal values, and for numbers numpy picks its default
sort by processor: AVX2 or AVX-512 code on Intel and AMD, a plain quicksort on Apple silicon.
A "top N" with ties therefore differed between macOS and Linux. Python objects always get the
plain quicksort, so sorting them gives every platform the order of the reported runs (macOS
arm64). Which of two tied values comes first stays arbitrary; a meaningful rule would change
reported results and is decided per method (docs/methods-review/stages/, S3 to S9).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:   # sklearn is slow to import; its users import it themselves
    from scipy.sparse import csr_matrix
    from sklearn.feature_extraction.text import CountVectorizer


def platform_stable[Values: (np.ndarray, pd.Series)](values: Values) -> Values:
    """The same values as Python objects: a sort key whose ties fall alike on every platform."""
    return values.astype(object)


def count_most_frequent_words(
    texts: Sequence[str], counter: CountVectorizer, max_features: int,
) -> tuple[csr_matrix, np.ndarray]:
    """Counts (texts × words) and the words, for the max_features most frequent words.

    Replaces the ``max_features`` option of sklearn's vectorizers, which cuts the vocabulary
    with a sort that keeps different tied words on different processors. A TfidfTransformer on
    these counts gives exactly the weights of ``TfidfVectorizer(max_features=...)``.
    """
    # float64 as inside TfidfVectorizer: converting integer counts later would re-sort each
    # row, and the weights would then differ in their last digit from the reported runs.
    counts = counter.set_params(dtype=np.float64).fit_transform(texts)
    totals = np.asarray(counts.sum(axis=0)).ravel()
    most_frequent = platform_stable(-totals).argsort()[:max_features]
    kept = np.sort(most_frequent)   # back to alphabetical columns
    return counts[:, kept], counter.get_feature_names_out()[kept]
