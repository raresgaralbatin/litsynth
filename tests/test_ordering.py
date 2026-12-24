"""Tests for litsynth.ordering: tied values fall in the same order on every platform."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer

from litsynth.ordering import count_most_frequent_words, platform_stable


def test_short_rows_keep_ties_in_place() -> None:
    # Fewer than 17 values are sorted by insertion, which keeps ties in place:
    # [2, 1, 1, 2, 1, 1] → ones at 1, 2, 4, 5, then twos at 0, 3. Best three first: 3, 0, 5.
    # numpy's AVX2 sort answers 0, 3, 4 for the same numbers.
    scores = np.array([2.0, 1.0, 1.0, 2.0, 1.0, 1.0])
    assert platform_stable(scores).argsort()[-3:][::-1].tolist() == [3, 0, 5]


def test_longer_rows_are_pinned() -> None:
    """Above 16 values quicksort moves ties; this order was recorded on macOS arm64."""
    scores = np.array([2.0 if i % 3 == 0 else 1.0 for i in range(40)])
    assert platform_stable(scores).argsort()[-5:][::-1].tolist() == [39, 27, 3, 6, 9]


def test_most_frequent_words_with_ties_at_the_cut() -> None:
    # Totals: ant 1, bee 1, cat 2, dog 1. The cut at two keeps "cat" and the first tied word.
    counts, words = count_most_frequent_words(["cat ant bee", "cat dog"], CountVectorizer(), 2)
    assert words.tolist() == ["ant", "cat"]
    assert counts.toarray().tolist() == [[1, 1], [0, 1]]


def test_most_frequent_words_replaces_max_features() -> None:
    """Without ties at the cut: exactly the words and weights of TfidfVectorizer(max_features=...)."""
    # totals: alpha 5, beta 4, gamma 3, delta 2, omega 1; the three most frequent are kept
    texts = ["alpha alpha alpha beta gamma", "beta beta beta delta omega", "alpha alpha gamma gamma delta"]
    reference = TfidfVectorizer(max_features=3, sublinear_tf=True)
    expected = reference.fit_transform(texts).toarray()

    counts, words = count_most_frequent_words(texts, CountVectorizer(), 3)
    weights = TfidfTransformer(sublinear_tf=True).fit_transform(counts).toarray()

    assert words.tolist() == reference.get_feature_names_out().tolist() == ["alpha", "beta", "gamma"]
    np.testing.assert_array_equal(weights, expected)


def test_filters_of_the_counter_apply_before_the_cut() -> None:
    """max_df drops "alpha" (in every text) before the most frequent words are counted."""
    texts = ["alpha alpha beta beta", "alpha beta gamma", "alpha delta"]
    _, words = count_most_frequent_words(texts, CountVectorizer(max_df=0.9), 1)
    assert words.tolist() == ["beta"]
