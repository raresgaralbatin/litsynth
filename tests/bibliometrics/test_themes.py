"""Tests for cluster themes and for the platform-independent order of tied values."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from litsynth.bibliometrics.config import ThemeSettings
from litsynth.bibliometrics.labels import LabelFormatter
from litsynth.bibliometrics.ordering import platform_stable
from litsynth.bibliometrics.themes import extract_cluster_themes, tfidf_top_vocabulary
from litsynth.visualization.bibliometric_plots import cluster_stats


def _graph(texts: dict[int, list[str]]) -> nx.Graph:
    """A graph without edges: one node per text, labelled with its cluster."""
    graph = nx.Graph()
    for cluster, titles in texts.items():
        for title in titles:
            graph.add_node(graph.number_of_nodes(), cluster=cluster, title=title, abstract="")
    return graph


def test_tied_values_keep_the_reported_order() -> None:
    # Fewer than 17 values are sorted by insertion, which keeps ties in place:
    # [2, 1, 1, 2, 1, 1] → ones at 1, 2, 4, 5, then twos at 0, 3. Best three first: 3, 0, 5.
    # numpy's AVX2 sort answers 0, 3, 4 for the same numbers.
    scores = np.array([2.0, 1.0, 1.0, 2.0, 1.0, 1.0])
    assert platform_stable(scores).argsort()[-3:][::-1].tolist() == [3, 0, 5]


def test_longer_tied_rows_are_pinned() -> None:
    """Above 16 values quicksort moves ties; this order was recorded on macOS arm64."""
    scores = np.array([2.0 if i % 3 == 0 else 1.0 for i in range(40)])
    assert platform_stable(scores).argsort()[-5:][::-1].tolist() == [39, 27, 3, 6, 9]


def test_theme_words_by_weight_with_ties() -> None:
    # Cluster 0: "zebra" twice, "apple" and "mango" once each and tied → the later column first.
    themes = extract_cluster_themes(
        _graph({0: ["zebra apple", "zebra mango"], 1: ["river stone"]}), LabelFormatter(),
        ThemeSettings(n_words=3))
    assert themes[0] == "Zebra / Mango / Apple"


def test_vocabulary_cut_matches_sklearn_without_ties() -> None:
    """Without ties at the cut, weights and words equal TfidfVectorizer(max_features=...)."""
    # totals: alpha 5, beta 4, gamma 3, delta 2, omega 1; the three most frequent are kept
    corpus = ["alpha alpha alpha beta gamma", "beta beta beta delta omega", "alpha alpha gamma gamma delta"]
    settings = ThemeSettings(max_features=3, max_df=1.0)
    reference = TfidfVectorizer(stop_words=list(ENGLISH_STOP_WORDS), max_df=1.0, max_features=3)
    expected = reference.fit_transform(corpus).toarray()

    weights, words = tfidf_top_vocabulary(corpus, settings)

    assert words.tolist() == reference.get_feature_names_out().tolist() == ["alpha", "beta", "gamma"]
    np.testing.assert_array_equal(weights.toarray(), expected)


def test_vocabulary_cut_with_ties() -> None:
    # Totals: ant 1, bee 1, cat 2, dog 1. The cut at two keeps "cat" and the first tied word.
    _, words = tfidf_top_vocabulary(["cat ant bee", "cat dog"], ThemeSettings(max_features=2, max_df=1.0))
    assert words.tolist() == ["ant", "cat"]


def test_representative_papers_with_tied_citations() -> None:
    # Citations [1, 2, 2, 1, 2]: pandas reverses, sorts and reverses back, so ties keep row order.
    graph = nx.Graph()
    for node, citations in enumerate([1, 2, 2, 1, 2]):
        graph.add_node(node, cluster=0, citations=citations, year=2000)
    stats, _ = cluster_stats(graph)
    representatives: pd.DataFrame = stats[0][4]
    assert representatives.index.tolist() == [1, 2, 4]
