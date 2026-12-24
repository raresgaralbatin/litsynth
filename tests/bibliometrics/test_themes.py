"""Tests for cluster themes and representative papers, including tied values."""

from __future__ import annotations

import networkx as nx
import pandas as pd

from litsynth.bibliometrics.config import ThemeSettings
from litsynth.bibliometrics.labels import LabelFormatter
from litsynth.bibliometrics.themes import extract_cluster_themes, tfidf_top_vocabulary
from litsynth.visualization.bibliometric_plots import cluster_stats


def _graph(texts: dict[int, list[str]]) -> nx.Graph:
    """A graph without edges: one node per text, labelled with its cluster."""
    graph = nx.Graph()
    for cluster, titles in texts.items():
        for title in titles:
            graph.add_node(graph.number_of_nodes(), cluster=cluster, title=title, abstract="")
    return graph


def test_theme_words_by_weight_with_ties() -> None:
    # Cluster 0: "zebra" twice, "apple" and "mango" once each and tied → the later column first.
    themes = extract_cluster_themes(
        _graph({0: ["zebra apple", "zebra mango"], 1: ["river stone"]}), LabelFormatter(),
        ThemeSettings(n_words=3))
    assert themes[0] == "Zebra / Mango / Apple"


def test_vocabulary_drops_stop_words_then_keeps_the_most_frequent() -> None:
    # "the" is in sklearn's list, "flow" in the settings. Totals: zebra 3, apple 2, mango 1.
    corpus = ["the flow zebra zebra apple", "the flow zebra apple mango"]
    weights, words = tfidf_top_vocabulary(
        corpus, ThemeSettings(max_features=2, max_df=1.0, extra_stop_words=("flow",)))
    assert words.tolist() == ["apple", "zebra"]
    assert weights.shape == (2, 2)


def test_representative_papers_with_tied_citations() -> None:
    # Citations [1, 2, 2, 1, 2]: pandas reverses, sorts and reverses back, so ties keep row order.
    graph = nx.Graph()
    for node, citations in enumerate([1, 2, 2, 1, 2]):
        graph.add_node(node, cluster=0, citations=citations, year=2000)
    stats, _ = cluster_stats(graph)
    representatives: pd.DataFrame = stats[0][4]
    assert representatives.index.tolist() == [1, 2, 4]
