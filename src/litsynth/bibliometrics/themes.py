"""Cluster themes: the top TF-IDF words of each cluster's titles and abstracts."""

from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfTransformer

from litsynth.bibliometrics.config import ThemeSettings
from litsynth.bibliometrics.labels import LabelFormatter
from litsynth.bibliometrics.ordering import platform_stable

log = logging.getLogger(__name__)


def tfidf_top_vocabulary(corpus: list[str], settings: ThemeSettings) -> tuple[csr_matrix, np.ndarray]:
    """TF-IDF weights (documents × words) and the words, for the max_features most frequent words."""
    # generic research vocabulary and the corpus's focal terms (config: themes.extra_stop_words)
    stop_words = list(ENGLISH_STOP_WORDS | set(settings.extra_stop_words))
    counter = CountVectorizer(stop_words=stop_words, max_df=settings.max_df)
    counts = counter.fit_transform(corpus)
    words = counter.get_feature_names_out()

    # The same steps as TfidfVectorizer(max_features=...), which cannot be used here: it cuts
    # the vocabulary with a sort that keeps different tied words on different processors.
    totals = np.asarray(counts.sum(axis=0)).ravel()
    most_frequent = platform_stable(-totals).argsort()[:settings.max_features]
    kept = np.sort(most_frequent)   # back to alphabetical columns
    return TfidfTransformer().fit_transform(counts[:, kept]), words[kept]


def extract_cluster_themes(G, labels: LabelFormatter, settings: ThemeSettings) -> dict:
    """Top TF-IDF words of each cluster's titles and abstracts, as 'Word / Word / Word'."""
    n_words = settings.n_words
    cluster_texts = defaultdict(list)
    for _, data in G.nodes(data=True):
        cid = data.get("cluster", -1)
        if cid == -1: continue
        text = f"{data.get('title', '')} {data.get('abstract', '')}".strip()
        if text and text.lower() != "nan":
            cluster_texts[cid].append(text)

    if not cluster_texts:
        return {}

    cids = list(cluster_texts.keys())
    corpus = [" ".join(cluster_texts[cid]) for cid in cids]

    try:
        X, feature_names = tfidf_top_vocabulary(corpus, settings)
    except ValueError:
        return {cid: "insufficient text" for cid in cids}

    themes = {}
    for i, cid in enumerate(cids):
        row = X.getrow(i).toarray()[0]
        top_words = feature_names[platform_stable(row).argsort()[-n_words:][::-1]]
        themes[cid] = labels.cluster(" / ".join(top_words).title())
    return themes
