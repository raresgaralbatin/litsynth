"""Cluster themes: the top TF-IDF words of each cluster's titles and abstracts."""

from __future__ import annotations

import logging
from collections import defaultdict

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from litsynth.bibliometrics.config import ThemeSettings
from litsynth.bibliometrics.labels import LabelFormatter

log = logging.getLogger(__name__)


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

    # generic research vocabulary and the corpus's focal terms (config: themes.extra_stop_words)
    custom_stop_words = list(settings.extra_stop_words)

    vectorizer = TfidfVectorizer(stop_words=list(ENGLISH_STOP_WORDS | set(custom_stop_words)),
                                 max_df=settings.max_df, max_features=settings.max_features)
    try:
        X = vectorizer.fit_transform(corpus)
    except ValueError:
        return {cid: "insufficient text" for cid in cids}

    feature_names = vectorizer.get_feature_names_out()
    themes = {}
    for i, cid in enumerate(cids):
        row = X.getrow(i).toarray()[0]
        top_words = feature_names[row.argsort()[-n_words:][::-1]]
        themes[cid] = labels.cluster(" / ".join(top_words).title())
    return themes
