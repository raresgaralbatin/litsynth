"""Bibliometric analysis: bibliographic coupling, co-citation and main path analysis.

Science-mapping half of litsynth, ported from the project-study notebook of
T. Wolf (2026) with unchanged algorithms and outputs. It reads the corpus as
``Paper`` records, like the text-mining half. Modules, in pipeline order:

- ``text``        normalisation of names and titles
- ``references``  Scopus reference strings → canonical keys, fuzzy deduplication
- ``data``        Paper records → analysis frame, exploded reference table
- ``networks``    coupling/co-citation matrices, filtering, Leiden clusters
- ``themes``      TF-IDF cluster themes
- ``main_path``   internal citation DAG, SPLC, main paths and corridor
- ``labels``      display labels (titles, citations, manual overrides)
- ``diagnostics`` threshold sweeps for choosing the per-period thresholds

The per-period run (``litsynth bibliometrics DATASET``) is orchestrated by
``litsynth.pipeline.bibliometrics``; figures are drawn by
``litsynth.visualization.bibliometric_plots``.
"""
