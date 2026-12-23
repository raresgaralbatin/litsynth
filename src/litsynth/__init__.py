"""litsynth: reproducible computational literature synthesis.

Two halves share one curated corpus and one ``paper_id`` contract:

- text mining (``litsynth.pipeline``): co-occurrence concept networks, classical
  topic models, BERTopic, temporal and diachronic analysis, RAG over the corpus;
- bibliometrics (``litsynth.bibliometrics``): bibliographic coupling, co-citation
  and main path analysis over the papers' reference lists.
"""

__version__ = "0.3.0"
