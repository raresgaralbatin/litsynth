"""Subprocess shim: reads {"texts": [...], "stopwords": [...]} on stdin,
emits {"docs": [[token, ...], ...]} on stdout.

Runs inside `.venv-scispacy/` (Python 3.12 + scispacy + en_core_sci_lg) so
the main venv (Python 3.14, incompatible with scispacy's build) can include
scispacy as a tokenizer in benchmark_tokenizers.py without a hard dependency.

Why a subprocess shim instead of an in-process call:
- scispacy requires spaCy 3.7.x, the main project pins spaCy 3.8.x.
- Building scispacy from source on Python 3.14 fails.
- Running the model in its own venv avoids any cross-pollination and keeps
  the main env clean.

Output is JSON over stdout — pipes-as-IPC, no temp files.
"""
from __future__ import annotations

import json
import sys

import spacy

MODEL = "en_core_sci_lg"


def main() -> None:
    payload = json.loads(sys.stdin.read())
    texts: list[str] = payload["texts"]
    stopwords: set[str] = set(payload.get("stopwords", []))

    nlp = spacy.load(MODEL, disable=["parser", "ner"])
    out: list[list[str]] = []
    for doc in nlp.pipe(texts, batch_size=64):
        tokens = [
            t.lemma_.lower()
            for t in doc
            if t.pos_ in {"NOUN", "PROPN", "ADJ"}
            and len(t.lemma_) >= 3
            and t.lemma_.lower() not in stopwords
            and not t.is_stop
            and not t.is_punct
            and not t.is_space
            and not t.like_num
        ]
        out.append(tokens)

    json.dump({"docs": out}, sys.stdout)


if __name__ == "__main__":
    main()
