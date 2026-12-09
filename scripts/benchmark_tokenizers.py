"""Tokenizer ablation for the classical topic-modelling track.

For each of N tokenizer pipelines we re-tokenize the same set of abstracts,
build a TF-IDF matrix on the result, then fit LDA / NMF / LSA at fixed
n_topics and score with coherence + diversity. LDA and NMF are re-fit
across 3 seeds for stability; LSA is deterministic.

This complements `benchmark_methods.py` (which holds tokenization fixed and
varies BERTopic embeddings). Together they answer:

  benchmark_methods.py     — "which embedding works best for BERTopic?"
  benchmark_tokenizers.py  — "how sensitive are classical methods to the
                              tokenization choice?"

Tokenizer pipelines compared:

    spacy_sci    — spaCy en_core_sci_lg (scientific domain; production uses spacy_web).
                   Lemmatize + POS filter (NOUN/PROPN/ADJ).
    spacy_web    — spaCy en_core_web_lg (general English).
                   Same lemma + POS filter, but general vocabulary.
    nltk_wordnet — NLTK word_tokenize + WordNetLemmatizer + NLTK pos_tag.
                   Same POS filter mapped via treebank→wordnet.
    gensim_simple — gensim.utils.simple_preprocess (regex tokens, lowercase,
                    no lemmatization, no POS filter). Minimal-preprocessing
                    baseline.

All four pipelines share the same downstream:
    - stopword filter (project's custom list)
    - gensim Phrases bigram detection
    - min frequency cap (≥ 2 docs)
    - max vocabulary cap (50k tokens)

Each tokenizer's coherence is computed against ITS OWN tokenized reference
corpus — absolute coherence values are NOT directly comparable across
tokenizers, but within-tokenizer ranking (LDA vs NMF vs LSA) is.

Outputs to ``data/benchmark/``:
    benchmark_tokenizers.csv
    benchmark_tokenizers.md
    benchmark_tokenizers.html

Usage:
    python scripts/benchmark_tokenizers.py --dataset csikszentmihalyi
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
for noisy in ("gensim", "umap", "hdbscan", "sentence_transformers",
              "transformers", "huggingface_hub", "httpx", "nltk", "spacy"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
log = logging.getLogger("bench_tok")


DATASET_PRESETS = {
    "flow":   ("config/base.yaml",        "data/raw/wos.xls",
               "config/sources/wos.yaml", "wos"),
    "wilden": ("config/wilden_base.yaml", "data/raw/wilden_source_enhanced",
               "config/sources/wos.yaml", "wos"),
    "csikszentmihalyi": (
        "config/base.yaml",
        "data/raw/csikszentmihalyi_source_enhanced/csikszentmihalyi_curated.csv",
        "config/sources/scopus.yaml", "scopus",
    ),
    # v3 corpus (2026-09-08): placeholder abstracts recovered where they
    # exist, near-duplicates removed. See scripts/curate_csikszentmihalyi.py.
    "csikszentmihalyi_v3": (
        "config/base.yaml",
        "data/raw/csikszentmihalyi_source_enhanced/csikszentmihalyi_curated_v3.csv",
        "config/sources/scopus.yaml", "scopus",
    ),
    # v4 (2026-09-08): corrected citation check and near-duplicate key.
    "csikszentmihalyi_v4": (
        "config/base.yaml",
        "data/raw/csikszentmihalyi_source_enhanced/csikszentmihalyi_curated_v4.csv",
        "config/sources/scopus.yaml", "scopus",
    ),
}

# Fixed n_topics per algorithm = the K selected by the production c_v grid on the
# final corpus (run 45b2eb8f2142, corpus v4): K = 7 for LDA, NMF and LSA.
# (Before 2026-09-09 this was 19 / 8 / 7, from the v1 grid.)
N_TOPICS_PER_METHOD = {
    "lda": 7,
    "nmf": 7,
    "lsa": 7,
}
# 30 seeds matches the embedding ablation for consistency. NMF with
# init="nndsvd" is deterministic — different seeds give bit-identical
# output (visible as c_v_std=0 across runs) — so we only spend the seed
# budget on LDA, the actually-stochastic classical method.
SEEDS = [42, 1337, 2024, 7, 13, 100, 314, 271, 1000, 6_174,
         9_999, 1_618, 2_718, 1_414, 12_345,
         3, 17, 31, 97, 211, 521, 1093, 2_357, 5_711, 8_191,
         16_127, 32_771, 65_537, 131_071, 262_139]
TOPN = 10
MIN_TOKEN_FREQ = 2
MAX_VOCAB = 50_000


def _production_classical() -> dict:
    """The production tf-idf and model settings (config/models/classical.yaml).

    Since 2026-09-12 every fit in this ablation uses them, so that the value for the
    production tokeniser is the production coherence and the other rows differ from it
    by the tokeniser alone."""
    import yaml
    cfg = yaml.safe_load((project_root / "config" / "models" / "classical.yaml").read_text())
    return cfg

# Project's custom stopwords — load once
STOPWORDS_PATH = project_root / "src" / "preprocessing" / "stopwords.txt"


@dataclass
class TokenizerResult:
    tokenizer: str
    method: str
    n_topics: int = 0
    n_vocab: int = 0
    n_features: int = 0     # tf-idf columns after the production bounds and cap
    coherence_c_v_mean: float = float("nan")
    coherence_c_v_std:  float = float("nan")
    coherence_c_npmi_mean: float = float("nan")
    coherence_u_mass_mean: float = float("nan")
    topic_diversity_mean: float = float("nan")
    fit_seconds_mean: float = float("nan")
    n_seeds: int = 1
    notes: str = ""


# ---------------------------------------------------------------------------
# Tokenizer pipelines
# ---------------------------------------------------------------------------

def _load_stopwords() -> set[str]:
    if not STOPWORDS_PATH.exists():
        return set()
    return {
        line.strip().lower()
        for line in STOPWORDS_PATH.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }


def _tokenize_spacy(model_name: str, texts: list[str]) -> list[list[str]]:
    import spacy
    nlp = spacy.load(model_name, disable=["parser", "ner"])
    stopwords = _load_stopwords()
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
            and t.lemma_.isalpha()          # as the production filter
        ]
        out.append(tokens)
    return out


def _tokenize_nltk(texts: list[str]) -> list[list[str]]:
    import nltk
    for resource in ("punkt", "punkt_tab", "wordnet", "averaged_perceptron_tagger",
                     "averaged_perceptron_tagger_eng", "omw-1.4"):
        try:
            nltk.download(resource, quiet=True)
        except Exception:
            pass
    from nltk.corpus import wordnet
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize
    from nltk import pos_tag

    def _tb_to_wn(tag: str) -> str:
        if tag.startswith("J"): return wordnet.ADJ
        if tag.startswith("V"): return wordnet.VERB
        if tag.startswith("R"): return wordnet.ADV
        return wordnet.NOUN  # default NOUN

    lem = WordNetLemmatizer()
    stopwords = _load_stopwords()
    # NLTK gives treebank POS tags; we keep only nouns and adjectives
    out: list[list[str]] = []
    for txt in texts:
        toks = word_tokenize(txt.lower())
        tagged = pos_tag(toks)
        cleaned = [
            lem.lemmatize(w, _tb_to_wn(t))
            for w, t in tagged
            if (t.startswith("N") or t.startswith("J"))
            and w.isalpha()
            and len(w) >= 3
            and w not in stopwords
        ]
        out.append(cleaned)
    return out


def _tokenize_gensim_simple(texts: list[str]) -> list[list[str]]:
    from gensim.utils import simple_preprocess
    stopwords = _load_stopwords()
    return [
        [t for t in simple_preprocess(txt, min_len=3, max_len=40, deacc=True)
         if t not in stopwords]
        for txt in texts
    ]


def _tokenize_scispacy_subprocess(texts: list[str]) -> list[list[str]]:
    """Run scispacy via subprocess into the .venv-scispacy interpreter.

    scispacy is incompatible with the main project's Python 3.14 + spaCy 3.8
    (it pins spaCy 3.7.x and fails to build from source under 3.14).
    The shim at scripts/_scispacy_tokenize.py runs inside a dedicated
    Python 3.12 venv and communicates via JSON on stdin/stdout.
    """
    import subprocess
    py = project_root / ".venv-scispacy" / "bin" / "python"
    shim = project_root / "scripts" / "_scispacy_tokenize.py"
    if not py.exists():
        raise FileNotFoundError(
            f"scispacy venv not found at {py}. "
            "Create with: python3.12 -m venv .venv-scispacy && "
            ".venv-scispacy/bin/pip install scispacy 'spacy>=3.7,<3.8' click "
            "https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_lg-0.5.4.tar.gz"
        )
    payload = json.dumps({"texts": texts, "stopwords": list(_load_stopwords())})
    proc = subprocess.run(
        [str(py), str(shim)],
        input=payload, capture_output=True, text=True, check=True,
    )
    return json.loads(proc.stdout)["docs"]


def _tokenize_stanza(texts: list[str]) -> list[list[str]]:
    """Stanford Stanza tokenize + lemma + POS pipeline (general-purpose).

    Alternative to spaCy with a different POS-tagger architecture
    (bidirectional LSTM rather than spaCy's CNN). Slower but a useful
    well-known third-party comparison point.
    """
    import stanza
    try:
        nlp = stanza.Pipeline(
            "en", processors="tokenize,pos,lemma",
            tokenize_no_ssplit=True, verbose=False, use_gpu=False,
        )
    except Exception:
        # First-run model download
        stanza.download("en", verbose=False)
        nlp = stanza.Pipeline(
            "en", processors="tokenize,pos,lemma",
            tokenize_no_ssplit=True, verbose=False, use_gpu=False,
        )
    stopwords = _load_stopwords()
    out: list[list[str]] = []
    for txt in texts:
        doc = nlp(txt)
        tokens = []
        for sent in doc.sentences:
            for word in sent.words:
                if (word.upos in {"NOUN", "PROPN", "ADJ"}
                    and len(word.lemma or "") >= 3
                    and (word.lemma or "").lower() not in stopwords
                    and (word.lemma or "").isalpha()):
                    tokens.append(word.lemma.lower())
        out.append(tokens)
    return out


def _apply_bigrams(docs: list[list[str]], settings=None) -> list[list[str]]:
    """Phrase detection and vocabulary exactly as the production preprocessor does them.

    Held constant across all tokenizers so the comparison isolates tokenization quality.
    Since 2026-09-12 this delegates to Preprocessor._apply_phrases (bigrams then trigrams
    with the thresholds of config/base.yaml) and Preprocessor._build_vocab, so that the
    production tokeniser's row reproduces the production token stream.
    """
    from src.preprocessing.pipeline import Preprocessor
    if settings is None:
        from src.config import get_settings
        settings = get_settings()
    pre = Preprocessor(settings)
    phrased = pre._apply_phrases(docs)
    vocab = set(pre._build_vocab(phrased))
    return [[t for t in d if t in vocab] for d in phrased]


# ---------------------------------------------------------------------------
# Topic-model fits + scoring
# ---------------------------------------------------------------------------

def _fit_classical(method: str, tfidf_matrix, feature_names, n_topics: int,
                   seed: int, count_matrix=None) -> tuple[list[list[str]], float]:
    """Return (top_words_per_topic, fit_seconds) for the given method+seed.

    LDA is a model of word counts and is fitted on ``count_matrix`` (raw term
    counts over the same vocabulary), as in the production pipeline since
    2026-09-08; fitting it on TF-IDF depresses coherence. NMF and LSA use TF-IDF.
    """
    t0 = time.time()
    if method == "lda":
        from sklearn.decomposition import LatentDirichletAllocation
        if count_matrix is None:
            raise ValueError("LDA needs the raw count matrix")
        c = _production_classical()["lda"]
        model = LatentDirichletAllocation(
            n_components=n_topics, random_state=seed,
            learning_method=c.get("learning_method", "online"),
            learning_offset=float(c.get("learning_offset", 50.0)),
            doc_topic_prior=float(c.get("doc_topic_prior", 0.1)),
            topic_word_prior=float(c.get("topic_word_prior", 0.01)),
            max_iter=int(c.get("max_iter", 200)), n_jobs=1,
        )
        model.fit(count_matrix)
        components = model.components_
    elif method == "nmf":
        from sklearn.decomposition import NMF
        c = _production_classical()["nmf"]
        model = NMF(n_components=n_topics, random_state=seed, init=c.get("init", "nndsvda"),
                    solver=c.get("solver", "mu"), beta_loss=c.get("beta_loss", "frobenius"),
                    max_iter=int(c.get("max_iter", 500)), tol=float(c.get("tol", 1e-4)))
        model.fit(tfidf_matrix)
        components = model.components_
    elif method == "lsa":
        from sklearn.decomposition import TruncatedSVD
        c = _production_classical()["lsa"]
        model = TruncatedSVD(n_components=n_topics, random_state=seed,
                             algorithm=c.get("algorithm", "randomized"), n_iter=int(c.get("n_iter", 10)))
        model.fit(tfidf_matrix)
        components = model.components_
    else:
        raise ValueError(f"unknown method: {method}")

    # Top-N words per topic (abs for LSA which can have negative weights)
    abs_components = np.abs(components) if method == "lsa" else components
    top_idx = np.argsort(abs_components, axis=1)[:, ::-1][:, :TOPN]
    top_words = [[feature_names[i] for i in row] for row in top_idx]
    return top_words, time.time() - t0


def _coherence_set(top_words: list[list[str]],
                   tokenized_corpus: list[list[str]],
                   dictionary) -> dict[str, float]:
    from gensim.models.coherencemodel import CoherenceModel
    out: dict[str, float] = {}
    for metric in ("c_v", "c_npmi", "u_mass"):
        try:
            cm = CoherenceModel(topics=top_words, texts=tokenized_corpus,
                                dictionary=dictionary, coherence=metric,
                                topn=TOPN, processes=1)
            out[metric] = float(cm.get_coherence())
        except Exception as exc:
            log.warning("coherence %s failed: %s", metric, exc)
            out[metric] = float("nan")
    return out


def _topic_diversity(top_words: list[list[str]]) -> float:
    flat = [w for tp in top_words for w in tp[:TOPN]]
    return len(set(flat)) / max(len(flat), 1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(dataset: str) -> None:
    cfg_path, data_rel, src_cfg_rel, loader_type = DATASET_PRESETS[dataset]
    config_path  = project_root / cfg_path
    data_path    = project_root / data_rel
    src_cfg_path = project_root / src_cfg_rel

    from src.config import get_settings, load_source_config
    from src.ingestion.base import ProcessedCorpus
    from gensim.corpora import Dictionary
    from sklearn.feature_extraction.text import TfidfVectorizer

    settings = get_settings(config_path)
    source_cfg = load_source_config(src_cfg_path)
    if loader_type == "scopus":
        from src.ingestion.scopus import ScopusLoader
        loader = ScopusLoader(source_cfg, settings)
    else:
        from src.ingestion.wos import WoSLoader
        loader = WoSLoader(source_cfg, settings)
    run_id = loader.compute_run_id(data_path, src_cfg_path)
    log.info("Dataset: %s, run_id: %s", dataset, run_id)

    processed_dir = project_root / settings.paths.data_processed
    if not ProcessedCorpus.cache_exists(run_id, processed_dir):
        raise SystemExit(
            f"No cached corpus for {run_id}. "
            f"Run the pipeline first: python scripts/run_pipeline.py --dataset {dataset}"
        )
    corpus = ProcessedCorpus.load(run_id, processed_dir)

    # Same input as the production pipeline
    papers = [p for p in corpus.papers if p.abstract]
    from src.preprocessing.pipeline import Preprocessor
    texts = [Preprocessor._get_text(p) for p in papers]   # title + abstract, normalised as in production
    log.info("Benchmarking %d abstracts (run_id=%s)", len(texts), run_id)

    # ---- Define the tokenizer pipelines, detect availability ---------------
    # We test every spaCy model size that's installed (lg/md/sm) because model
    # size affects POS-tagger accuracy and therefore which tokens survive the
    # NOUN/PROPN/ADJ filter — a meaningful ablation axis on its own.
    pipelines: dict[str, Callable[[list[str]], list[list[str]]]] = {}
    import spacy
    spacy_candidates = [
        # (model name, pipeline key, comment)
        ("en_core_sci_lg",  "spacy_sci_lg", "scientific (preferred when installed)"),
        ("en_core_web_lg",  "spacy_web_lg", "general English, large"),
        ("en_core_web_md",  "spacy_web_md", "general English, medium"),
        ("en_core_web_sm",  "spacy_web_sm", "general English, small"),
    ]
    for model_name, key, _comment in spacy_candidates:
        try:
            spacy.load(model_name, disable=["parser", "ner"])
            pipelines[key] = (lambda mn=model_name: lambda ts: _tokenize_spacy(mn, ts))()
        except Exception:
            log.info("spaCy model %s not available — skipping", model_name)

    try:
        import nltk  # noqa: F401
        pipelines["nltk_wordnet"] = _tokenize_nltk
    except ImportError:
        log.warning("nltk not installed — skipping nltk_wordnet")

    # scispacy via subprocess into .venv-scispacy (Python 3.12 + spaCy 3.7)
    if (project_root / ".venv-scispacy" / "bin" / "python").exists():
        pipelines["scispacy_sci_lg"] = _tokenize_scispacy_subprocess
    else:
        log.info("scispacy venv not found at .venv-scispacy — skipping scispacy")

    try:
        import stanza  # noqa: F401
        pipelines["stanza_en"] = _tokenize_stanza
    except ImportError:
        log.warning("stanza not installed — skipping stanza")

    pipelines["gensim_simple"] = _tokenize_gensim_simple

    log.info("Tokenizers to compare: %s", list(pipelines.keys()))

    results: list[TokenizerResult] = []

    for tok_name, tokenize in pipelines.items():
        log.info("=" * 60)
        log.info("Tokenizer: %s", tok_name)
        log.info("=" * 60)

        t_tok = time.time()
        try:
            docs = tokenize(texts)
        except Exception as exc:
            log.error("tokenization failed for %s: %s", tok_name, exc)
            for method in ("lda", "nmf", "lsa"):
                results.append(TokenizerResult(
                    tokenizer=tok_name, method=method.upper(),
                    notes=f"tokenization failed: {exc}"))
            continue
        # Apply bigram detection (held constant)
        docs = _apply_bigrams(docs, settings)
        # Alignment check: the production tokeniser must reproduce the cached token stream.
        cached = [corpus.tokenized_docs.get(p.uid, []) for p in papers]
        same = sum(1 for a, b in zip(docs, cached) if a == b)
        log.info("  identical to the cached production token stream: %d of %d documents (%.1f%%)",
                 same, len(docs), 100 * same / max(len(docs), 1))
        log.info("  tokenized + bigram in %.1fs; avg %.1f tokens/doc",
                 time.time() - t_tok, np.mean([len(d) for d in docs]))

        # Build dictionary and TF-IDF
        dictionary = Dictionary(docs)
        dictionary.filter_extremes(no_below=MIN_TOKEN_FREQ, keep_n=MAX_VOCAB)
        log.info("  dictionary size: %d", len(dictionary))
        if len(dictionary) < 50:
            log.warning("  too few terms — skipping this tokenizer")
            for method in ("lda", "nmf", "lsa"):
                results.append(TokenizerResult(
                    tokenizer=tok_name, method=method.upper(),
                    notes=f"dictionary too small: {len(dictionary)} terms"))
            continue

        # Each doc → space-joined string in the dictionary's vocab; gives us
        # the SAME tokens TF-IDF will see (otherwise sklearn re-tokenizes
        # on whitespace and our bigrams get split).
        allowed = set(dictionary.token2id)
        joined = [" ".join(t for t in d if t in allowed) for d in docs]
        # The production tf-idf: document-frequency bounds, vocabulary cap and sublinear
        # term frequency as in config/models/classical.yaml, applied to each tokeniser's
        # own token stream.
        tf_cfg = _production_classical()["tfidf"]
        vec = TfidfVectorizer(
            lowercase=False, token_pattern=r"\S+",
            max_df=float(tf_cfg.get("max_df", 0.95)), min_df=int(tf_cfg.get("min_df", 3)),
            max_features=int(tf_cfg.get("max_features", 3000)),
            sublinear_tf=bool(tf_cfg.get("sublinear_tf", True)),
        )
        tfidf = vec.fit_transform(joined)
        feature_names = vec.get_feature_names_out()
        # Raw counts over the identical vocabulary, for LDA (see _fit_classical).
        from sklearn.feature_extraction.text import CountVectorizer
        counts = CountVectorizer(vocabulary=vec.vocabulary_, lowercase=False,
                                 token_pattern=r"\S+").fit_transform(joined)
        log.info("  TF-IDF: %s (sparsity %.1f%%)", tfidf.shape,
                 100 * (1 - tfidf.nnz / (tfidf.shape[0] * tfidf.shape[1])))

        # Fit each method (multiple seeds for LDA only; NMF with init="nndsvd"
        # and LSA TruncatedSVD are both deterministic — different seeds
        # produce bit-identical output, confirmed by std=0 in prior runs).
        for method in ("lda", "nmf", "lsa"):
            n_topics = N_TOPICS_PER_METHOD[method]
            n_seeds = len(SEEDS) if method == "lda" else 1
            cv_runs, npmi_runs, umass_runs, div_runs, time_runs = [], [], [], [], []
            for seed in (SEEDS[:n_seeds]):
                try:
                    top_words, dt = _fit_classical(method, tfidf, feature_names,
                                                   n_topics, seed, count_matrix=counts)
                    coh = _coherence_set(top_words, docs, dictionary)
                    cv_runs.append(coh["c_v"])
                    npmi_runs.append(coh["c_npmi"])
                    umass_runs.append(coh["u_mass"])
                    div_runs.append(_topic_diversity(top_words))
                    time_runs.append(dt)
                except Exception as exc:
                    log.warning("  [%s seed=%d] fit failed: %s", method, seed, exc)
            if not cv_runs:
                results.append(TokenizerResult(
                    tokenizer=tok_name, method=method.upper(),
                    n_topics=n_topics, n_vocab=len(dictionary), n_features=int(tfidf.shape[1]),
                    n_seeds=n_seeds, notes="all seeds failed"))
                continue

            r = TokenizerResult(
                tokenizer=tok_name, method=method.upper(),
                n_topics=n_topics, n_vocab=len(dictionary),
                coherence_c_v_mean=round(float(np.nanmean(cv_runs)), 4),
                coherence_c_v_std=(round(float(np.nanstd(cv_runs)), 4)
                                   if n_seeds > 1 else 0.0),
                coherence_c_npmi_mean=round(float(np.nanmean(npmi_runs)), 4),
                coherence_u_mass_mean=round(float(np.nanmean(umass_runs)), 4),
                topic_diversity_mean=round(float(np.nanmean(div_runs)), 4),
                fit_seconds_mean=round(float(np.mean(time_runs)), 2),
                n_seeds=n_seeds,
            )
            log.info("  [%s] %d topics, c_v=%.3f±%.3f, div=%.3f, fit=%.1fs",
                     method.upper(), n_topics, r.coherence_c_v_mean,
                     r.coherence_c_v_std, r.topic_diversity_mean,
                     r.fit_seconds_mean)
            results.append(r)

    # ---- Reports ----------------------------------------------------------
    out_dir = project_root / "data" / "benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([asdict(r) for r in results])
    df = df.sort_values(["method", "coherence_c_v_mean"],
                        ascending=[True, False]).reset_index(drop=True)

    df.to_csv(out_dir / "benchmark_tokenizers.csv", index=False)

    # Markdown
    md = [
        f"# Tokenizer ablation for classical methods — {dataset.upper()}",
        "",
        f"**Generated:** `{time.strftime('%Y-%m-%d %H:%M:%S')}`  ",
        f"**Pipelines tested:** {len(set(r.tokenizer for r in results))}  ",
        f"**Algorithms:** LDA, NMF, LSA  ",
        f"**Stability seeds:** {len(SEEDS)} (LDA + NMF only; LSA is deterministic)  ",
        f"**Coherence top-N:** {TOPN}",
        "",
        "## Method",
        "",
        "All tokenizer pipelines share the same downstream: project stopwords, "
        "gensim Phrases bigram detection, then the production tf-idf (document-frequency "
        "bounds, vocabulary cap and sublinear tf of config/models/classical.yaml) and the "
        "production model settings (LDA on counts; NMF nndsvda/mu; randomised SVD), at the "
        "production topic count. Coherence is computed against each tokenizer's own reference "
        "corpus — **absolute c_v values are not directly comparable across tokenizers**, but "
        "within-tokenizer ranking (LDA vs NMF vs LSA) is fair, and the production tokeniser's "
        "row is the production coherence.",
        "",
        "## Per-algorithm tokenizer ranking",
        "",
    ]
    for method in ("LDA", "NMF", "LSA"):
        sub = df[df["method"] == method].copy()
        if sub.empty:
            continue
        md.append(f"### {method}")
        md.append("")
        cols = ["tokenizer", "n_vocab", "n_features", "coherence_c_v_mean",
                "coherence_c_v_std", "coherence_c_npmi_mean",
                "coherence_u_mass_mean", "topic_diversity_mean",
                "fit_seconds_mean"]
        rows = ["| " + " | ".join(cols) + " |",
                "|" + "|".join("---" for _ in cols) + "|"]
        for _, r in sub.iterrows():
            cells = []
            for c in cols:
                v = r[c]
                if isinstance(v, float):
                    cells.append("nan" if pd.isna(v)
                                 else f"{v:.4f}".rstrip("0").rstrip("."))
                else:
                    cells.append("" if v is None else str(v))
            rows.append("| " + " | ".join(cells) + " |")
        md.append("\n".join(rows))
        md.append("")

    md.append("## Full table (raw)")
    md.append("")
    cols = list(df.columns)
    rows = ["| " + " | ".join(cols) + " |",
            "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append("nan" if pd.isna(v) else f"{v:.4f}".rstrip("0").rstrip("."))
            else:
                cells.append("" if v is None else str(v))
        rows.append("| " + " | ".join(cells) + " |")
    md.append("\n".join(rows))

    (out_dir / "benchmark_tokenizers.md").write_text("\n".join(md))

    # Plotly grouped bar chart: tokenizer (x) × method (color), y = c_v mean
    try:
        import plotly.express as px
        plot_df = df.dropna(subset=["coherence_c_v_mean"]).copy()
        fig = px.bar(
            plot_df, x="tokenizer", y="coherence_c_v_mean", color="method",
            barmode="group", error_y="coherence_c_v_std",
            hover_data=["n_vocab", "coherence_c_npmi_mean",
                        "topic_diversity_mean", "fit_seconds_mean"],
            title=f"Tokenizer ablation — {dataset.upper()}<br>"
                  "<sub>c_v coherence (mean ± std over seeds); higher = better."
                  "  Error bars = std across 3 seeds (LDA/NMF). "
                  "Cross-tokenizer comparison is suggestive only — coherence "
                  "uses each tokenizer's own reference corpus.</sub>",
            template="plotly_white",
        )
        fig.write_html(str(out_dir / "benchmark_tokenizers.html"))
    except ImportError:
        log.warning("plotly not installed — skipping HTML chart")

    log.info("Saved benchmark_tokenizers.{csv,md,html} in %s",
             out_dir.relative_to(project_root))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=sorted(DATASET_PRESETS.keys()), required=True,
    )
    args = parser.parse_args()
    main(args.dataset)
