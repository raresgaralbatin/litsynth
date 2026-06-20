# Setup — Corpus Q&A tool

A single-question RAG over the Csikszentmihalyi flow-theory corpus (1,860
papers). Three ways to use it: command line, Jupyter widget, or
browser-based Streamlit page. All three share the same retriever and
synthesizer — pick whichever surface you prefer.

The retrieval layer (BM25 + SPECTER + Reciprocal Rank Fusion) runs
fully offline. The LLM synthesis layer is optional (Anthropic Claude
via `ANTHROPIC_API_KEY`); without it, you still get the ranked list of
retrieved papers via a templated mock answer.

---

## 1. Install (5 minutes)

```bash
git clone <repo-url>
cd computational-research-synthesis

# Create a Python 3.12 virtualenv (anything that satisfies pyproject's
# Python constraint works — uv, venv, conda, mamba, etc.)
python3.12 -m venv .venv312
source .venv312/bin/activate

# Install with the surfaces you want (cli + rag are the ones the
# supervisor-facing tool actually uses):
pip install -e ".[nlp,topic,llm,rag,cli,widget,viz]"

# Download the spaCy academic model (required by the cooccurrence
# pipeline; not needed if you only run RAG / Q&A on existing outputs)
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_lg-0.5.4.tar.gz
```

> **⚠️ Important — make sure the venv stays active.** All three surfaces
> below assume `.venv312` is on `PATH` (i.e. you ran
> `source .venv312/bin/activate` first). If you have Anaconda's Python on
> `PATH` instead, `streamlit run` will load Anaconda's site-packages and
> fail with `ModuleNotFoundError: No module named 'rank_bm25'`. The
> Streamlit page now detects this and shows a fix-it-yourself banner
> instead of a stack trace.

## 2. Pick a mode

The tool defaults to **mock synthesis** — zero cost, no API key needed.
You still see the 10 most-relevant retrieved papers per question.

To enable real Claude synthesis (cited paragraph-length answers, ~$0.02
per question), set the API key:

```bash
# Option A: per-shell session
export ANTHROPIC_API_KEY=sk-ant-…

# Option B: project-local .env (auto-loaded by the LLM provider layer)
cp .env.example .env
# then edit .env and set ANTHROPIC_API_KEY=sk-ant-…
```

---

## 3. The three surfaces

### A. Command line

```bash
# Default — mock answer + 10 retrieved papers
python -m src.cli ask "How is flow used in virtual reality and gaming?" --year 2020-

# Real synthesis (requires ANTHROPIC_API_KEY in env or .env)
python -m src.cli ask "How is flow used in virtual reality and gaming?" --year 2020- --llm

# Filter by BERTopic topic id
python -m src.cli ask "What drives flow in education?" --topic 5

# JSON output for downstream tools
python -m src.cli ask "…" --json > answer.json
```

`--help` shows every flag. Recent answers are logged to
`data/outputs/<run_id>/rag_log/` for review.

### B. Jupyter widget

```bash
jupyter notebook notebooks/06_rag_examples.ipynb
```

Run the cells; each one asks a different example question.

To use the widget interactively in any notebook:

```python
from src.rag.widget import RagWidget
RagWidget()
```

The widget shows a dropdown of available runs, year-range slider,
BERTopic topic filter, question box, and a live results pane.
**Mock-mode banner appears at the top whenever ANTHROPIC_API_KEY is
unset** — set the key (above) for real synthesis.

### C. Streamlit Q&A page

```bash
streamlit run src/dashboard/app.py
```

Opens `http://localhost:8501/` in your browser. Single page: pick a
run, set year/topic filters, type a question, click. Same retriever
and synthesizer as the other two surfaces.

To enable real synthesis from the Streamlit page, set the env var
before launching:
```bash
RAG_USE_LLM=1 streamlit run src/dashboard/app.py
```

---

## 4. Verifying the install

```bash
# Run the full test suite — should report ~257 passed, 2 skipped
pytest -q

# Smoke-test the CLI
python -m src.cli ask "What is flow theory?" --no-save | head -20
```

If the CLI smoke test returns 10 retrieved papers, the retrieval
layer is working. If you also see real synthesized text instead of a
`[MOCK SYNTHESIS]` banner, the LLM layer is connected.

---

## 5. Updating the corpus

The current outputs are computed from
`data/raw/csikszentmihalyi_source_enhanced/csikszentmihalyi_curated.csv`
(supervisor-approved curation: FT50 ∪ ABS≥3 ∪ VHB-Marketing≥B ∪
Scopus-Q1-Marketing journals, 1,860 papers).

To swap in a different curated CSV (same Scopus column schema):

```bash
# Drop the new CSV at data/raw/<your_dataset>/<your_name>.csv
# Then refresh the pipeline:
python scripts/run_pipeline.py --data data/raw/<your_dataset>/<your_name>.csv \
                                --config config/sources/scopus.yaml
```

The pipeline computes a new `run_id`, writes outputs under
`data/outputs/<new_run_id>/`, and the CLI / widget / Streamlit page
auto-discover it.

---

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run from project root; or do `pip install -e .` |
| `ImportError: en_core_sci_lg` | Install the spaCy model (step 1, last `pip install`) |
| CLI returns mock answers despite `ANTHROPIC_API_KEY` set | Pass `--llm`. Or check the key with: `python -c "import os; print(bool(os.environ.get('ANTHROPIC_API_KEY')))"` |
| `streamlit: command not found` | Activate the venv (`source .venv/bin/activate`) or use `python -m streamlit run src/dashboard/app.py` |
| Widget not rendering in Jupyter | `pip install ipywidgets` and restart the kernel |
| Different results than the supervisor-approved K=23 partition | The canonical archive is at `archive/bertopic_k23/`. Current pipeline runs produce comparable but not byte-identical output — see `archive/bertopic_k23/PROVENANCE.md` for the BERTopic non-determinism story |

---

## 7. What's preserved on disk

- `archive/bertopic_k23/` — the supervisor-approved K=23 BERTopic
  partition (with SHA-256 pinning in PROVENANCE.md). Never modified by
  the pipeline.
- `data/outputs/4c3f7a8047df/` — pre-stopword-expansion outputs
  (original list, 47 entries).
- `data/outputs/2f93cbb3dc6e/` — post-stopword-expansion outputs
  (comprehensive English list, 403 entries; BERTopic gives same K=23
  with AMI 0.99 against the archive).

The current default run (auto-selected by all three surfaces) is the
most recent one with full BERTopic outputs on disk.
