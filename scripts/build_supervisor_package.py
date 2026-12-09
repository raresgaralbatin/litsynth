"""Assemble the files behind the report into one folder for the supervisor.

Layout: the steps both halves of the report share (01_retrieval, 02_curation, 03_corpus) at the
top level, the text-mining half under text_analysis/ (report sources, configuration,
preprocessing, one folder per corpus, code) and a bibliometric/ folder in which the citation
half adds its outputs in its own structure. Every table and figure of the text-mining chapters
is mapped to its file in text_analysis/README.md. Heavy binary artefacts (embeddings, Parquet
matrices, the saved BERTopic model) are left out; every number in the report can be re-read
from what is copied, and the run directories remain on disk for anything else.

Re-run this after any run changes (it starts from an empty folder each time):
    python scripts/build_supervisor_package.py --flow-run 65fb1dd7b268 --wilden-run f8c3cb7fbe18
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DEFAULT = PROJECT_ROOT / "deliverables" / "supervisor_package"


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                              capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001 — git absent is not an error for the package
        return "unknown"


def manifest(flow: str, wilden: str) -> list[tuple[str, str, str]]:
    """(destination folder, source path relative to the project, what the report uses it for).

    Layout: the steps both halves of the report share (retrieval, curation, corpus) sit at the
    top level; everything of the text-mining half sits under text_analysis/; the bibliometric
    half adds its outputs under bibliometric/ in its own structure."""
    F = f"data/outputs/{flow}"
    W = f"data/outputs/{wilden}"
    T = "text_analysis"
    common = [
        # ---------------------------------------------------------------- common: retrieval
        ("01_retrieval/flow", "data/raw/csikszentmihalyi_source_enhanced/Scopus_13.05.2026_Referenced Csikszentmihalyi.csv", "the Scopus export of works citing Csikszentmihalyi (1975), as retrieved (Section 4.1)"),
        ("01_retrieval/wilden", "data/raw/wilden_scopus_secondary_article", "the Scopus export of articles citing March (1991), as retrieved (Section 4.1.3)"),
        ("01_retrieval/wilden", "data/curation/wilden_source_decision.md", "why this export was used for the reference study's corpus"),
        # ---------------------------------------------------------------- common: curation
        ("02_curation/flow", "data/curation/curation_summary_v4.json", "curation counts (Section 4.2, Figure 4.1)"),
        ("02_curation/flow", "data/curation/dropped_papers_v4.csv", "every removed record with its reason (Section 4.2)"),
        ("02_curation/flow", "data/curation/no_abstract_recovery.csv", "manual abstract look-up, row by row (Section 4.2.3, Table 2)"),
        ("02_curation/flow", "data/curation/journal_allowlist.csv", "journal ranking allow-list (Section 4.2.2)"),
        ("02_curation/flow", "data/curation/scopus_marketing_q1.csv", "Scopus Q1 marketing journals, one of the four rankings"),
        ("02_curation/flow", "data/curation/vhb_marketing_2024.csv", "VHB marketing ranking, one of the four rankings"),
        ("02_curation/flow", "data/curation/csikszentmihalyi_work_titles.txt", "focal-work titles used by the citation check (Section 4.2.1)"),
        ("02_curation/wilden", "data/curation/wilden_curation_summary.json", "cleaning counts of the reference study's corpus"),
        ("02_curation/wilden", "data/curation/wilden_dropped.csv", "removed records of the reference study's corpus"),
        # ---------------------------------------------------------------- common: corpus
        ("03_corpus/flow", f"{F}/csikszentmihalyi_curated_v4_with_ids.csv", "the analysed flow corpus, with paper ids (Section 4.3)"),
        ("03_corpus/flow", f"{F}/papers_index.csv", "paper id → title, authors, year"),
        ("03_corpus/wilden", f"{W}/wilden_scopus_curated_with_ids.csv", "the analysed reference-study corpus, with paper ids (Section 4.1.3)"),
        ("03_corpus/wilden", f"{W}/papers_index.csv", "paper id → title, authors, year"),
        ("03_corpus/wilden", "data/curation/wilden_appendix_a3.csv", "the study's Appendix A3 publications, transcribed, with cluster labels"),
        ("03_corpus/wilden", "data/curation/wilden_vs_published.md", "comparison with the published corpus (Chapter 4, Table 1)"),
    ]
    text = [
        # ---------------------------------------------------------------- report text
        ("00_report_sources", "docs/report/04_data_and_preprocessing.md", "Chapter 4 source text"),
        ("00_report_sources", "docs/report/05_shared_analytical_layer.md", "Chapter 5 source text"),
        ("00_report_sources", "docs/report/08_text_mining.md", "Chapter 8 source text"),
        ("00_report_sources", "docs/report/09_comparison_text_mining.md", "Chapter 9, Section 9.2 source text"),
        ("00_report_sources", "docs/report/REFERENCES.md", "reference list with verification notes"),
        ("00_report_sources", "docs/report/ch4_tables.docx", "Chapter 4 tables in the report format"),
        ("00_report_sources", "docs/report/ch8_tables.docx", "Chapter 8 tables in the report format"),
        ("00_report_sources", "docs/report/ch9_tables.docx", "Chapter 9 tables in the report format"),
        ("00_report_sources/figures_ch4", "docs/report/figures/fig_4_1_corpus_funnel_v4.png", "Chapter 4, Figure 1"),
        ("00_report_sources/figures_ch8", "docs/report/figures/ch8", "Chapter 8, Figures 1–6 and A1 (PNG and SVG)"),
        ("00_report_sources/figures_ch9", "docs/report/figures/ch9", "Chapter 9, Figures 1–2"),
        # ---------------------------------------------------------------- configuration
        ("01_configuration", "config/base.yaml", "flow corpus: paths, preprocessing, reproducibility"),
        ("01_configuration", "config/wilden_scopus.yaml", "Wilden corpus: paths and per-corpus files"),
        ("01_configuration/models_flow", "config/models", "flow corpus model settings (Chapter 8 Tables 1, 4, 6)"),
        ("01_configuration/models_wilden", "config/models_wilden", "Wilden corpus model settings (Section 4.6)"),
        ("01_configuration", "config/diachronic.yaml", "concept-drift terms and windows (Section 8.7.1)"),
        ("01_configuration", "config/temporal.yaml", "dynamic-topic windows (Section 8.7.1)"),
        ("01_configuration/stop_lists", "src/preprocessing/stopwords.txt", "global stop list, flow corpus (Section 4.5.3)"),
        ("01_configuration/stop_lists", "src/preprocessing/stopwords_keep.txt", "keep-list, flow corpus"),
        ("01_configuration/stop_lists", "src/preprocessing/concept_stoplist.txt", "concept list, flow corpus"),
        ("01_configuration/stop_lists", "src/preprocessing/stopwords_wilden.txt", "global stop list, Wilden corpus"),
        ("01_configuration/stop_lists", "src/preprocessing/stopwords_keep_wilden.txt", "keep-list, Wilden corpus"),
        ("01_configuration/stop_lists", "src/preprocessing/concept_stoplist_wilden.txt", "concept list, Wilden corpus"),
        ("01_configuration/run_flow", f"{F}/run_summary.json", "flow run identity (Section 4.6)"),
        ("01_configuration/run_wilden", f"{W}/run_summary.json", "Wilden run identity (Section 4.6)"),
        # ---------------------------------------------------------------- Chapter 4
        ("02_preprocessing", "data/benchmark/benchmark_tokenizers.md", "tokeniser comparison (Chapter 4, Table 4)"),
        ("02_preprocessing", "data/benchmark/benchmark_tokenizers.csv", "tokeniser comparison, raw"),
        # ---------------------------------------------------------------- Chapter 8 (flow run)
        ("03_flow_corpus/cooccurrence", f"{F}/cooccurrence/community_table.md", "communities (Chapter 8, Table 2)"),
        ("03_flow_corpus/cooccurrence", f"{F}/cooccurrence/community_table.csv", "communities, raw"),
        ("03_flow_corpus/cooccurrence", f"{F}/cooccurrence/community_membership.csv", "concept → community"),
        ("03_flow_corpus/cooccurrence", f"{F}/cooccurrence/community_summary.json", "community statistics incl. cohesion q_c"),
        ("03_flow_corpus/cooccurrence", f"{F}/cooccurrence/stability_summary.json", "21-seed stability (Section 8.2.4)"),
        ("03_flow_corpus/cooccurrence", f"{F}/cooccurrence/leiden_comparison.json", "Louvain comparison (Section 8.2.4)"),
        ("03_flow_corpus/cooccurrence", f"{F}/cooccurrence/concept_network.html", "interactive network (Figure 1)"),
        ("03_flow_corpus/cooccurrence", f"{F}/cooccurrence/concept_network.gexf", "network for Gephi"),
        ("03_flow_corpus/cooccurrence", f"{F}/cooccurrence/concept_neighbours.csv", "paradigmatic neighbours (Section 8.2.4)"),
        ("03_flow_corpus/cooccurrence", f"{F}/cooccurrence/connectivity_table_normalised.md", "connectivity per year, study's normalised form (Section 8.7.2)"),
        ("03_flow_corpus/cooccurrence", f"{F}/cooccurrence/connectivity_table_normalised.csv", "connectivity per year, raw"),
        ("03_flow_corpus/cooccurrence", f"{F}/cooccurrence/papers.csv", "paper → community by plurality (Section 8.2.2)"),
        ("03_flow_corpus/cooccurrence", "data/tuning/cooccurrence_tuning_0db38048f9aa.md", "sensitivity grid, 80 cells (Chapter 8, Table 3; co-occurrence identical to the final run)"),
        ("03_flow_corpus/cooccurrence", "data/tuning/cooccurrence_tuning_0db38048f9aa.csv", "sensitivity grid, raw"),
        ("03_flow_corpus/classical", f"{F}/classical/coherence_grid_nmf.csv", "coherence grid NMF (Figure 2)"),
        ("03_flow_corpus/classical", f"{F}/classical/coherence_grid_lda.csv", "coherence grid LDA (Figure 2)"),
        ("03_flow_corpus/classical", f"{F}/classical/coherence_grid_lsa.csv", "coherence grid LSA (Figure 2)"),
        ("03_flow_corpus/classical", f"{F}/classical/coherence_grid.html", "coherence grid, interactive"),
        ("03_flow_corpus/classical", f"{F}/classical/nmf_topic_words.json", "NMF topics (Table 5)"),
        ("03_flow_corpus/classical", f"{F}/classical/lda_topic_words.json", "LDA topics (Section 8.4.3)"),
        ("03_flow_corpus/classical", f"{F}/classical/lsa_topic_words.json", "LSA components"),
        ("03_flow_corpus/classical", f"{F}/classical/nmf_papers.csv", "paper → NMF topic"),
        ("03_flow_corpus/classical", f"{F}/classical/lda_papers.csv", "paper → LDA topic"),
        ("03_flow_corpus/classical", f"{F}/classical/lsa_papers.csv", "paper → LSA component"),
        ("03_flow_corpus/bertopic", f"{F}/bertopic/topic_info.csv", "topic sizes (Table 8)"),
        ("03_flow_corpus/bertopic", f"{F}/bertopic/topic_keywords.json", "topic keywords and labels (Table 8)"),
        ("03_flow_corpus/bertopic", f"{F}/bertopic/papers.csv", "paper → topic"),
        ("03_flow_corpus/bertopic", f"{F}/bertopic/run_metadata.json", "configuration as run (Table 6)"),
        ("03_flow_corpus/bertopic", f"{F}/bertopic/topic_scatter.html", "interactive map (Figure 3)"),
        ("03_flow_corpus/bertopic", f"{F}/bertopic/topic_barchart.html", "topic-size bar chart"),
        ("03_flow_corpus/bertopic", f"{F}/bertopic/intertopic_distance.html", "inter-topic distance map"),
        ("03_flow_corpus/bertopic_stability", f"{F}/bertopic_stability/summary.md", "seed sweep (Table 7)"),
        ("03_flow_corpus/bertopic_stability", f"{F}/bertopic_stability/sweep_summary.csv", "seed sweep, per cell"),
        ("03_flow_corpus/bertopic_stability", f"{F}/bertopic_stability/sweep_runs.csv", "seed sweep, per fit"),
        ("03_flow_corpus/bertopic_stability", f"{F}/bertopic_stability/pairwise_ami.csv", "seed sweep, pairwise agreement"),
        ("03_flow_corpus/bertopic_stability", "data/tuning/bertopic_seedaware_0db38048f9aa.md", "seed-aware grid search that chose the setting (Section 8.5.3)"),
        ("03_flow_corpus/bertopic_stability", "data/tuning/bertopic_seedaware_0db38048f9aa.csv", "seed-aware grid search, raw"),
        ("03_flow_corpus/benchmark", "data/benchmark/benchmark_methods.md", "encoders, shared configuration (Table 9)"),
        ("03_flow_corpus/benchmark", "data/benchmark/benchmark_methods.csv", "encoders, shared configuration, raw"),
        ("03_flow_corpus/benchmark", "data/benchmark/benchmark_methods_tuned.md", "encoders, tuned per encoder (Table 9)"),
        ("03_flow_corpus/benchmark", "data/benchmark/benchmark_methods_tuned.csv", "encoders, tuned, raw"),
        ("03_flow_corpus/benchmark", "data/benchmark/benchmark_methods_t2v_ctm.md", "Top2Vec and CTM (Section 8.6.3)"),
        ("03_flow_corpus/benchmark", "data/benchmark/benchmark_methods_t2v_ctm.csv", "Top2Vec and CTM, raw"),
        ("03_flow_corpus/comparison", f"{F}/method_agreement.md", "agreement and cross-tabulations (Tables 11, 12)"),
        ("03_flow_corpus/comparison", f"{F}/method_agreement.csv", "agreement, raw"),
        ("03_flow_corpus/comparison", f"{F}/all_methods_papers.csv", "every paper with its assignment under every method"),
        ("03_flow_corpus/comparison", f"{F}/all_methods_papers.xlsx", "the same, as a workbook"),
        ("03_flow_corpus/temporal", f"{F}/diachronic/drift_summary.csv", "concept drift cosines (Table 14)"),
        ("03_flow_corpus/temporal", f"{F}/diachronic/neighbors_by_year.csv", "PPMI neighbours per term and window (Figure 6, A1)"),
        ("03_flow_corpus/temporal", f"{F}/diachronic/manifest.json", "drift windows as run"),
        ("03_flow_corpus/temporal", f"{F}/temporal/dynamic_bertopic/topics_over_time.csv", "topics per window (Figure 5)"),
        ("03_flow_corpus/temporal", f"{F}/temporal/dynamic_bertopic/manifest.json", "dynamic-topic windows as run"),
        ("03_flow_corpus/temporal/interactive", f"{F}/diachronic/viz", "interactive neighbourhood constellations per term"),
        # ---------------------------------------------------------------- Chapter 9 (Wilden run)
        ("04_wilden_corpus/comparison_with_the_study", f"{W}/wilden_comparison", "every table and figure of Section 9.2, with the recovered Appendix A3 papers"),
        ("04_wilden_corpus/cooccurrence", f"{W}/cooccurrence/community_table.md", "communities"),
        ("04_wilden_corpus/cooccurrence", f"{W}/cooccurrence/community_membership.csv", "concept → community"),
        ("04_wilden_corpus/cooccurrence", f"{W}/cooccurrence/stability_summary.json", "21-seed stability"),
        ("04_wilden_corpus/cooccurrence", f"{W}/cooccurrence/concept_network.html", "interactive network"),
        ("04_wilden_corpus/cooccurrence", f"{W}/cooccurrence/connectivity_table_normalised.md", "connectivity per year, study's normalised form"),
        ("04_wilden_corpus/cooccurrence", f"{W}/cooccurrence/papers.csv", "paper → community"),
        ("04_wilden_corpus/classical", f"{W}/classical/nmf_topic_words.json", "NMF topics"),
        ("04_wilden_corpus/classical", f"{W}/classical/lda_topic_words.json", "LDA topics"),
        ("04_wilden_corpus/classical", f"{W}/classical/lsa_topic_words.json", "LSA components"),
        ("04_wilden_corpus/classical", f"{W}/classical/coherence_grid_nmf.csv", "coherence grid NMF"),
        ("04_wilden_corpus/classical", f"{W}/classical/coherence_grid_lda.csv", "coherence grid LDA"),
        ("04_wilden_corpus/classical", f"{W}/classical/coherence_grid_lsa.csv", "coherence grid LSA"),
        ("04_wilden_corpus/bertopic", f"{W}/bertopic/topic_info.csv", "topic sizes"),
        ("04_wilden_corpus/bertopic", f"{W}/bertopic/topic_keywords.json", "topic keywords and labels"),
        ("04_wilden_corpus/bertopic", f"{W}/bertopic/papers.csv", "paper → topic"),
        ("04_wilden_corpus/bertopic", f"{W}/bertopic/run_metadata.json", "configuration as run"),
        ("04_wilden_corpus/bertopic", f"{W}/bertopic/topic_scatter.html", "interactive map"),
        ("04_wilden_corpus/bertopic", f"{W}/bertopic_stability/summary.md", "seed sweep (Section 4.6)"),
        ("04_wilden_corpus/bertopic", "data/tuning/bertopic_seedaware_5e16a7b09676.md", "seed-aware grid search on this corpus that chose the setting"),
        ("04_wilden_corpus/comparison", f"{W}/method_agreement.md", "agreement between the methods on this corpus"),
        ("04_wilden_corpus/comparison", f"{W}/all_methods_papers.csv", "every paper with its assignment under every method"),
        ("04_wilden_corpus/comparison", f"{W}/all_methods_papers.xlsx", "the same, as a workbook"),
        ("04_wilden_corpus/temporal", f"{W}/diachronic/drift_summary.csv", "concept drift cosines (Section 9.2.3)"),
        ("04_wilden_corpus/temporal", f"{W}/diachronic/neighbors_by_year.csv", "PPMI neighbours per term and period (Figure 2)"),
        ("04_wilden_corpus/temporal", f"{W}/temporal/dynamic_bertopic/topics_over_time.csv", "topics per period"),
    ]
    return common + [(f"{T}/{d}", src, purpose) for d, src, purpose in text]


SCRIPTS = [
    ("scripts/run_pipeline.py", "the pipeline (Chapters 4 and 8)"),
    ("scripts/curate_csikszentmihalyi.py", "flow corpus curation (Section 4.2)"),
    ("scripts/build_stopwords.py", "generates the global stop lists (Section 4.5.3)"),
    ("scripts/benchmark_tokenizers.py", "tokeniser comparison (Section 4.5.2)"),
    ("scripts/tune_cooccurrence.py", "co-occurrence sensitivity grid (Section 8.2.5)"),
    ("scripts/tune_bertopic_seedaware.py", "seed-aware BERTopic grid search (Section 8.5.3)"),
    ("scripts/bertopic_stability_sweep.py", "BERTopic seed sweep (Section 8.5.3)"),
    ("scripts/benchmark_methods.py", "encoder and architecture benchmark (Sections 8.5.6, 8.6.3)"),
    ("scripts/method_agreement.py", "agreement between methods (Section 8.6.2)"),
    ("scripts/run_diachronic.py", "concept drift (Section 8.7.4)"),
    ("scripts/run_temporal.py", "dynamic topics (Section 8.7.3)"),
    ("scripts/connectivity_normalise.py", "connectivity in the study's form (Section 8.7.2)"),
    ("scripts/compare_wilden_to_published.py", "corpus comparison with the study (Chapter 4, Table 1)"),
    ("scripts/compare_wilden_text.py", "text-mining comparison with the study (Section 9.2)"),
    ("scripts/report_figures_ch8.py", "Chapter 8 figures"),
    ("scripts/md_tables_to_docx.py", "Word tables in the report format"),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flow-run", default="65fb1dd7b268")
    ap.add_argument("--wilden-run", default=None, help="default: data/outputs/wilden_percorpus_run_id.txt")
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = ap.parse_args()
    wilden = args.wilden_run or (PROJECT_ROOT / "data" / "outputs" / "wilden_percorpus_run_id.txt").read_text().strip()

    out = args.out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    copied, missing, total = [], [], 0
    for dest, src, purpose in manifest(args.flow_run, wilden):
        s = PROJECT_ROOT / src
        d = out / dest
        d.mkdir(parents=True, exist_ok=True)
        if not s.exists():
            missing.append((src, purpose)); continue
        if s.is_dir():
            for f in sorted(s.iterdir()):
                if f.is_file() and f.suffix not in {".npy", ".parquet", ".pkl"}:
                    shutil.copy2(f, d / f.name); total += f.stat().st_size
            copied.append((dest, s.name + "/", purpose))
        else:
            shutil.copy2(s, d / s.name); total += s.stat().st_size
            copied.append((dest, s.name, purpose))
    (out / "text_analysis" / "05_code").mkdir(parents=True, exist_ok=True)
    for src, purpose in SCRIPTS:
        s = PROJECT_ROOT / src
        if s.exists():
            shutil.copy2(s, out / "text_analysis" / "05_code" / s.name); copied.append(("text_analysis/05_code", s.name, purpose))
    for src in ("src", "config", "pyproject.toml"):
        pass  # the code itself is delivered as the repository; see README

    top = ["# Supervisor package", "",
           f"Assembled at commit `{git_commit()}` of the project repository by "
           "`scripts/build_supervisor_package.py`. The steps both halves of the report share sit at the "
           "top level; each half has its own folder.", "",
           "| Folder | Contents |", "|---|---|",
           "| `01_retrieval/` | the database exports as retrieved, one per corpus (Section 4.1) |",
           "| `02_curation/` | the curation record of each corpus: counts, removed records with reasons, the manual abstract look-up, the journal rankings (Section 4.2) |",
           "| `03_corpus/` | the two analysed corpora with paper ids, the paper index, the reference study's Appendix A3 list and the corpus comparison (Sections 4.1.3, 4.3) |",
           "| `bibliometric/` | the citation-analysis half (Chapters 6–7, 9.1) |",
           "| `text_analysis/` | the text-mining half (Chapters 4.5, 8, 9.2); its README maps every table and figure to a file |",
           "", "The two halves link through the paper id: it is the first column of the corpus files in "
           "`03_corpus/` and of every per-paper output on either side.", ""]
    (out / "README.md").write_text("\n".join(top), encoding="utf-8")
    (out / "bibliometric").mkdir(exist_ok=True)
    (out / "bibliometric" / "README.md").write_text(
        "# Bibliometric half\n\nOutputs of the citation-analysis half in their own structure. The corpora, "
        "the curation record and the Appendix A3 list they share with the text-mining half are in the "
        "top-level folders `01_retrieval/`, `02_curation/` and `03_corpus/`; papers are identified by the "
        "paper id in the first column of the corpus files.\n", encoding="utf-8")
    L = ["# Text-mining half — file index", "",
         f"Runs: flow corpus `{args.flow_run}` (Chapters 4 and 8), reference-study corpus `{wilden}` (Chapter 9). "
         "Every number in the text-mining chapters can be re-read from these files; the full run "
         "directories, cached corpora, embeddings and saved models stay in the repository's `data/` folder.", "",
         "| Folder | Contents |", "|---|---|",
         "| `00_report_sources/` | the chapter texts (Markdown), the tables in the report format (Word) and every figure |",
         "| `01_configuration/` | every configuration file and stop list that enters a run identifier, and the two run summaries |",
         "| `02_preprocessing/` | the tokeniser comparison (Section 4.5.2) |",
         "| `03_flow_corpus/` | co-occurrence, classical, BERTopic, benchmark, agreement and temporal outputs of the flow run (Chapter 8) |",
         "| `04_wilden_corpus/` | the same for the reference study's corpus and the comparison with the study (Section 9.2) |",
         "| `05_code/` | the scripts named in the report; the full code is the repository (`src/`, `config/`, `pyproject.toml`) |",
         "", "## File index", "", "| Folder | File | Used for |", "|---|---|---|"]
    L += [f"| `{d.removeprefix('text_analysis/')}` | `{f}` | {p} |" for d, f, p in copied if d.startswith("text_analysis")]
    L += ["", "## Common files (top level)", "", "| Folder | File | Used for |", "|---|---|---|"]
    L += [f"| `{d}` | `{f}` | {p} |" for d, f, p in copied if not d.startswith("text_analysis")]
    L += ["", "## How to read the paper-level tables", "",
          "`all_methods_papers.csv` (one per corpus) has one row per paper with its community, NMF, LDA, LSA "
          "and BERTopic assignment and the assignment strength; `papers_index.csv` in `03_corpus/` maps the "
          "paper id to title, authors and year, and the `_with_ids.csv` corpus files carry the same id in "
          "their first column, so any row of any output can be traced to the database record.", ""]
    if missing:
        L += ["## Not found at build time", ""] + [f"- `{s}` — {p}" for s, p in missing] + [""]
    (out / "text_analysis" / "README.md").write_text("\n".join(L), encoding="utf-8")
    print(f"{len(copied)} entries, {total / 1e6:.0f} MB → {out.relative_to(PROJECT_ROOT)}")
    for s, p in missing:
        print("  missing:", s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
