# Scripts

Studies and checks built on the package, beyond the `litsynth` command. Each
script documents its method, inputs and outputs in its module docstring;
`python scripts/<group>/<script>.py --help` lists the options; about half take
`--dataset flow|wilden`.

| Group | Script | Purpose |
|---|---|---|
| **curation** | `curate_csikszentmihalyi.py` | Build the `flow` corpus from the Scopus export (rules: `config/curation/flow.yaml`) |
| | `curate_wilden.py` | Build the `wilden` corpus (rules: `config/curation/wilden.yaml`) |
| | `build_ranked_wilden_csv.py` | Write the Wilden corpus as a citation-ranked table |
| | `export_wos_txt_to_xlsx.py` | Convert Web of Science plain-text exports to one spreadsheet |
| **preprocessing** | `build_stopwords.py` | Generate a study's stop list (union of the sklearn, spaCy and gensim lists plus the corpus-specific additions) |
| **analysis** | `compare_runs.py` | Compare two runs: corpus, BERTopic agreement (AMI/ARI), communities, NMF |
| | `method_agreement.py` | Pairwise agreement of all methods within one run (`method_agreement.{csv,md}`) |
| | `connectivity_normalise.py` | Connectivity table in the form of Wilden et al., Appendix A5 |
| **replication** | `wilden_source_decision.py` | Compare the candidate exports for the Wilden corpus |
| | `compare_wilden_sources.py` | Describe the Scopus export used for the replication |
| | `compare_wilden_to_published.py` | Compare the rebuilt corpus with the published one (Appendix A3) |
| | `compare_wilden_text.py` | Compare the text-mining results with the published themes |
| | `wilden_keyword_frequencies.py` | Reproduce the keyword-frequency figures of the reference study |
| **tuning** | `tune_bertopic_seedaware.py` | BERTopic grid search scored over several seeds (the method behind the final settings) |
| | `tune_bertopic.py` | Single-seed BERTopic grid search (earlier method) |
| | `tune_cooccurrence.py` | Grid search of the co-occurrence floors and resolution |
| **robustness** | `bertopic_stability_sweep.py` | BERTopic over many seeds on fixed embeddings (`<run>/bertopic_stability/`) |
| | `bertopic_embedding_stability.py` | Whether BERTopic is reproducible from the raw text or only from fixed embeddings |
| | `classical_stability.py` | Seed stability of NMF, LDA and LSA |
| **benchmarks** | `benchmark_methods.py` | Topic-model and embedding benchmark (BERTopic with six encoders, NMF, LDA, LSA, Top2Vec, CTM; 30 seeds) |
| | `benchmark_tokenizers.py` | Tokeniser × classical-model ablation |
| | `run_bertopic_variant.py`, `run_cooccurrence_variant.py`, `run_nmf_gensim_simple.py` | Single variants written next to a run, for side-by-side comparison |
| | `_scispacy_tokenize.py` | Helper for the tokeniser benchmark, run inside the separate scispaCy environment (`requirements/lock-scispacy.txt`) |
| **review** | `check_stage.py` | Check whether a methods-review stage meets its gate (`docs/methods-review/README.md`) |
| **figures** | `report_figures_ch8.py`, `plot_curation_funnel.py` | Static figures of the project report |
| | `cooccurrence_tables.py` | Community tables of a run |
| | `regenerate_bertopic_plots.py`, `regenerate_classical_plots.py`, `rerender_cooccurrence_viz.py` | Redraw a run's figures without refitting |
| | `supervisor_relabel_barchart.py` | BERTopic bar chart with hand-written topic labels |

Outputs go to `data/benchmark/`, `data/tuning/`, `data/curation/<study>/` or
next to the run they analyse; the docstrings say which.
