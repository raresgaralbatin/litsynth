# Win on auditability, not on reach

litsynth's best route to wide use is to own a position no existing tool holds: the **auditable field map**. A frozen corpus becomes text and citation structure in which every number carries an interval and every map element links to the papers behind it. Text and citation clusters are compared rather than merged, and every run writes its own methods section and reporting checklist. People reach it through a CLI and dashboard, AI agents through JSON and MCP. The gap is well documented: bibliometrix and VOSviewer keep only the best of several random clusterings, Leximancer's own manual calls its maps stochastic and "indicative", only 20–24% of top-cited bibliometric reviews report even a software version, and in a 2026 test two identical LLM screening runs disagreed on 8.3% of records. "Bigger than bibliometrix" is reachable in scope at v1.0 but not in reach: bibliometrix's ~440,000 annual CRAN downloads rest on a no-code app, a spin-off company and summer schools built over about eight years, while Python bibliometric libraries draw 140–280 downloads a month. v1.0 should therefore add an uncertainty layer, a report generator keyed to the GLOBAL and BIBLIO guidelines and to the Cochrane–Campbell–JBI–CEE statement on AI, an OpenAlex path with frozen inputs that makes runs publicly reproducible (Scopus terms forbid public sharing), paper-level provenance, a text-versus-citation crosswalk, exports, and JSON/MCP access. Focal-work reception analysis, LLM concept induction and construct networks wait for the methods paper and v2, behind gold-standard validation. The staged review needs one structural change: a new stage right after S3 that defines output contracts (manifest, uncertainty, provenance, JSON schemas, report fields), so that every method stage emits them instead of S12 retrofitting them. It also needs one immediate step: making the repository public, so that JOSS's six-month public-history rule is met at release. Deferring the low-value alternatives the programme critique already flagged pays for both, and the result is a v1.0 that is validated, auditable, open-reproducible and agent-readable, with release criteria that test each of those four properties.

*Reading key.* **[E]** marks a recommendation that rests directly on the cited evidence. **[J]** marks a judgement call that goes beyond it. **[E/J]** marks a judgement built on strong evidence. Facts about litsynth itself come from the repository and are cited by path. Claims that no tool does something come from the documentation the research notes reviewed, not from an exhaustive survey.

## No existing tool offers the auditable field map

The science-mapping market is large and concentrated. **VOSviewer's** software paper has **29,287** OpenAlex citations ([OpenAlex](https://api.openalex.org/works/doi:10.1007/s11192-009-0146-3)) and **bibliometrix's** has **24,120** ([OpenAlex](https://api.openalex.org/works/doi:10.1016/j.joi.2017.08.007)). bibliometrix overtook VOSviewer in annual citations in 2025 (6,051 against 5,905). It drew **439,435 CRAN downloads** in the twelve months to November 2026, although growth slowed from 46% (2024 to 2025) to about 14%, the mark of a maturing market ([cranlogs](https://cranlogs.r-pkg.org/downloads/total/2025-12-01:2026-11-30/bibliometrix)).

Both leaders hide the randomness of their own clustering. bibliometrix runs Louvain or Leiden ten times and keeps the highest-modularity partition. Its Leiden resolution is **hard-coded at 0.75**, and different functions use different defaults: Walktrap in `networkPlot`, Louvain in `thematicMap` ([networkPlot.R](https://github.com/massimoaria/bibliometrix/blob/master/R/networkPlot.R)). Its 5.6.0 release moved community detection onto normalised networks, so earlier results are no longer comparable ([NEWS](https://github.com/massimoaria/bibliometrix/blob/master/NEWS.md)). VOSviewer keeps the best of its random starts and tells users to "try out different values" of resolution, without saying how to report them. Its text mining is English-only and drops 40% of terms by a relevance score ([VOSviewer manual](https://www.vosviewer.com/documentation/Manual_VOSviewer_1.6.20.pdf)). CiteSpace is closed source and sold as time-limited licences from US$65, "use it at your own risk" ([CiteSpace](https://citespace.podia.com)).

Leximancer, the tool Track A replaces, is weaker than its reputation. Its own user guide says the map is produced stochastically, "should be considered as indicative", is "not a quantitative statement of fact", and should be re-run from scratch several times ([Leximancer User Guide 5.0](https://kangaroo-buffalo-xre9.squarespace.com/s/Leximancer-User-Guide-5.pdf)). It does no citation analysis, which is why Klarin's co-word guidelines name citation, co-citation and coupling analysis as VOSviewer's advantage over it ([Klarin 2024](https://onlinelibrary.wiley.com/doi/10.1111/ijcs.13031)). Compared with manual coding of 20 transcripts, it found 9 concepts to the analysts' 12 and missed emotive and contextual ones, though it took 21 hours instead of 73 ([Engstrom et al. 2022](https://doi.org/10.1177/16094069221118993)). Its methods paper drew **79 citations in 2025**, down from 120 in 2021 ([OpenAlex](https://api.openalex.org/works/doi:10.3758/bf03192778)), and the vendor now markets "No LLM's" rather than adding AI ([leximancer.com](https://www.leximancer.com/)).

A transparent, seeded, stability-tested concept map is therefore a checkable improvement on Leximancer. It is not the same algorithm, though: Leximancer learns thesaurus concepts from seed words within two-sentence blocks. The README's "open replacement for Leximancer" (`README.md`) should be claimed as **same purpose, different and documented method**, unless S4 implements Leximancer's blocks and connectivity [E].

Python competitors exist but have little reach. **pybibx** already offers BERTopic, main-path analysis, burst detection and LLM interpretation of plots, yet draws only **277 downloads a month** ([pybibx](https://github.com/Valdecy/pybibx); [pypistats](https://pypistats.org/packages/pybibx)). **litstudy**, which has a SoftwareX paper, draws 157 a month and has 59 citations ([pypistats](https://pypistats.org/packages/litstudy); [OpenAlex](https://api.openalex.org/works/doi:10.1016/j.softx.2022.101207)). Features alone do not bring users. bibliometrix's reach came from its no-code app ("No R knowledge required"), a university spin-off (K-Synth Srl) and recurring summer schools ([bibliometrix.org](https://www.bibliometrix.org/biblioshiny/)), and it passed 1,000 citations a year only in its fourth year ([OpenAlex](https://api.openalex.org/works/doi:10.1016/j.joi.2017.08.007)). "Bigger than bibliometrix" is therefore attainable in **scope and rigour** at v1.0, and in **reach** only through a multi-year ecosystem effort. A realistic first adoption target is to overtake Leximancer's falling citation rate within a few years of release [E/J].

AI assistants do a different job, and their weak points are exactly what a field map needs. Elicit, Consensus, Undermind and the deep-research modes retrieve and summarise papers. Open systems such as OpenScholar match human experts on citation accuracy in question answering ([OpenScholar](https://arxiv.org/abs/2411.14199)). None of the assistants surveyed computes coupling, co-citation, main paths or period-by-period theme tables over a frozen corpus the user supplies. Their documented weaknesses are recall, stability and bias. In a 1,131-record scoping review, no human or LLM workflow found every eligible record: the best reached 83.9% recall, and two identical GPT-5.4 runs disagreed on **8.3%** of records ([Figalová et al. 2026](https://arxiv.org/abs/2608.26885)). LLM reference generation strengthens the Matthew effect toward highly cited, recent work ([arXiv 2504.02767](https://arxiv.org/abs/2504.02767)). A search-engine summary of ReportBench (the full paper was not read) puts deep-research agents' recall of the references in expert-written surveys at about 3–4% ([ReportBench](https://arxiv.org/pdf/2508.15804)). The systematic-review platforms target the medical PRISMA pipeline instead; Cochrane's 2026 platform study picked two AI tools out of 48 submissions ([Cochrane](https://www.cochrane.org/about-us/news/cochrane-announces-selected-ai-tools-innovative-platform-study)). The defensible stance is to complement them: **the LLM proposes, computation verifies**. An agent retrieves papers through Asta, PubMed or Elicit, then calls litsynth for structure, uncertainty and provenance [E/J].

The strongest case against the whole project is that descriptive science mapping is losing value. Wagner et al. (2026) expect generative AI to make "descriptive reviews and bibliometric studies" obsolete ([Wagner et al. 2026](https://fs-ise.github.io/handbook/data/papers/WagnerPresterMousaviEtAl2026.pdf)). IJMR "shall not publish bibliometric articles that are simply based on a quantitative analysis", and the JMS editors warn about "software packages that privilege quantitative measures" ([Sánchez-Pérez et al. 2025](https://w3.ual.es/~msanchez/Articulos_Intern/2025_JBR_Bibliometric%20articles%20in%20business%20and%20management_Factors%20affecting%20production%20and%20scholarly%20impact.pdf)). Frontiers in Psychology no longer accepts "simple bibliometric studies" ([Frontiers in Psychology](https://www.frontiersin.org/journals/psychology/about)).

The same literature shows where the value is moving. Citation impact of bibliometric articles rises with synthesis and methodological sophistication (Sánchez-Pérez et al., above). Peer reviewers ask mostly for complete reporting ([Stephen et al. 2025](https://arxiv.org/abs/2508.16276)). The new 28-item GLOBAL guideline asks for software, parameter settings, replicability detail and uncertainty ([GLOBAL](https://arxiv.org/abs/2610.38748)), yet only 20–24% of top-cited reviews report a software version ([Omer & Dong 2025](https://mdpi.com/2304-6775/13/3/40)). A tool that makes the map defensible, and moves the user from description toward evidence for theoretical claims, rides this backlash instead of being hit by it [E/J].

The distinctive value proposition follows [E/J]: *litsynth turns a frozen corpus into a field map in which every number has an interval, every element links to the papers (and, for concepts, the sentences) behind it, and text and citation structure are compared rather than merged. Every run writes its own methods section, reporting checklist and AI-use disclosure. People reach it through a CLI and dashboard, agents through JSON and MCP.*

The first users to serve are three groups [J]:
- management and organisation researchers, the field where the computational-literature-review roadmap is published ([Antons et al.](https://journals.sagepub.com/doi/abs/10.1177/1094428121991230)) and where both case studies sit;
- science-of-science users;
- biomedical reviewers, through BIBLIO and the joint AI statement.

Serving many fields also means widening the corpus definition beyond "papers that cite a focal work" (`README.md`). v1.0 should support at least three recipes: the citers of a work, a keyword query (the design already chosen for the sealed corpus), and a licensed export [J].

| Tool | Licence, access | Text structure | Citation structure | Stability reported | Reporting aid | LLM | Agent access |
|---|---|---|---|---|---|---|---|
| bibliometrix / biblioshiny | GPL-3, R + no-code app | keyword and n-gram maps | coupling, co-citation, historiograph | no (best of 10 by modularity) | PRISMA flow module | Gemini free-text assistant | none found |
| VOSviewer | free, closed | noun-phrase term maps, English only | coupling, co-citation, citation | no (best random start) | none | none | none found |
| CiteSpace | paid, closed | cluster labels | time-sliced co-citation, bursts | modularity Q, silhouette | none | GPT cluster summaries | none found |
| Leximancer | paid, closed | stochastic concept maps | none | "re-run several times" | none | none by design | none found |
| pybibx | GNU, Python | BERTopic, embeddings | coupling, co-citation, main path | not documented | none found | ChatGPT/Gemini prompts | none found |
| LLM assistants | commercial | answers and reports | none | 8.3% run disagreement (screening) | PRISMA (Elicit SR) | core | APIs, MCP (Elicit, Asta) |
| **litsynth v1.0 (proposed)** | MIT, Python | concept network, BERTopic, NMF | coupling, co-citation, main path | per element, on subsamples | methods text, GLOBAL, BIBLIO, AI disclosure | opt-in, logged | JSON CLI, MCP |

Table sources: bibliometrix [NEWS](https://github.com/massimoaria/bibliometrix/blob/master/NEWS.md) and [networkPlot.R](https://github.com/massimoaria/bibliometrix/blob/master/R/networkPlot.R); [VOSviewer manual](https://www.vosviewer.com/documentation/Manual_VOSviewer_1.6.20.pdf); [CiteSpace blog](https://citespace.podia.com/blog) and [CiteSpace101](https://sites.google.com/site/citespace101/first-example/4-3-interpret-results); [Leximancer guide](https://kangaroo-buffalo-xre9.squarespace.com/s/Leximancer-User-Guide-5.pdf); [pybibx](https://github.com/Valdecy/pybibx); [Figalová et al.](https://arxiv.org/abs/2608.26885); [Elicit API](https://docs.elicit.com/); [Asta MCP](https://allenai.org/asta/resources/mcp).

## Six capabilities belong in v1.0, while the frontier waits for gold sets

The ranking below weighs four things: value to a reviewer, strength of evidence, novelty against the tools above, and effort. Effort is in review sessions (Low under one, Medium one to two, High three or more), and every effort figure is a judgement.

| # | Capability | Release | Value | Evidence | Novelty | Effort | Basis |
|---|---|---|---|---|---|---|---|
| 1 | **Uncertainty layer**: per-cluster and per-topic stability on paper subsamples, consensus partitions, intervals on prevalence, drift and centrality, a specification curve of headline findings | v1.0 | High | Strong (methods) | High: none found in comparators | Low–Med | E |
| 2 | **Report generator**: methods paragraph, GLOBAL and BIBLIO checklists, PRISMA-style curation flow, AI-use disclosure, data statement, citation string | v1.0 | High | Strong (need) | High: only a PRISMA module exists elsewhere | Low | E |
| 3 | **OpenAlex path**: frozen raw JSON in the run id, identifier-first schema, coverage report, open rebuild of licensed corpora | v1.0 | High | Strong | Medium: VOSviewer and bibliometrix read OpenAlex | Med | E |
| 4 | **Provenance**: every map element links to its papers, concepts to their sentences | v1.0 (papers, concept sentences); v1.x (topic sentences) | High | Moderate | High | Med | E/J |
| 5 | **Text-vs-citation crosswalk**: agreement statistic with null model and interval; cross-criterion evaluation of relatedness measures | v1.0 | High | Strong | High | Low (S7, S9 planned) | E |
| 6 | **Exports**: VOSviewer JSON, GEXF/GraphML, Pajek, tidy CSV | v1.0 | Medium | Adoption inference | Low | Low | J |
| 7 | **Agent access**: `--json` with published schemas, AGENTS.md, read-only MCP over finished runs | v1.0; run-launching tools v1.x | Med–High | Moderate (practice) | High: no science-mapping MCP found | Low–Med | J |
| 8 | **Licence-aware shareable bundles** | v1.0 | Medium | Strong (terms) | Medium | Med | E |
| 9 | **LLM annotation layer**: Batch API, quote-grounded labels validated with V10, verified citations in Q&A | v1.0 (in S10, S11) | Medium | Strong on risks | Medium | Med | E |
| 10 | **Hosted demo** of a precomputed open run; read-only run explorer | demo v1.0; explorer v1.x | Medium | Adoption pattern | Low | Low | J |
| 11 | **Living-review diff** between two runs | v1.x | Medium | Moderate | High | Low–Med | E/J |
| 12 | **Usage-level semantic change** (XL-LEXEME, permutation tests, frequency-matched controls) | S8 candidate; otherwise v1.x | Medium | Strong on benchmarks, untested on small corpora | Medium | Low | E |
| 13 | **Focal-work reception analysis** (citation contexts × concept × function × time) | v1.x–v2; methods paper | High for focal-work designs | Data mature, design untested | Very high | Med–High | E/J |
| 14 | **Hybrid text-and-citation map** | v1.x | Medium | Moderate | Medium | Med | E |
| 15 | **LLM concept induction and goal-driven clustering** | v2, experimental | Medium | Moderate, with known failure modes | High | Med | E |
| 16 | **Construct–relationship networks** and evidence maps | v2, experimental | High for management and psychology | Weak accuracy | Very high | High | E |
| 17 | Text-based novelty; link-prediction gap candidates; disruption with guard-rails | v1.x / v2 / possibly never | Low–Med | Mixed, partly contested | Medium | Low–Med | E |

### Rows 1 to 5 form the v1.0 core

**The uncertainty layer ranks first** because it is cheap, rests on established methods, and is absent from every comparator's documentation. Four strands of work support it:
- CWTS's cluster-stability method re-clusters about 100 resampled citation networks and calls clusters stable when their pairs are co-clustered in at least 90% of runs ([van Eck 2015](https://de.slideshare.net/NeesJanvanEck/cluster-stability)).
- Consensus clustering of networks is established ([Lancichinetti & Fortunato 2012](https://doi.org/10.1038/srep00336)).
- Specification-curve analysis displays every defensible specification's result ([Simonsohn et al. 2020](https://doi.org/10.1038/s41562-020-0912-z)).
- BERTopic varies with the seed: one 2026 preprint reports a seed-to-seed ARI of about 0.72 ([arXiv 2602.19079](https://arxiv.org/pdf/2602.19079)).

GLOBAL item 4.4 also asks authors to report the "uncertainty/dispersion/heterogeneity" of indicators ([GLOBAL](https://arxiv.org/pdf/2610.38748)). The programme already plans stability on document subsamples in S4 and seed ensembles in S9, but as decision evidence rather than output (`docs/methods-review/README.md`). The change is to publish stability per element.

One reconciliation is needed. The methods notes propose resampling papers *with* replacement, but the programme forbids bootstrap duplicates of texts because they inflate co-occurrence counts. Keep subsampling without replacement for anything computed from text. Pre-register CWTS-style edge-weight resampling only as a candidate for citation networks in S9 [J].

**The report generator ranks second** because it answers the most frequent reviewer complaint at almost no cost. litsynth already hashes its inputs into the run id, pins model revisions, and logs every dropped paper with its reason (`docs/architecture.md`). What is missing is to emit this as text a reader can check against guidelines:
- GLOBAL items 3.4–3.8 (data sources, search strategy, time frame, selection, cleaning), 3.10 ("the analytical software used and the parameter settings selected"), 3.13 (replicability) and 6.2 (data and code availability) ([GLOBAL](https://arxiv.org/pdf/2610.38748));
- BIBLIO's 20 items for biomedical reviews ([EQUATOR](https://www.equator-network.org/reporting-guidelines/preliminary-guideline-for-reporting-bibliometric-reviews-of-the-biomedical-literature-biblio-a-minimum-requirements/));
- the joint Cochrane–Campbell–JBI–CEE statement, which requires reporting each AI system's name, version, date and purpose, and asks developers to document limitations and biases ([PMC12594113](https://pmc.ncbi.nlm.nih.gov/articles/PMC12594113/)).

The only tool-side reporting support the notes found is bibliometrix's PRISMA diagram ([NEWS 5.3.0](https://github.com/massimoaria/bibliometrix/blob/master/NEWS.md)).

**Provenance** follows the principle that recent systems converge on: every synthesised element links to the passages that support it. Examples are Knowledge Navigator ([EMNLP Findings 2024](https://aclanthology.org/2024.findings-emnlp.516)), LLooM's links from concepts to documents ([CHI 2024](https://arxiv.org/abs/2404.12259v1)) and TopicGPT's supporting quotes ([NAACL 2024](https://aclanthology.org/2024.naacl-long.164)). OpenScholar shows why it matters: retrieval-grounded synthesis matched experts on citation accuracy, while ungrounded GPT-4o hallucinated most citations ([arXiv 2411.14199](https://arxiv.org/abs/2411.14199)). litsynth's per-paper index already covers one direction, from paper to assignments. The missing half is the reverse link from map element to papers to sentences [E/J].

**The crosswalk** rests on the strongest methods evidence in the notes. Waltman et al. (2020) give a formal cross-criterion method for comparing relatedness measures; with BM25 text similarity as the criterion, bibliographic coupling beat direct citation and co-citation ([Waltman et al. 2020](https://arxiv.org/abs/1901.06815)). On about 3 million PubMed records, extended direct citation performed best ([Ahlgren et al. 2020](https://doaj.org/article/751d1caa4462446289d976f97707ec4c)). Partitions from topic models and from citations overlap only weakly ([Xie & Waltman 2025](https://arxiv.org/abs/2309.06160)), and different methods applied to the same data each give defensible but different structures ([Gläser et al. 2017](https://link.springer.com/doi/10.1007/s11192-017-2296-z)).

So **show text and citation clusters side by side with an agreement statistic; do not merge them** [E]. One design risk is specific to litsynth's citing-corpus design. When every paper cites the same focal work, that shared reference dominates coupling unless it is dropped from the coupling vectors, so S9 should pre-register that choice [J].

### The frontier waits for local gold sets

The frontier items carry the novelty, and the evidence says to validate them first.

**Reception analysis** fits litsynth's focal-work design uniquely: it asks which concept of the focal work each citing paper invokes, for what function, and how that changes over time. Semantic Scholar exposes citing sentences and coarse intents per citation ([semanticscholar docs](https://semanticscholar.readthedocs.io/en/stable/s2objects/Citation.html)). Fine-tuned open LLMs reach about 0.87 macro-F1 on the three-class SciCite scheme but only about 0.69 on the six-class ACL-ARC scheme ([arXiv 2611.39517](https://arxiv.org/pdf/2611.39517)). Commercial supporting/contrasting labels scored F-measures of 0.0–0.58 in an independent 2023 test, which scite disputes ([Bakker et al. 2023](https://journals.iupui.edu/index.php/hypothesis/article/view/26528)). Concept and fidelity coding therefore needs a double-coded gold set.

**Concept induction** looks promising: LLooM's concept scorer reached 0.91 accuracy ([CHI 2024](https://arxiv.org/abs/2404.12259v1)). But a human-in-the-loop evaluation found that LLM topics become generic on domain-specific corpora and hallucinate without supervision ([Li et al. ACL 2025](https://aclanthology.org/2025.acl-long.375)).

**Construct networks** are the most novel item for management and psychology and the least accurate. Recall was 79.2% for constructs but only **39.3% for full hypotheses** ([Scharfenberger & Funk 2025](https://scholarspace.manoa.hawaii.edu/items/1debf478-eb47-4743-89dd-7987c278a6d3)).

**The disruption index** is contested as a trend measure. A 2026 Nature comment attributes much of the reported decline in disruption to dataset artefacts ([VUB](https://www.vub.be/en/news/more-nuanced-view-decline-in-scientific-innovation)), and the original authors maintain the decline ([reply](https://arxiv.org/html/2503.00184v1)). The index is biased by citation inflation ([Petersen et al. 2025](https://arxiv.org/html/2406.15311v1)), and its validity is not established ([Leibel & Bornmann 2024](https://arxiv.org/pdf/2308.02383)).

**LLM-written research agendas** are rated more novel than expert ideas in a blind study ([Si et al. ICLR 2025](https://arxiv.org/abs/2409.04109)), but their scores dropped further once the ideas were executed ([arXiv 2506.20803](https://arxiv.org/abs/2506.20803v1)).

**The rule [E]:** frontier items ship only as opt-in modules, each with a local gold set and reported agreement.

### Improve four parts and drop four others

Four existing parts should be improved:
- **Stop lists.** Make the "algorithmic, corpus-general stop-list procedure" planned for S2b a v1.0 must-have, because hand-made stop and keep lists cannot serve "any researcher's corpus" (`docs/methods-review/stages/S2b.md`) [E/J].
- **Track D.** Mark it experimental unless S10's reliability check passes. Categorical study attributes are extracted at near-human accuracy, but numeric fields are not ([Kataoka et al. 2025](https://www.cambridge.org/core/journals/research-synthesis-methods/article/automating-the-data-extraction-process-for-systematic-reviews-using-gpt4o-and-o3/28C54A601B80E2BE6611C8B7B15FEDAF)) [E].
- **Encoders.** Keep SPECTER2 with its adapters and SemCSE in S6's candidate set. SPECTER2 beat the earlier state of the art on SciRepEval ([SciRepEval](https://arxiv.org/abs/2211.13308v4)), and SemCSE reports state of the art among models of its size ([EMNLP 2025](https://aclanthology.org/2025.emnlp-main.1662/)) [E].
- **2-D maps.** Every UMAP-based map should carry a distortion caveat, because t-SNE and UMAP preserve global structure poorly ([Huang et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9296444)) [E].

Four others should be dropped:
- the Louvain and "both" code paths and the python-louvain dependency, as the critique recommends (`inventory/programme_critique.md`, item 10);
- the LLM narrative as a default (it stays off);
- benchmark-only dependencies in the runtime install: move Top2Vec, with no push since November 2024 ([GitHub API](https://api.github.com/repos/ddangelov/Top2Vec)), to a benchmarks extra;
- disruption and supporting/contrasting labels as default outputs [E/J].

## OpenAlex makes runs reproducible; licensed data can only be verified

The licensing facts settle the strategy. Under Elsevier's academic research terms, Scopus text-mining rights are granted automatically only to subscribing institutions in the EU Schengen area and the UK. Sharing data for reproducibility is allowed only "with a specific party … upon written request and explicit written approval", and displaying Scopus data outside the published scholarly work is forbidden ([Elsevier academic research terms](https://dev.elsevier.com/academic_research_scopus.html)). German law lets non-commercial researchers share a mined corpus with a defined research group, and with individual third parties to verify research quality, but never with the public ([§60d UrhG](https://www.gesetze-im-internet.de/urhg/__60d.html)). The reported runs `65fb1dd7b268` and `f8c3cb7fbe18` can therefore be re-run by Scopus subscribers and named verifiers, but not by the public. The release must state this; the critique already flagged it (item 16) [E].

**OpenAlex is the only full-scale, CC0, identifier-linked alternative, and 2026 changed it substantially** ([pricing](https://help.openalex.org/access/pricing/); [authentication docs](https://help.openalex.org/api/authentication/); [OpenAlex blog](https://blog.openalex.org/)):
- **Access and cost.** The full snapshot is free and refreshed quarterly. The API gives **$1 of usage per day** for free: single-record lookups cost nothing, list calls $0.10 per 1,000, searches $1 per 1,000, and PDF downloads $10 per 1,000.
- **Keys and rate limits.** A free key is needed for cursor paging, and per-second rate limits fell from 100 to 10–50 on 27 June 2026.
- **Data changes.** The Walden rewrite added about 190 million works. In November 2026, 17.3 million duplicates were merged, and a new reference matcher raised linked references from **67% to 84%**, adding 444 million citations in one day. Full reference lists, including unmatched raw strings, are now available per work.

At 200 records per page, a corpus of 2,000–5,000 papers needs roughly 10–25 list calls, well inside the free budget (an inference from the published prices) [E/J]. The same releases also show why re-querying the API does not reproduce a run: the data changes in large, sudden steps, and relationship field names were removed on 7 December 2026 ([OpenAlex blog](https://blog.openalex.org/)). Store the retrieved raw JSON as the corpus file so it enters the run-id digest, and record the retrieval date and snapshot release [E].

**OpenAlex's weakness is abstracts, and it hits litsynth's own domain.** About **40% of OpenAlex records lack an abstract**, and 64% lacked references before the November matcher ([arXiv 2512.16434](https://arxiv.org/html/2512.16434v1)). Springer Nature's non-open-access abstracts were removed in 2022, and Elsevier apparently followed in 2024 ([Kramer 2024](https://bmkramer.github.io/SesameOpenScience_site/thought/202411_open_abstracts)). Elsevier, Taylor & Francis, IEEE and ACS deposited no abstracts in Crossref in 2023–2024 (as cited in [arXiv 2512.16434](https://arxiv.org/html/2512.16434v1)). Business and marketing journals are dominated by exactly those publishers, so the S1 gate that measures flow-open's abstract coverage against flow is the decisive experiment, not a formality (`docs/methods-review/stages/S1.md`). If coverage is low, the honest conclusion is that management corpora are open-reproducible for citation structure but only licence-reproducible for text [E/J].

The same review documents more than 300,000 document-type errors, language metadata that overstates English, residual duplicates (the merge found 92.2% of copies) and split author profiles. v1.0 therefore needs core-corpus filters modelled on the CWTS Leiden Ranking Open Edition, its own language detection, and a per-run coverage report ([arXiv 2512.16434](https://arxiv.org/html/2512.16434v1); [Leiden Madtrics](https://www.leidenmadtrics.nl/articles/the-cwts-leiden-ranking-2025-more-open-more-inclusive-more-informative)) [E].

Institutions are making the open path the expected default. CNRS ended its Web of Science access on 1 January 2026, saving €1.4 million a year, and recommends OpenAlex ([CNRS](https://www.cnrs.fr/en/update/cnrs-breaking-free-web-science)). The Barcelona Declaration on open research information has roughly 155 signatories by an approximate count, including Leiden, Sorbonne, the Leibniz Association and TIB ([signatories](https://barcelona-declaration.org/signatories/)). CWTS publishes a Leiden Ranking edition built entirely on OpenAlex (Leiden Madtrics, above).

Each of the other open sources fills one role:
- **Semantic Scholar** supplies citing sentences, intents and precomputed SPECTER2 vectors (embeddings Apache-2.0, other datasets ODC-BY). Its API licence forbids sharing the data, so fetch it at run time, cite the release id, and never redistribute it ([S2 datasets](https://api.semanticscholar.org/datasets/v1/release/latest); [S2 API licence](https://api.semanticscholar.org/license)).
- **OpenCitations** offers 2.56 billion open citations as an independent cross-check ([OpenCitations](https://download.opencitations.net/)).
- **Crossref** has made all references open since 2022 and supplies retraction flags; its polite pool is capped at 3 list requests per second since December 2025 ([Crossref](https://crossref.org/blog/announcing-changes-to-rest-api-rate-limits/)).

| Reproducibility tier | Input | Who can re-run it | What is published |
|---|---|---|---|
| Open | Frozen OpenAlex JSON or a dated snapshot | Anyone, bit for bit | Work-id list, snapshot date, hash, configs, outputs; OpenAlex metadata (CC0) but not reconstructed abstract text |
| Licensed | Scopus or WoS export | Subscribers with the same export; named verifiers (§60d, written approval) | DOI/EID list, configs, derived outputs without text |
| Open rebuild of a licensed study | OpenAlex records for the licensed DOI list | Anyone | Agreement report: overlap, coverage, cluster agreement (ARI/AMI) between open and licensed runs |

The recommendation [E/J]: make OpenAlex the default path in the documentation and tutorials, and keep the Scopus and WoS adapters as first-class inputs, presented as licensed validation. Run the third tier for both case studies: flow-open exists, and a wilden-open should be added. Comparing the licensed and open versions of a study is itself a contribution in the spirit of the Barcelona commitments.

The design guardrails come from the open-data notes and rest on the evidence above [E/J]:
- a typed identifier map in the `Paper` schema (DOI, OpenAlex, Semantic Scholar, EID, UT);
- references stored as resolved ids or as raw strings;
- deduplication on DOI, then OpenAlex id, then normalised title, year and first author, with every merge logged;
- a licence tag on every field, and a refusal to write restricted fields into shareable bundles.

Changing the `Paper` schema touches design principle 1 in CLAUDE.md, so it needs your sign-off.

## One output contract serves four doors: Python API, CLI, MCP and reports

The core interface recommendation is **one contract behind every door** [J]. Each run emits three kinds of artefact, each against a published JSON Schema:
- a `methods_manifest.json`, already planned for S12;
- provenance records linking each element to its papers and sentences;
- uncertainty fields giving value, interval, method and number of draws.

The Python API, CLI, MCP server, dashboard and report generator all read these artefacts and never re-derive results. The run-id contract already gives agents what they most need: the same input yields the same id and a cached output, so retries are safe.

**Python API.** Treat the public API (the `Paper` schema, loaders, per-track runners and result readers) as a semver-governed library with a deprecation policy. Research software with downstream dependents tends to live longer, while newer, academic-led projects die sooner ([Malviya Thakur et al. 2025](https://arxiv.org/abs/2504.18971)) [E/J].

**CLI.** Give every command a `--json` option that returns one envelope (run id, status, output paths, warnings, cost) and validates against the published schema in CI. Write error messages that "clearly communicate specific and actionable improvements" ([Anthropic, writing tools for agents](https://www.anthropic.com/engineering/writing-tools-for-agents)) [E/J].

**MCP.** MCP is now the vendor-neutral agent interface: Anthropic donated it to the Linux Foundation's Agentic AI Foundation on 9 December 2025 ([Linux Foundation](https://www.linuxfoundation.org/press/linux-foundation-announces-the-formation-of-the-agentic-ai-foundation)). Scholarly retrieval already has official MCP endpoints: Ai2's Asta corpus tool, and the Wiley and PubMed connectors ([Asta MCP](https://allenai.org/asta/resources/mcp); [Claude for Life Sciences](https://www.anthropic.com/news/claude-for-life-sciences)). ATLAS.ti shipped an MCP server in release 26.1 ([ATLAS.ti](https://atlasti.com/ai-info)). No science-mapping tool with an MCP server was found.

Once the contract exists, a read-only MCP server over finished runs is a thin wrapper, so I recommend it for v1.0 even though the programme critique (item 15) proposed deferring it [J]. Anthropic's guidance shapes the design ([Anthropic](https://www.anthropic.com/engineering/writing-tools-for-agents)):
- consolidate tools rather than mirroring every command;
- namespace them;
- offer concise and detailed response formats;
- paginate with sensible defaults (Claude Code caps a tool response at 25,000 tokens by default);
- evaluate on realistic, verifiable tasks.

MCP-DBLP adds one more rule: write bibliographic exports straight from the source data to disk, so the model never re-types a citation ([arXiv 2602.01686](https://arxiv.org/abs/2602.01686)).

| Proposed MCP tool (v1.0, read-only) | Returns |
|---|---|
| `litsynth_runs` | Runs on disk with dataset, id, date and methods version |
| `litsynth_manifest` | Methods, settings, versions, stability summary, limitations (concise or detailed) |
| `litsynth_structure` | Clusters, topics or concepts of one method, paginated, each with stability and size |
| `litsynth_evidence` | For one element: supporting paper ids, titles, years and sentence snippets where the licence allows |
| `litsynth_compare` | Agreement between two methods or two runs (ARI/AMI with interval) |
| `litsynth_export` | Writes VOSviewer JSON, GEXF, BibTeX or a report to disk and returns the path |

Tools that launch runs, including Batch API jobs, come in v1.x. They must return a cost and time estimate and require explicit confirmation, in line with the opt-in rule for LLM features [J]. Add **AGENTS.md**, which is reportedly used by more than 60,000 projects ([InfoQ](https://www.infoq.com/news/2025/12/agentic-ai-foundation)). Skip llms.txt: 97% of llms.txt files received zero requests in one study ([Ahrefs](https://ahrefs.com/de/blog/llmstxt-study/)) [E].

**Reports.** The report generator is the door most researchers will actually use. It should produce [E/J]:
- a methods paragraph built from the register's 109 method steps (`stages/S0.md`) and the manifest, with run id, versions, parameters and citations;
- a GLOBAL checklist in which each item points to the field that answers it, with items that need the author's input flagged, not invented;
- a PRISMA-style curation flow built from the curation logs;
- an AI-use disclosure in the joint statement's terms;
- a limitations-and-biases section drawn from the method cards, which meets the developer duty in the joint statement ([PMC12594113](https://pmc.ncbi.nlm.nih.gov/articles/PMC12594113/));
- a citation string, because only 31–43% of software mentions are formal citations ([Howison & Bullard 2016](https://econpapers.repec.org/RePEc:bla:jinfst:v:67:y:2016:i:9:p:2137-2155)).

The curation config should also record the search query and export date, which GLOBAL items 3.5–3.6 and PRISMA-S ask for. The report should not write the interpretation. Editors reward theorising, and in its developer-run evaluation only 57.9% of Kosmos's interpretive statements were accurate ([arXiv 2511.02824](https://arxiv.org/html/2511.02824v2)). Interpretation stays the researcher's job, supported by evidence tables.

**GUI.** The adoption pattern for a GUI is a no-code front end on a scriptable core, as in biblioshiny, VOSviewer and ASReview LAB ([bibliometrix.org](https://www.bibliometrix.org/biblioshiny/)). For v1.0, a read-only run explorer in the existing Streamlit dashboard and a hosted demo of a precomputed open run are enough [J]. A free Hugging Face Space (2 vCPU, 16 GB) can serve a precomputed run, whereas live SPECTER and BERTopic runs would exceed free Streamlit hosting (about 1–2.7 GB) ([HF Spaces](https://huggingface.co/docs/hub/spaces-overview); [Streamlit](https://docs.streamlit.io/knowledge-base/deploy/resource-limits)). A GUI that builds runs belongs after v1.0.

## Going public now starts JOSS's six-month clock

The publication path is a software paper, then the methods paper, then a new paper with each major version [E/J]. Seurat's v3 and v4 papers each passed 15,000 citations ([OpenAlex v3](https://api.openalex.org/works/doi:10.1016/j.cell.2019.05.031); [OpenAlex v4](https://api.openalex.org/works/doi:10.1016/j.cell.2021.04.048)).

JOSS is free and has published 3,829 papers ([JOSS](https://joss.theoj.org/)). In January 2026 it changed what it assesses ([JOSS blog](https://blog.joss.theoj.org/2026/01/preparing-joss-for-a-generative-ai-future)):
- research impact, design thinking, open-source practice and development history, instead of lines of code;
- **at least six months of public history** for projects developed in private;
- a governance statement and a contribution path;
- for AI assistance, authors must "show the human work";
- single-use codebases are out of scope.

A pyOpenSci acceptance fast-tracks the JOSS review ([pyOpenSci](https://github.com/pyOpenSci/software-submission)). If the repository is not yet public, **publishing it now** is the cheapest high-leverage step in this report: the clock then runs during S1–S12 instead of after v1.0 [E]. Public pre-releases after S1, S6 and S9 build the development history, and two or three external pilot users, for example the domain expert's group or other university chairs, can supply the impact evidence [J]. An explicit AI-assistance disclosure is required; S12 already lists one (`docs/methods-review/README.md`).

**The methods-paper venue depends on the framing [J].** Framed as computational-literature-review methodology with a management case, it fits *Organizational Research Methods*, which published the CLR roadmap ([Antons et al.](https://journals.sagepub.com/doi/abs/10.1177/1094428121991230)). Framed as the validity of science maps, it fits *Quantitative Science Studies*, where the cross-criterion method appeared ([Waltman et al. 2020](https://arxiv.org/abs/1901.06815)). *Scientometrics* and *Journal of Informetrics* are also options; Biblium, pyBiblioNet and bibliometrix's 2026 lineage measure appeared there ([Biblium](https://pypi.org/project/biblium/); [bibliometrix NEWS](https://github.com/massimoaria/bibliometrix/blob/master/NEWS.md)).

The strongest methods-paper story is already inside the programme:
- a pre-registered validation framework (V1–V12);
- a transparent concept map with measured stability;
- measured divergence between text and citation structure;
- agreement between the open and licensed versions of the same study;
- Wilden as reproduction evidence.

Reception analysis could carry a separate flow-domain paper with the domain expert [J].

**Sustainability is mostly about people.** Scientific open-source projects with academic participants, and newer ones, live shorter lives. Among dormant projects whose cause could be determined, a feature or milestone freeze outnumbers "research output completed" **5.4 to 1** ([Malviya Thakur et al. 2026](https://arxiv.org/abs/2606.20966)). scverse's lessons are shared templates and CI, letting "real scientific needs drive development", reusing rather than rebuilding, and funding full-time core staff ([deRSE 2026](https://pmbio.github.io/deRSE-2026-scverse-slides)). v1.0 should therefore ship with a named maintainer, a host chair, a stated release cadence and a written post-publication maintenance plan [E/J].

| Funding route | Fit | Evidence |
|---|---|---|
| DFG individual research grant with a TUM chair | Good: funds software personnel (E9–E14) plus workshop and public-relations modules | [DFG](https://www.dfg.de/en/basics-topics/digital-topics/research-software/support-options) |
| DFG Research Software Infrastructures | Later: cross-site and reuse-oriented, ideally joint with a library or computing centre; funded 4 FTE for scverse | [DFG](https://www.dfg.de/en/basics-topics/digital-topics/research-software/support-options); [deRSE 2026](https://pmbio.github.io/deRSE-2026-scverse-slides) |
| NFDI: KonsortSWD FlexFunds, Text+ | Good for small tool grants (FlexFunds explicitly fund research-data tools) | [KonsortSWD](https://konsortswd.de/en/flexfunds); [Text+](https://uni-goettingen.de/en/73613.html?id=8232) |
| Open Source for Science Fund (Renaissance Philanthropy) | Weak unless framed as biomedical evidence synthesis: Track 1 needs life-science adoption, Track 2 (up to $1M) rewards "AI readiness" | [Renaissance Philanthropy](https://www.renaissancephilanthropy.org/insights/open-source-for-science-fund-launches) |
| Sovereign Tech Agency | Poor: targets foundational infrastructure | [sovereign.tech](https://sovereign.tech/news/stf-part-of-new-sovereign-tech-agency) |

The dependency risks are concrete, and each has a matching mitigation.

| Dependency | Risk | Evidence | Mitigation |
|---|---|---|---|
| gensim (Phrases, coherence) | LGPL; SciPy 1.13 broke `import gensim`; NumPy 2 support lagged; no push since November 2025 | [SciPy break](https://groups.google.com/g/gensim/c/eEgDu8Fuobw); [NumPy 2](https://groups.google.com/g/gensim/c/mNKIPCeFju8); [GitHub API](https://api.github.com/repos/piskvorky/gensim) | Make "own NPMI phrase scorer" an S2b candidate and in-house coherence with hand-computed NPMI fixtures an S3 candidate. Dropping gensim amends the CLAUDE.md tech stack, so it needs your decision [E/J] |
| BERTopic | Single maintainer; 483 open issues and PRs; no PyPI release for 12 months | [GitHub API](https://api.github.com/repos/MaartenGr/BERTopic); [PyPI](https://pypi.org/pypi/bertopic/json) | Pin it; build c-TF-IDF from the shared tokens, as S6 already proposes, so the wrapper stays thin [E/J] |
| leidenalg, python-igraph | GPL; legal for an MIT project that imports them, but bundles carry GPL duties | [GPL FAQ](https://www.gnu.org/licenses/gpl-faq.html#IfLibraryIsGPL); [PyPI](https://pypi.org/pypi/leidenalg/json) | Optionally move them to a `litsynth[leiden]` extra so the core installs MIT-clean; raise a clear error without it, and never fall back silently to Louvain [J] |
| Python 3.12 only | The ecosystem moves fast: scanpy 1.13 requires 3.13 | [PyPI](https://pypi.org/pypi/scanpy/json) | Test 3.12 and 3.13 in CI [E/J] |
| LLM model ids | Churn: bibliometrix's Biblio AI swapped Gemini models repeatedly | [CRAN NEWS](https://stat.ethz.ch/CRAN/web/packages/bibliometrix/NEWS) | Pin, log and keep a fallback policy; LLM outputs stay outside deterministic run ids [E] |
| OpenAlex API | Breaking field renames; cuts to rate limits | [OpenAlex blog](https://blog.openalex.org/); [auth docs](https://help.openalex.org/api/authentication/) | Adapter tests on recorded fixtures; freeze the raw JSON [E] |

## Ten traps that would waste the next year

The table lists what not to do, why, and the evidence behind each warning.

| Don't | Why | Evidence | Basis |
|---|---|---|---|
| Grow scope without cutting elsewhere | The programme is already sized at 30–34 sessions, and projects that freeze features after the paper go dormant | `inventory/programme_critique.md` item 15; [Malviya Thakur et al. 2026](https://arxiv.org/abs/2606.20966) | E/J |
| Compete on reach or on Q&A | bibliometrix's lead is an ecosystem; OpenScholar and PaperQA2 already lead grounded Q&A | [cranlogs](https://cranlogs.r-pkg.org/downloads/total/2025-12-01:2026-11-30/bibliometrix); [OpenScholar](https://arxiv.org/abs/2411.14199) | E/J |
| Make LLM topics or free-text AI summaries the default | Generic topics on domain-specific corpora; Biblio AI cited papers outside the collection | [Li et al. 2025](https://aclanthology.org/2025.acl-long.375); [bibliometrix NEWS](https://github.com/massimoaria/bibliometrix/blob/master/NEWS.md) | E |
| Ship construct or hypothesis extraction without a gold set | 39.3% recall on full hypotheses | [Scharfenberger & Funk 2025](https://scholarspace.manoa.hawaii.edu/items/1debf478-eb47-4743-89dd-7987c278a6d3) | E |
| Headline contested indicators (disruption trends, supporting/contrasting labels) | Validity disputed in Nature and in independent tests | [VUB](https://www.vub.be/en/news/more-nuanced-view-decline-in-scientific-innovation); [Bakker et al.](https://journals.iupui.edu/index.php/hypothesis/article/view/26528) | E |
| Read 2-D maps as distances | Positions between clusters in t-SNE and UMAP are unreliable | [Huang et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9296444) | E |
| Treat an API re-query as reproduction, or redistribute licensed text | OpenAlex changes in jumps; Scopus and S2 terms forbid sharing | [OpenAlex blog](https://blog.openalex.org/); [Elsevier](https://dev.elsevier.com/academic_research_scopus.html); [S2 licence](https://api.semanticscholar.org/license) | E |
| Claim Leximancer equivalence, or call agreement with Wilden "validation" | The algorithm differs, and Wilden's A3 holds coupling clusters, which makes it reproduction evidence only | [Leximancer guide](https://kangaroo-buffalo-xre9.squarespace.com/s/Leximancer-User-Guide-5.pdf); `docs/methods-review/README.md` (V9) | E |
| Add silent fallbacks (Louvain for Leiden, a fallback encoder) | They violate "fail loudly" and change results unseen | `CLAUDE.md` design principle 7; `stages/S6.md` | E |
| Build a polished library with no tutorial, GUI or maintainer | litstudy and Top2Vec stayed niche or went dormant | [litstudy](https://api.openalex.org/works/doi:10.1016/j.softx.2022.101207); [Top2Vec](https://api.github.com/repos/ddangelov/Top2Vec) | E/J |

## Rebuild the review around output contracts defined after S3

### The rules and the protocol stay fixed

The standing rules stay as they are:
- pre-registration is committed before any experiment;
- no tuning and evaluating on the same metric and data;
- no single weighted composite score;
- LLM features are opt-in and logged, and bulk LLM work uses the Batch API;
- the reported 2026 runs stay reproducible from tag `project-study-final`;
- you sign off every result-changing decision.

So do the decision protocol, the statistical conventions, the validation kit V1–V12, the sealed confirmation corpus and the stage gates (`docs/methods-review/README.md`). Every new capability enters through the same protocol: a method card, a candidate set that includes "remove it", pre-registration, and four test tiers.

One technical rule is needed [J]: new output types (stability files, provenance files, reports) appear only under new run ids (methods version ≥ 1) or in a separate derived folder. The golden hashes of the reported runs' folders (`baseline/`) then stay valid.

### Retrofitting contracts in S12 would reopen every track

Most of the strategic capabilities above are already latent in the programme: stability on subsamples (S4, S9), OpenAlex (S1), the text-versus-citation comparison (S7), and `methods_manifest.json`, the JSON CLI and MCP (S12). The programme treats them either as internal decision evidence or as final retrofits. If uncertainty, provenance and manifest fields are first defined in S12, every track built in S4–S11 must be reopened [J]. The fix is a short contracts stage, SC, placed right after S3. It goes after S3 because the uncertainty fields must follow S3's statistical conventions, and before every later stage so that each stage emits the contract as part of its gate.

| Stage | Change | Why | Basis | Changes results? |
|---|---|---|---|---|
| **S0b Go public** (new, ~1 session, now) | Public repository; GitHub CI on Linux and macOS with Python 3.12 and 3.13; Linux lock; CONTRIBUTING, governance statement, code of conduct; AGENTS.md mirroring the standing rules; pre-release 0.3 | JOSS six-month public history; CI has never run (plan, S0) | E | No |
| **S1** (+~1 session) | Identifier-first `Paper` schema with resolved-or-raw references; frozen raw JSON and retrieval metadata in the digest; search-query and export-date fields; core-corpus filters with counts; coverage report; licence tag per field; wilden-open next to flow-open; corpus recipes (citers via OpenAlex `cites:`, keyword query) | Data strategy; GLOBAL 3.4–3.8 | E/J | New corpora get new ids; the schema change needs sign-off (design principle 1) |
| **S2a** | Store token and sentence character offsets in the planned parse cache | Sentence-level provenance later at no extra parsing cost | J | No |
| **S3** | Uncertainty conventions become product policy (subsampling without replacement for text; interval and draw fields); the harness manifest is designed as a superset of the run manifest | GLOBAL 4.4; avoids two manifest formats | E/J | No |
| **SC Output contracts** (new, 1–2 sessions, after S3) | JSON Schemas for the CLI envelope, `methods_manifest.json`, provenance records and uncertainty fields; the register fields the reports need (formula, citation, limitations, uncertainty method); a map from GLOBAL, BIBLIO, PRISMA-S and the AI statement to manifest fields; export formats; schema validation in CI | Retrofit cost; one contract for all doors | J | No |
| **S2b** | Emits its manifest fragment; gensim-free phrase scoring as a candidate | Dependency risk | E/J | Yes, if chosen |
| **S4** | Per-community stability on subsamples; consensus partition as a candidate default; provenance from concepts to sentences; VOSviewer JSON and GEXF; decide whether to implement Leximancer connectivity or rename the measure and restate the claim | Uncertainty, provenance, honest claim | E | Yes |
| **S5, S6** | Per-topic stability and provenance via representative documents; distortion caveat on 2-D maps; **defer the FASTopic, CTM and TopicGPT-style alternatives to v1.x** | Pays for the added scope, as the critique proposed | E/J | Yes |
| **S9** | Cross-criterion candidate set (coupling, co-citation, extended direct citation, BM25 text); handling of the focal reference in coupling; id-based references from OpenAlex; per-cluster stability and consensus; VOSviewer JSON, GEXF and a main-path CSV; **defer local and key-route main paths** | Waltman et al. 2020; Ahlgren et al. 2020 | E | Yes |
| **S7** | Crosswalk as a user-facing output; agreement report between the open and licensed versions of flow and wilden | Data strategy | E | No (new outputs) |
| **S8** | XL-LEXEME usage-level change as a pre-registered candidate against PPMI drift, with frequency-matched controls; intervals on prevalence | [XL-LEXEME](https://aclanthology.org/2023.acl-short.135); [small-corpus gap](https://aclanthology.org/2023.lchange-1.1.pdf) | E | Yes, if it wins |
| **S10** | LLM outputs as an annotation layer with its own id (model, prompt hash, date); AI-use disclosure; cost estimate before any Batch submission; quote-grounded labels scored with V10; Track D "experimental" unless its α meets the pre-registered threshold | Joint statement; [Li et al.](https://aclanthology.org/2025.acl-long.375) | E | No effect on deterministic ids |
| **S11** | Deterministic check that every cited [N] resolves to a corpus id; retrieval exposed as a function the MCP server can call | [urlhealth](https://arxiv.org/html/2604.03173) | E | No |
| **S12a Interfaces** (new split, ~2 sessions) | `--json` everywhere; stable public Python API; read-only MCP with a scripted agent task suite; `litsynth report`; licence-aware bundle; read-only run explorer; hosted demo of flow-open | Interface section | J | No |
| **S12b Release** (~3 sessions) | Joint robustness check published as a specification curve of headline findings; sealed corpus opened; v1.0 runs; open-data tutorial; release criteria below; JOSS or pyOpenSci submission once six months of public history exist; methods-paper outline | Existing S12 plus new criteria | E/J | Yes (v1.0 ids) |
| **SR Release track** (continuous) | Pre-releases after S1, S6 and S9 with a changelog; 2–3 pilot users run the open tutorial and file issues; feedback logged in the ledger | JOSS history and impact; dormancy risk | J | No |
| **E-track after v1.0** | E1 living-review diff; E2 reception analysis (gold set with the domain expert); E3 hybrid map; E4 concept induction; E5 construct networks; E6 text novelty; E7 full-text enrichment (derived features only); E8 GUI run builder; E9 Zotero/RIS input and OSF protocol export | Frontier rows 11–17 | E/J | Each through the protocol |

### The new order adds about six sessions net

The revised order is S0 (done) → **S0b** → S1 → S2a → S3 → **SC** → S2b → S4 → S5 → S6 → S9 → S7 → S8 → S10 → S11 → **S12a** → **S12b**, with SR alongside throughout and the E-track after v1.0.

The sizing below is a judgement [J].

| Change | Sessions |
|---|---|
| Current programme | 30–34 |
| S0b | +1 |
| S1 extension | +1 |
| SC | +1–2 |
| Contract emission across S4–S9 | about +2 |
| S12 split | about +2 |
| Deferrals (S6 alternatives, local and key-route main paths, optionally dynamic BERTopic) | about −2 |
| **Total** | **about 35–40** |

The deferrals narrow your decision of one full pass at full depth for those specific candidates, so they need your sign-off. Without them the total is closer to 37–42.

Three additions to the people plan:
- a GLOBAL-completeness check by the second rater in S12b;
- pilot users in SR;
- if reception analysis is to anchor the methods paper, the domain expert's coding of citation contexts scheduled alongside the S10 reliability sample, since both use the same double-coding protocol [J].

### v1.0 becomes validated, auditable, open-reproducible and agent-readable

**litsynth 1.0** accepts a frozen corpus from OpenAlex, or from a Scopus or WoS export. It produces concept-network, topic-model and citation-network structure, each chosen by the pre-registered protocol. Every headline output carries stability or interval statistics and links to its supporting papers. Text and citation structure meet in a crosswalk with an agreement statistic, and temporal tables carry intervals. Every run emits a manifest, a methods paragraph, GLOBAL and BIBLIO checklists, an AI-use disclosure and a licence-aware shareable bundle. All of it is reachable through a stable Python API, a JSON CLI and a read-only MCP server, and LLM features are opt-in annotation layers outside the run id.

Explicitly not in v1.0: reception analysis, concept induction, construct networks, living-review diffs, hybrid maps, full text, multilingual text, and a GUI that builds runs.

| # | Release criterion | How it is tested | New? |
|---|---|---|---|
| 1 | Every in-scope register entry decided, with a complete card, all applicable test tiers and verified citations | Stage gates | Existing |
| 2 | V12 kills at least 80% of mutants in the pure-math functions | mutmut report | Existing |
| 3 | Judge and rater α reported | S3, S7 and S10 evidence | Existing |
| 4 | flow-open and the sealed corpus rebuild from frozen OpenAlex JSON on clean Linux and macOS clones; ids pinned in tests | CI plus a clean-clone run | Sharpened |
| 5 | flow and wilden re-run from the exports; DOI/EID lists published; open-vs-licensed agreement report published | S7 report | New |
| 6 | Every headline output carries the contract's uncertainty fields, or a documented reason it is exact | Schema tests | New |
| 7 | Every map element resolves to its papers through the provenance API, and Track A concepts to sentence offsets | Contract tests on V1 fixtures | New |
| 8 | `litsynth report` yields a methods paragraph, GLOBAL and BIBLIO checklists, an AI-use disclosure and a data statement; the second rater can locate every GLOBAL methods item from it | Rater check in S12b | New |
| 9 | Every CLI command's `--json` validates against the published schemas; the read-only MCP passes a scripted task suite; an agent answers "which methods, which settings, how stable" from the manifest alone | CI plus a task suite | Extended |
| 10 | The shareable bundle contains no licence-restricted field | Licence-tag test | New |
| 11 | `pip install litsynth` works on Linux and macOS for Python 3.12 and 3.13; CI green; Zenodo DOI; CITATION.cff | CI | Extended |
| 12 | Every LLM output logged with model id, prompt hash and output hash; a cost estimate precedes each Batch submission; no LLM output enters a deterministic run id | Tests on the S10 layer | New (formalises rule 7) |
| 13 | At least six months of public history at JOSS submission; CONTRIBUTING, governance statement, AI-assistance disclosure, CRediT | Repository check | New |
| 14 | An open-data tutorial runs end to end, and a hosted demo serves a precomputed open run | Pilot users | New [J] |
| 15 | No stale config comment remains | Review | Existing |

## Conclusion

The research shows that litsynth's strategy and its methods review are one project. The instruments the review builds to choose methods honestly are exactly what no competitor offers users, and what GLOBAL, the joint statement on AI and journal editors now demand: subsample stability, pre-registration, manifests, null models and cross-method agreement. The rigour that slows the release is the product, provided it is exported as output instead of staying in the ledger. Every algorithm litsynth uses is public, so the algorithms are not the moat. The moat is the contract that binds the frozen data, the chosen method, its uncertainty, its evidence trail and its report into one addressable run.

Two implications follow. First, the highest-return steps this month are neither methods nor features. They are publishing the repository, which starts JOSS's clock, and inserting the contracts stage after S3. Both are cheap, neither changes results, and both pay off in every later stage. Second, "used by AI agents" and "used by researchers in many fields" call for the same design: a deterministic engine that writes its own methods section and that assistants, other tools and dashboards call, rather than a destination app competing for attention. Downstream dependents are among the documented predictors of research software outliving its first paper. The realistic answer to "bigger than bibliometrix" is therefore not to outgrow bibliometrix's user base, but to become the layer that certifies the kind of output bibliometrix produces.
