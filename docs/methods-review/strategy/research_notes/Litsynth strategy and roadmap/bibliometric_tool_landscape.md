# Landscape of science-mapping and bibliometric analysis software (state: December 2026)

Research date: 2026-12-10. All usage statistics (CRAN, PyPI, GitHub, OpenAlex citation counts) were retrieved on 2026-12-10 unless stated otherwise. OpenAlex `cited_by_count` values are lower than Google Scholar counts for the same papers (see the CiteSpace example below). Information older than 2024 is marked with its date.

---

## 1. What does each major tool offer (analyses, algorithms, normalisations, defaults)?

### Takeaway
Three tools set the standard. bibliometrix/biblioshiny (R, GPL-3) has the broadest set of analyses and is the only one you can fully script. VOSviewer (free, closed source) has the best-documented normalisation, layout and clustering framework, but you work it mainly through a GUI. CiteSpace (sold as paid time-limited licences as of December 2026, no public source code) leads on time-sliced co-citation, burst detection and, since 2025, LLM cluster summaries. Most of the other older tools (SciMAT, Sci2, HistCite, CitNetExplorer, BibExcel, metaknowledge) are frozen or discontinued. Newer Python libraries (pybibx, Biblium, pyBiblioNet) are catching up on features and add embeddings and LLMs, but they have small user bases.

### Cited Findings

#### bibliometrix / biblioshiny (R)
- Current version is 5.6.0, published on CRAN on 2026-11-30, licence GPL-3. The CRAN description says it imports from Scopus, WoS, Dimensions, OpenAlex, Cochrane Library, Lens and PubMed, "performing bibliometric analysis and building networks for co-citation, coupling, scientific collaboration and co-word analysis" — [CRAN bibliometrix](https://cran.r-project.org/web/packages/bibliometrix/index.html)
- Imports include `contentanalysis (>= 1.1.0)`, `openalexR`, `pubmedR`, `rscopus`, `dimensionsR`, `igraph (>= 2.1.0)`, `ca` (correspondence analysis), `shiny` and `visNetwork`. The CRAN page also lists a third URL, `https://www.k-synth.com` — [CRAN bibliometrix](https://cran.r-project.org/web/packages/bibliometrix/index.html)
- Network types in `biblioNetwork()`: collaboration (authors, universities, countries); coupling (references/manuscripts, authors, sources, countries); co-occurrence (authors, sources, keywords, author keywords, titles, abstracts); co-citation — [bibliometrix R/biblioNetwork.R](https://github.com/massimoaria/bibliometrix/blob/master/R/biblioNetwork.R)
- Similarity normalisations available in `normalizeSimilarity()`/`networkPlot()`: "association", "jaccard", "inclusion", "salton", "equivalence". The default in `networkPlot()` is `normalize = NULL` (no normalisation). Biblioshiny defaults to Association — [R/networkPlot.R](https://github.com/massimoaria/bibliometrix/blob/master/R/networkPlot.R); [NEWS 5.6.0](https://github.com/massimoaria/bibliometrix/blob/master/NEWS.md)
- Clustering options: "none", "optimal", "louvain", "leiden", "infomap", "edge_betweenness", "walktrap", "spinglass", "leading_eigen", "fast_greedy". The default in `networkPlot()` is `cluster = "walktrap"`, and the default in `thematicMap()` is `cluster = "louvain"` — [R/networkPlot.R](https://github.com/massimoaria/bibliometrix/blob/master/R/networkPlot.R); [R/thematicMap.R](https://github.com/massimoaria/bibliometrix/blob/master/R/thematicMap.R)
- Leiden is called through `igraph::cluster_leiden` with `objective_function = "modularity"` and a **hard-coded `resolution = 0.75`** (networkPlot.R lines 514 and 549). With a seed, Louvain/Leiden run `n_runs = 10` times and the partition with the highest modularity is kept. The user cannot set the resolution — [R/networkPlot.R](https://github.com/massimoaria/bibliometrix/blob/master/R/networkPlot.R)
- `thematicMap()` defaults: `field = "ID"` (Keywords Plus), `n = 250` terms, `minfreq = 5` per thousand documents (at least 2), `community.repulsion = 0.5`, `cluster = "louvain"`, `seed = 1234`, `alpha = 0.5` — [R/thematicMap.R](https://github.com/massimoaria/bibliometrix/blob/master/R/thematicMap.R)
- Thematic map (strategic diagram): quadrants are motor themes (high density and centrality), niche (high density, low centrality), emerging/declining (low on both), and basic (high centrality, low density). The bibliometrix documentation states these limitations: "Each keyword is associated only with one theme. It is not possible to use themes for document categorization. It is not possible to jointly analyse meta-information" — [biblioshiny Knowledge Synthesis docs](https://bibliometrix.org/biblioshiny/biblioshiny3.html)
- `conceptualStructure()`: method "CA", "MCA" (default) or "MDS". `minDegree = 2`, `clust = "auto"`, `k.max = 5`, Porter stemming optional (default FALSE) — [R/conceptualStructure.R](https://github.com/massimoaria/bibliometrix/blob/master/R/conceptualStructure.R)
- `couplingMap()`: clusters coupling networks (documents, authors, sources) and labels clusters with terms from ID/DE/TI/AB, n-grams 1–4. Default `n = 500` — [R/couplingMap.R](https://github.com/massimoaria/bibliometrix/blob/master/R/couplingMap.R)
- Other analyses added in 2025–2026:
  - RPYS with detection of "Hot Papers", "Constant Performers", "Life Cycles" and "Sleeping Beauties" (5.1.0, 2025-07-15)
  - animated diachronic networks (5.1.0)
  - `lifeCycle()`, `applyCitationMatching()` and Author Bio Card (5.2.0, 2025-11-04)
  - a seed argument in `networkPlot()`, `thematicMap()` and `thematicEvolution()` (5.2.0)
  - a PRISMA flow-diagram module (5.3.0, 2026-04-10)
  - `plotThematicLayers()` and `dominancePlot()` (5.6.0)
  — [NEWS.md](https://github.com/massimoaria/bibliometrix/blob/master/NEWS.md)
- 5.6.0 replaced the lineage-strength method of `thematicEvolution()` with Aria, D'Aniello, Misuraca & Spano (2026, *J. Informetrics* 20:101877). The new lineage strength is `alpha * Inc_Weighted + (1 - alpha) * PageRankIndex`, with PageRank computed within each theme. Before this, themes were linked by plain keyword overlap — [NEWS.md 5.6.0](https://github.com/massimoaria/bibliometrix/blob/master/NEWS.md); [OpenAlex record, doi:10.1016/j.joi.2026.101877](https://api.openalex.org/works/doi:10.1016/j.joi.2026.101877)
- 5.6.0 also changed network computation. Before, a normalisation "used to drive only the layout, while the communities, their modularity and the PageRank of the nodes were computed on the raw counts". Now all of these are computed on the normalised network. So results from earlier versions are not comparable with 5.6.0 — [NEWS.md 5.6.0](https://github.com/massimoaria/bibliometrix/blob/master/NEWS.md)
- GUI drift: Biblioshiny 5.5.0 "offered no bibliographic coupling analysis" because the Clustering by Coupling page had been taken out of the sidebar. 5.6.0 restored it — [NEWS.md 5.6.0](https://github.com/massimoaria/bibliometrix/blob/master/NEWS.md)

#### VOSviewer (CWTS, Leiden University)
- Version history:
  - 1.6.22 (2026-12-05): support for the OpenAlex Query Language (OQL) API, plus better Scopus CSV support and more accurate Scopus/WoS matching
  - 1.6.21 (2026-06-12): OpenAlex API-key authentication, advanced search across titles, abstracts and full texts, OpenAlex keyword co-occurrence maps, "topic co-occurrence maps" replacing concept maps, better Europe PMC querying, native Apple Silicon
  - 1.6.20 (2023-10-31): better API-based maps and the new Scopus format
  - 1.6.19 (2023-01-23)
  - 1.6.18 (2022-01-24): OpenAlex, Europe PMC full-text queries, Semantic Scholar, Crossref ROR queries; Microsoft Academic dropped
  - 1.6.17 (2021-07-22): online map sharing, Lens files, VOSviewer JSON format
  — [vosviewer.com](https://www.vosviewer.com/)
- The homepage mentions no AI/LLM features and states no licence; it shows only a copyright line — [vosviewer.com](https://www.vosviewer.com/)
- Normalisation options are none, **association strength (default)**, fractionalization, and LinLog/modularity. The manual says of "no normalization": "We generally do not recommend this option" — [VOSviewer manual 1.6.20](https://www.vosviewer.com/documentation/Manual_VOSviewer_1.6.20.pdf)
- Layout and clustering are "a unified framework" (VOS layout plus VOS clustering), with references to van Eck et al. (2010), Waltman, van Eck & Noyons (2010), Waltman & van Eck (2013, smart local moving) and van Eck & Waltman (2014) — [manual 1.6.20](https://www.vosviewer.com/documentation/Manual_VOSviewer_1.6.20.pdf)
- Layout defaults: attraction = 2 always. Repulsion defaults to −1 for co-authorship maps of authors, 0 for keyword co-occurrence and document citation maps, and 1 otherwise. "For most purposes, our recommendation is to set the Attraction and Repulsion parameters to values of, respectively, 2 and 1" — [manual 1.6.20](https://www.vosviewer.com/documentation/Manual_VOSviewer_1.6.20.pdf)
- Clustering parameters: resolution ("higher value → more clusters"; "We recommend to try out different values for the Resolution parameter"), min. cluster size, merge small clusters (or discard them, leaving their items unassigned), random starts, iterations, random seed. The best of the random starts is kept as the final clustering — [manual 1.6.20](https://www.vosviewer.com/documentation/Manual_VOSviewer_1.6.20.pdf)
- Counting: "By default, full counting is used. The alternative is to use fractional counting" — [manual 1.6.20](https://www.vosviewer.com/documentation/Manual_VOSviewer_1.6.20.pdf)
- How text mining works:
  - Apache OpenNLP sentence detection and POS tagging.
  - A noun phrase is a sequence of nouns and adjectives ending in a noun. Only the longest such phrases count, and prepositions are not allowed, so "degrees of freedom" is never a term.
  - Plurals are reduced to singular.
  - By default, terms with fewer than 10 occurrences are excluded, and "40% of the terms are excluded based on their relevance score".
  - Text "is assumed to be in English. Other languages are not supported."
  — [manual 1.6.20](https://www.vosviewer.com/documentation/Manual_VOSviewer_1.6.20.pdf)
- On which clustering algorithm is used: the 1.6.20 manual cites the smart local moving algorithm (Waltman & van Eck 2013) and does not mention "Leiden". A secondary source says version 1.6.16 (2020-11-25) integrated v1.1.0 of the CWTS `networkanalysis` library, which implements Leiden — [search summary of VOSviewer version history](https://www.scribd.com/document/612414942/History); [CWTSLeiden/networkanalysis](https://github.com/CWTSLeiden/networkanalysis). That VOSviewer actually uses Leiden is **unconfirmed**.
- VOSviewer Online is a web version for sharing and embedding maps, and it is integrated into Dimensions — [vosviewer.com](https://www.vosviewer.com/). Its GitHub repo (MIT) has 149 stars; last release 1.2.4 on 2024-06-26, last push 2025-07-21 — [neesjanvaneck/VOSviewer-Online](https://github.com/neesjanvaneck/VOSviewer-Online)

#### CiteSpace (Chaomei Chen, Drexel)
- Latest release is CiteSpace 7.0.3, "New Release (11/15/2026)", for Windows 11 and Mac — [citespace.podia.com](https://citespace.podia.com)
- Licensing is paid:
  - Standard: US$65, one year, one computer
  - Intermediate: US$110
  - Advanced: US$155, two years, two computers
  - all non-transferable; "CiteSpace is made available as it is. Use it at your own risk."
  - No source-code licence is named — [citespace.podia.com](https://citespace.podia.com)
- Version line:
  - 6.4.R2 Advanced (build 2025-03-12): "cluster labeling and summarization with gpt-4o", with summaries citing specific citing articles — [search summary of citespace.podia.com](https://citespace.podia.com/citespace-standard)
  - 7.0.0 (Jan 2026): better performance on large networks and cluster summaries with newer LLMs, but "still an experiment version as a few key features are still under constructions"
  - 7.0.2 (Aug 2026): adapts to a changed Web of Science export format
  - Blog post of Aug 21, 2025: compares gpt-4o, gpt-4o-mini and deepseek-chat for cluster summaries
  — [CiteSpace blog](https://citespace.podia.com/blog)
- Core methods per the CiteSpace II paper (Chen 2006): Kleinberg's burst detection for research-front terms, and Freeman betweenness centrality to flag "pivotal points", over time-sliced co-citation networks — [Chen 2006, JASIST, doi:10.1002/asi.20317](https://doi.org/10.1002/asi.20317)
- Since version 4.0.R3, node selection by default uses the g-index, where "k can be any positive number" — [CiteSpace101: node selection](https://sites.google.com/site/citespace101/6-configure-a-citespace-run/6-4-node-selection). A user paper reports these as CiteSpace 6.3.R1 defaults: g-index k=25, LRF=2.5, L/N=10, LBY=5, e=1.0, with modularity Q and silhouette S as quality criteria (Q>0.8, S>0.8 used by those authors) — [arXiv 2411.19858](https://arxiv.org/pdf/2411.19858)
- Cluster labels come from the citing papers' terms and can be chosen by tf*idf, log-likelihood ratio (LLR) or mutual information. "tf*idf ... tend to represent the most salient aspect of a cluster, whereas those chosen by log-likelihood ratio tests and mutual information tend to reflect a unique aspect" — [Chen, Ibekwe-SanJuan & Hou 2010, arXiv:1002.1985](https://arxiv.org/pdf/1002.1985). A tutorial suggests aiming for "about 7~10 major clusters ... each ... high silhouette values (e.g. > 0.70)" — [CiteSpace101: interpret results](https://sites.google.com/site/citespace101/first-example/4-3-interpret-results)
- In mid-2025 a user reported that the Scopus converter failed on newer Scopus CSV exports. The developer attributed this to a changed format — [search summary, citespace.podia.com](https://citespace.podia.com/blog/18e7be16-762b-44cb-8395-59274d663985)

#### SciMAT (Univ. of Granada)
- Open source (GPLv3). Loads "ISI Web of Knowledge format and RIS format".
  - Similarity measures: Association Strength, Equivalence Index, Inclusion Index, Jaccard, Salton's cosine.
  - Clustering: Simple Centers Algorithm plus single-, complete-, average- and sum-linkage.
  - Visualisations: strategic diagram, overlapping map, evolution map.
  - Performance measures: h-index and others.
  - The website shows "Copyright © 2016" and gives no release or maintenance information.
  — [sci2s.ugr.es/scimat](https://sci2s.ugr.es/scimat/)

#### CitNetExplorer (CWTS)
- Web of Science only: "citation networks to be imported directly from the Web of Science database". Supports drill-down and clustering of publications. Known issue: null-pointer exceptions with some WoS files (workaround: exclude "early access" records). The page gives no version or maintenance date — [citnetexplorer.nl](https://www.citnetexplorer.nl/)

#### Sci2 Tool (Indiana University CNS)
- The Sci2 domain is "no longer hosted at Indiana University". Only an Archive-It copy remains: [archived site](https://wayback.archive-it.org/219/https://sci2.cns.iu.edu/) — [sci2.cns.iu.edu](https://sci2.cns.iu.edu/user/index.php)

#### HistCite / historiography
- A search summary reports that Clarivate states HistCite is no longer in active development or supported — [Wikipedia: HistCite](https://en.wikipedia.org/wiki/Histcite) (Clarivate statement not opened directly).
- Using Scopus data in HistCite required converting it with CRExplorer (2017) — [Leydesdorff, Thor & Bornmann 2017, EPI](https://doi.org/10.3145/epi.2017.jul.10). Historiographs are now also produced by bibliometrix (`histNetwork()`) — [R/histNetwork.R](https://github.com/massimoaria/bibliometrix/blob/master/R/histNetwork.R)

#### Gephi and Pajek (general network tools used for bibliometrics)
- Gephi Desktop v0.11.4 was released 2026-11-01 (0.11.2 in May 2026, 0.11.3 in Sep 2026), GPL-3.0, 6,728 GitHub stars — [gephi/gephi releases](https://github.com/gephi/gephi/releases). Gephi Lite (browser) 1.1.2 was released 2026-11-18, GPL-3.0, 362 stars — [gephi/gephi-lite](https://github.com/gephi/gephi-lite). The Gephi Desktop page says the tool has been in "beta" for more than a decade — [gephi.org/desktop](https://gephi.org/desktop)
- Gephi's ForceAtlas2 layout paper (Jacomy et al. 2014) is the standard layout reference: 3,666 OpenAlex citations — [OpenAlex](https://api.openalex.org/works/doi:10.1371/journal.pone.0098679)
- Pajek: the official site (mrvar.fdv.uni-lj.si/pajek) returned an expired TLS certificate on 2026-12-10, so I could not verify its version or licence. The 1999 Pajek paper has 877 OpenAlex citations and the 2016 overview paper 252 — [OpenAlex: Mrvar & Batagelj 2016](https://api.openalex.org/works/doi:10.1186/s40294-016-0017-8)

#### Python libraries
- **pybibx** (v5.9.5 on PyPI, last upload 2026-06-21; GitHub licence field "NOASSERTION", PyPI says "GNU"). Inputs:
  - Scopus (.bib/.csv), WoS (.bib), PubMed (.txt), and OpenAlex (API JSON and web CSV); `compare_sources()` compares databases.
  
  Capabilities:
  - co-citation and coupling similarity
  - main path (SPC, SPLC, SPNP)
  - burst detection
  - RPYS
  - sleeping beauties
  - disruption index
  - hubs/authorities
  - BERTopic topic modelling
  - W2V and sentence embeddings
  - PEGASUS/BERT summarisation
  - "Ask chatGPT"/"Ask Gemini" interpretation of plots
  - a no-code web app (`pybibx.web_app()`)
  — [Valdecy/pybibx README](https://github.com/Valdecy/pybibx); [pybibx on PyPI](https://pypi.org/project/pybibx/). Paper: Pereira, Basilio & Santos (2025), *Data Technologies and Applications* 59(2):302–337 — [doi:10.1108/DTA-08-2023-0461](https://doi.org/10.1108/DTA-08-2023-0461)
- **litstudy** (NLeSC, Apache-2.0):
  - sources: Scopus, Semantic Scholar, Crossref, DBLP, arXiv, IEEE, Springer, plus CSV/BibTeX/RIS files
  - functions: filter, deduplicate, statistics, bibliographic networks, NLP topic discovery, all from Jupyter
  - last release v1.0.6 on 2023-10-05; last push 2025-05-27
  — [NLeSC/litstudy](https://github.com/NLeSC/litstudy)
- **metaknowledge** (UWNETLAB, GPL-2.0): last release 3.4.1 on 2020-11-03, last push 2022-06-09 — effectively dormant — [UWNETLAB/metaknowledge](https://github.com/UWNETLAB/metaknowledge); [PyPI](https://pypi.org/project/metaknowledge/)
- **Biblium** (L. Umek; new):
  - Python library with a desktop GUI
  - reads Scopus, WoS, OpenAlex, PubMed, Dimensions, Lens and COBISS
  - published in *Scientometrics* 2026 (doi:10.1007/s11192-026-05636-8, as cited on PyPI)
  
  Its preprint says it replicates bibliometrix core functions and adds group-based comparative analysis with statistical tests. It claims "100% agreement with consensus values across 30 compared metrics" against five Python libraries (preprint claim) — [Biblium on PyPI](https://pypi.org/project/biblium/); [preprint](https://sciety.org/articles/activity/10.21203/rs.3.rs-8633785/v1)
- **pyBiblioNet** (2025): "a Python library for a comprehensive network-based bibliometric analysis", *Scientometrics*; 9 OpenAlex citations — [doi:10.1007/s11192-025-05458-0](https://doi.org/10.1007/s11192-025-05458-0)
- **bibliometrix-python** port (PRAISELab-PicusLab): 5 stars, last push 2026-03-08 — [GitHub](https://github.com/PRAISELab-PicusLab/bibliometrix-python). **ScientoPy** (MIT): 95 stars, last push 2026-11-19 — [GitHub](https://github.com/jpruiz84/ScientoPy)

#### OpenAlex client workflows (openalexR, pyalex)
- openalexR v3.1.2 (2026-10-13), 152 stars, rOpenSci; paper in *The R Journal* (2024) — [ropensci/openalexR](https://github.com/ropensci/openalexR); [doi:10.32614/RJ-2023-089](https://doi.org/10.32614/RJ-2023-089)
- pyalex v0.21 (2026-02-23), MIT, 436 stars — [J535D165/pyalex](https://github.com/J535D165/pyalex)
- Change in OpenAlex access: API keys required from 13 Feb 2026 — [openalex-users announcement](https://groups.google.com/g/openalex-users/c/rI1GIAySpVQ). The free key now allows "$1 of API usage per day". Paid plans: Member $5,000/yr, Member+ $10,000/yr, Partner from $20,000/yr. The full snapshot stays free, refreshed quarterly; daily sync is paid. Page last updated 29 Nov 2026 — [OpenAlex pricing](https://help.openalex.org/access/pricing/)
- OpenAlex publishes an "API Guide for LLMs" — [docs.openalex.org](https://docs.openalex.org/api-guide-for-llms)

#### CWTS tools beyond VOSviewer
- `networkanalysis` (Java; Leiden/Louvain clustering and VOS layout), MIT, 157 stars, last release 1.3.0 on 2023-08-19 — [CWTSLeiden/networkanalysis](https://github.com/CWTSLeiden/networkanalysis)
- Leiden Ranking Open Edition (first released Jan 2024) is built on OpenAlex. Its new publication-level classification assigns each publication to one of 4,521 micro-level fields — [Leiden Madtrics](https://www.leidenmadtrics.nl/articles/introducing-the-leiden-ranking-open-edition); [open.leidenranking.com fields](https://open.leidenranking.com/information/fields)

#### Commercial analytics
- **SciVal (Elsevier)**:
  - Scopus publications from 1996 on are clustered into Topics and Topic Clusters "using direct citation analysis (as opposed to co-citation analysis)"; each document belongs to exactly one Topic
  - roughly 94,000–96,000 Topics in about 1,500 Topic Clusters (figures differ across Elsevier pages)
  - "In May 2024 we launched a new updated set of Topics and Topic Clusters"
  - Prominence combines citations, Scopus views and CiteScore and "does not signify 'Importance'"
  — [SciVal Topics](https://www.elsevier.com/products/scival/overview/topics); [SciVal Topics FAQ](https://www.elsevier.support/scival/answer/scival-topics-faqs)
- **InCites Citation Topics (Clarivate, built with CWTS)**:
  - three levels: 10 macro, 326 meso, about 2,444–2,488 micro topics
  - micro-topics are "algorithmically labeled with their most significant keyword"
  - updated monthly, fully re-clustered yearly
  - about 75% of documents from 1980 on are assigned to a topic
  - help pages say the full methodology "has yet to be published"
  — [InCites help: Citation Topics](https://incites.help.clarivate.com/Content/Research-Areas/citation-topics.htm)
- **Web of Science Research Assistant**: conversational, "agentic AI-powered workflow" with an AI-agent literature review guide — [Clarivate blog](https://clarivate.com/academia-government/blog/advancing-research-with-ai-new-features-in-the-web-of-science-research-assistant/). **Scopus AI** offers summaries, concept maps, emerging trends and a later "Deep Research" feature — [SMU Library](https://library.smu.edu.sg/topics-insights/scopus-ai-now-available); [Karlstad Univ.](https://www.kau.se/en/news/explore-ai-tools-scopus-and-web-science)
- **The Lens**: free, anonymous access and export; analytics dashboards; links scholarly works to patents; scholarly and patent APIs — [Syracuse Lens guide](https://researchguides.library.syr.edu/lensguide/use). **Dimensions** has VOSviewer Online built in for co-authorship and citation networks — [vosviewer.com](https://www.vosviewer.com/)

#### Leximancer (text analytics; the target of Track A)
- Commercial. Capterra lists "Starting Price: A$750.00, Flat Rate" (aggregator; other Capterra listings disagree) — [Capterra](https://www.capterra.com/p/205199/Leximancer/). A 2020 CAQDAS review describes automatic "concept seeds" built from word frequency and correlation, with adjustable thresholds — [Surrey CAQDAS review](https://www.surrey.ac.uk/sites/default/files/2020-12/cnp-leximancer-5-review.pdf)

### Inferences
- The tools label the same family of analyses differently. bibliometrix exposes five normalisations and nine community-detection algorithms, but its defaults (Walktrap in `networkPlot`, Louvain in `thematicMap`, a fixed Leiden resolution of 0.75) differ between functions and are mostly invisible in the GUI. VOSviewer exposes resolution and seed, but you can only explore resolution by hand.
- Main-path analysis (SPC/SPLC/SPNP) is available in pybibx and Pajek. In this review it is missing from bibliometrix, VOSviewer and CiteSpace (absence inferred from the feature lists examined; not exhaustively verified).
- All the leading tools now attach LLM summaries (bibliometrix Gemini/OpenRouter, CiteSpace gpt-4o/newer, pybibx ChatGPT/Gemini). None of them does schema-validated structured extraction per paper.

### Gaps
- Could not open the full text of Moral-Muñoz et al. (2020), so per-tool limitation tables are not reproduced; only abstract claims are available (see Q4).
- Could not confirm which clustering algorithm VOSviewer 1.6.22 uses (Leiden vs. SLM) from a primary source.
- Pajek's current version and licence could not be verified (site certificate expired). The status of BibExcel (Persson) was not verified.
- Found no primary technical documentation on Leximancer's algorithm newer than 2020.

---

## 2. Data inputs and outputs (databases and export formats)

### Takeaway
bibliometrix and VOSviewer cover the most sources (WoS, Scopus, Dimensions, Lens, PubMed, OpenAlex; VOSviewer adds Crossref, Europe PMC, Semantic Scholar, OpenCitations and Wikidata APIs). The legacy tools stay WoS-centric (CitNetExplorer WoS only; SciMAT WoS/RIS). Format churn is constant: new Scopus CSV layout (2023–2025), new WoS export (2026), new OpenAlex CSV, OpenAlex API keys (2026). Every tool has had to issue repeated fixes.

### Cited Findings
- bibliometrix imports Scopus, WoS, Dimensions, OpenAlex, Cochrane, Lens and PubMed — [CRAN](https://cran.r-project.org/web/packages/bibliometrix/index.html).
  - 5.2.0 "Removed API support for Dimensions.ai", added an API search/download menu for OpenAlex and PubMed, and supported the new Scopus CSV format.
  - 5.5.0 added the new OpenAlex web-export CSV and OpenAlex enrichment by Work ID.
  - `mergeDbSources()` blanks `CR` when it merges different databases, "deliberate — each database writes its references in its own format".
  - A Lens.org export "never carries the addresses", so country analyses fail.
  — [NEWS.md](https://github.com/massimoaria/bibliometrix/blob/master/NEWS.md)
- VOSviewer reads:
  - APIs: OpenAlex, Crossref, Europe PMC, Semantic Scholar, the OpenCitations Corpus (OCC), COCI, Wikidata
  - files: WoS, Scopus, Dimensions, Lens, PubMed
  - reference managers: RIS, EndNote, RefWorks
  
  Network files can be saved as VOSviewer JSON, GML or Pajek. "Data exported from PubMed cannot be used for identifying citation, bibliographic coupling, and co-citation links." Export caps cited in the manual (2023): WoS 500, Scopus 2,000, Dimensions free 2,500, Lens 50,000, PubMed 10,000 records per export — [manual 1.6.20](https://www.vosviewer.com/documentation/Manual_VOSviewer_1.6.20.pdf)
- Moral-Muñoz et al. (2020): "The number of exportable records is between 500 and 50,000" across databases, and databases "have been developed for a different purpose" — [EPI abstract](https://revista.profesionaldelainformacion.com/index.php/EPI/article/view/epi.2020.ene.03)
- pybibx reads Scopus (.bib/.csv), WoS (.bib), PubMed (.txt; no references) and OpenAlex (API JSON/CSV) — [pybibx README](https://github.com/Valdecy/pybibx)
- CiteSpace 7.0.2 (Aug 2026) "accommodates this change" in the WoS export format — [CiteSpace blog](https://citespace.podia.com/blog)
- CitNetExplorer accepts WoS only — [citnetexplorer.nl](https://www.citnetexplorer.nl/). SciMAT accepts WoS and RIS — [SciMAT](https://sci2s.ugr.es/scimat/)
- Output formats: Gephi and VOSviewer interoperate through GML/Pajek files — [manual 1.6.20](https://www.vosviewer.com/documentation/Manual_VOSviewer_1.6.20.pdf). Biblioshiny exports the filtered collection and an "Add to report" Excel report, and 5.5.0 removed the need for pandoc when exporting plots — [NEWS.md](https://github.com/massimoaria/bibliometrix/blob/master/NEWS.md)

### Inferences
- Tools that rely on vendor export formats keep breaking as those formats change. Tools that normalise every source into one internal schema should absorb these changes more cheaply. (Inference: bibliometrix uses an internal WoS-tag data frame, which is a de facto schema.)
- The 2026 OpenAlex pricing model ($1/day free) makes reproducibility of API-based workflows depend on caching or snapshots.

### Gaps
- Did not verify GraphML/GEXF export support in bibliometrix or CiteSpace from primary docs.
- Did not verify the current WoS per-export record cap (the manual's 500 figure dates from 2023).

---

## 3. Adoption numbers (with dates)

### Takeaway
VOSviewer and bibliometrix dominate by citations: each software paper has more than 24,000 OpenAlex citations. bibliometrix CRAN downloads grew about 6.7× from 2019 to 2025. Among Python tools, only the OpenAlex client pyalex sees heavy use (about 45k downloads a month). Bibliometric-analysis libraries (pybibx, litstudy, metaknowledge) get only about 140–280 downloads a month.

### Cited Findings
- **OpenAlex citation counts (accessed 2026-12-10):**
  - van Eck & Waltman 2010, VOSviewer: **29,287** — [OpenAlex](https://api.openalex.org/works/doi:10.1007/s11192-009-0146-3)
  - Aria & Cuccurullo 2017, bibliometrix: **24,120** — [OpenAlex](https://api.openalex.org/works/doi:10.1016/j.joi.2017.08.007)
  - Donthu et al. 2021, "How to conduct a bibliometric analysis": 23,521 — [OpenAlex](https://api.openalex.org/works/doi:10.1016/j.jbusres.2021.04.070)
  - Bastian et al. 2009, Gephi: 12,753 — [OpenAlex](https://api.openalex.org/works/doi:10.1609/icwsm.v3i1.13937)
  - Zupic & Čater 2015, ORM: 11,545 — [OpenAlex](https://api.openalex.org/works/doi:10.1177/1094428114562629)
  - Chen 2006, CiteSpace II: **7,653** — [OpenAlex](https://api.openalex.org/works/doi:10.1002/asi.20317). The developer reports "10,000+ citations" (blog post of Oct 2026, likely Google Scholar) — [CiteSpace blog](https://citespace.podia.com/blog)
  - Traag et al. 2019, Leiden algorithm: 7,244 — [OpenAlex](https://api.openalex.org/works/doi:10.1038/s41598-019-41695-z)
  - Cobo et al. 2011, JASIST tool comparison: 4,397 — [OpenAlex](https://api.openalex.org/works/doi:10.1002/asi.21525)
  - Chen 2004, PNAS: 3,050 — [OpenAlex](https://api.openalex.org/works/doi:10.1073/pnas.0307513100)
  - Waltman, van Eck & Noyons 2010, unified mapping and clustering: 2,936 — [OpenAlex](https://api.openalex.org/works/doi:10.1016/j.joi.2010.07.002)
  - Moral-Muñoz et al. 2020: 2,594 — [OpenAlex](https://api.openalex.org/works/doi:10.3145/epi.2020.ene.03)
  - SciMAT 2012: 1,648 — [OpenAlex](https://api.openalex.org/works/doi:10.1002/asi.22688)
  - CitNetExplorer 2014: 826 — [OpenAlex](https://api.openalex.org/works/doi:10.1016/j.joi.2014.07.006)
  - PyBibX 2025: 141 — [OpenAlex](https://api.openalex.org/works/doi:10.1108/dta-08-2023-0461)
  - openalexR 2024: 117 — [OpenAlex](https://api.openalex.org/works/doi:10.32614/rj-2023-089)
  - litstudy 2022: 59 — [OpenAlex](https://api.openalex.org/works/doi:10.1016/j.softx.2022.101207)
- **CRAN downloads (cranlogs; covers the Posit/RStudio CRAN mirror only; accessed 2026-12-10):**
  - bibliometrix:
    - 2019: 57,408
    - 2020: 72,241
    - 2021: 87,827
    - 2022: 123,876
    - 2023: 190,781
    - 2024: 264,766
    - 2025: 386,914
    - 12 months to 2026-11-30: **439,435**
    - all time 2016-01-01 to 2026-12-09: **1,696,216**
    - last 30 days (2026-11-10 to 2026-12-09): 36,197
    
    — [cranlogs API](https://cranlogs.r-pkg.org/downloads/total/2025-12-01:2026-11-30/bibliometrix)
  - openalexR: 190,086 in the 12 months to 2026-11-30, 471,428 all time — [cranlogs](https://cranlogs.r-pkg.org/downloads/total/2025-12-01:2026-11-30/openalexR)
  - bibliometrixData: 165,497 in the 12 months to 2026-11-30 — [cranlogs](https://cranlogs.r-pkg.org/downloads/total/2025-12-01:2026-11-30/bibliometrixData)
- **PyPI downloads, last month (pypistats, accessed 2026-12-10):**
  - pyalex 44,689 — [pypistats](https://pypistats.org/packages/pyalex)
  - pybibx 277 — [pypistats](https://pypistats.org/packages/pybibx)
  - litstudy 157 — [pypistats](https://pypistats.org/packages/litstudy)
  - metaknowledge 138 — [pypistats](https://pypistats.org/packages/metaknowledge)
- **GitHub stars (accessed 2026-12-10):**
  - Gephi 6,728
  - bibliometrix 686 (176 forks; last push 2026-12-06)
  - pyalex 436
  - Gephi Lite 362
  - litstudy 229
  - Open Knowledge Maps Headstart 228
  - pybibx 226
  - metaknowledge 182
  - networkanalysis 157
  - openalexR 152
  - VOSviewer-Online 149
  
  — [gephi](https://github.com/gephi/gephi), [bibliometrix](https://github.com/massimoaria/bibliometrix), [pyalex](https://github.com/J535D165/pyalex), [gephi-lite](https://github.com/gephi/gephi-lite), [litstudy](https://github.com/NLeSC/litstudy), [Headstart](https://github.com/OpenKnowledgeMaps/Headstart), [pybibx](https://github.com/Valdecy/pybibx), [metaknowledge](https://github.com/UWNETLAB/metaknowledge), [networkanalysis](https://github.com/CWTSLeiden/networkanalysis), [openalexR](https://github.com/ropensci/openalexR), [VOSviewer-Online](https://github.com/neesjanvaneck/VOSviewer-Online). VOSviewer desktop and CiteSpace have no public source repositories (none found).
- **Usage shares in published reviews:**
  - Omer & Dong (2025, *Publications* 13(3):40) studied the 25 most-cited reviews in each of two groups (Scopus, 2015–2024).
    - VOSviewer: 10/25 in both groups
    - Gephi: 6 (China-affiliated) vs 11 (non-China)
    - BibExcel: 4 vs 7
    - bibliometrix: 5 (non-China)
    - CiteSpace: 7 (China)
    
    — [MDPI Publications](https://mdpi.com/2304-6775/13/3/40)
  - A 2022 SMU Library Scopus count of business/management reviews: VOSviewer 98, CiteSpace 82, Publish or Perish 21, Bibliometrix/Biblioshiny 19 (rough indicator) — [SMU Library](https://library.smu.edu.sg/topics-insights/bibliometric-reviews-business-management-accounting-and-tools-used)
  - Tomaszewski (2023, *Scientometrics*) analysed 2,882 WoS research articles citing eight bibliometric software tools, 2010–2021 — [Springer](https://link.springer.com/doi/10.1007/s11192-023-04725-2)

### Inferences
- bibliometrix downloads grew about 13.6% year on year from 2025 to the 12 months ending Nov 2026, slower than the 46% of 2024→2025. That suggests the market is maturing.
- A new Python entrant competes on transparency and depth, not reach. pybibx has about 0.06% of bibliometrix's monthly downloads.

### Gaps
- Found no authoritative, current share of all bibliometric studies by tool. The numbers above are small samples or rough counts.
- Did not obtain VOSviewer download counts (CWTS does not publish them on the homepage) or CiteSpace licence sales.

---

## 4. Documented criticisms in the methodological literature

### Takeaway
Criticism has two strands. (a) The "flood" of formulaic bibliometric reviews: low conceptual depth, duplicated studies, poor reporting. This produced three reporting guidelines (BIBLIO 2023, PRIBA, GLOBAL 2026). (b) Method-level concerns: results that depend on thresholds, resolution, method choice and software version, plus little validation of clusters. Tools themselves document version-to-version changes that change results.

### Cited Findings
- Repiso & Cabezas-Clavijo criticise the indiscriminate rise of low-quality, "quick and dirty" bibliometric studies. They argue bibliometrics is "a highly specialised field" and propose a complexity framework — [Revista Panamericana de Comunicación](https://revistas.up.edu.mx/rpc/article/view/3419)
- Hallinger & Narong (2026, *Educ. Assess. Eval. Account.*, doi:10.1007/s11092-026-09492-1) reviewed 1,873 Scopus-indexed bibliometric reviews of educational research (to 2024). In a sample of 60, many "failed to realize their potential due to persistent methodological weaknesses and a lack of conceptual depth". They also found many reviews on the same topic with similar methods and time span "without cross-referencing" — [Mahidol repository](https://repository.li.mahidol.ac.th/handle/123456789/117025)
- Software versions are rarely reported. Only 24% (China-affiliated) and 20% (non-China) of top-cited reviews reported a software version. Thresholds were reported in 60% and 76%. The authors also say different versions of VOSviewer or CiteSpace "can produce different visualizations or clusters". Cited tool limitations include difficulty merging synonymous keywords, database compatibility, file-format constraints and steep learning curves — [Omer & Dong 2025](https://mdpi.com/2304-6775/13/3/40)
- Stephen et al. (2025) analysed 182 peer reviews (968 comments) of 85 bibliometric studies and derived 49 reporting recommendations. These cover 60–80% of GLOBAL/PRIBA/BIBLIO items, while the guidelines cover only 45–65% of the recommendations — [arXiv:2508.16276](https://arxiv.org/abs/2508.16276)
- GLOBAL guideline (arXiv, 28 Oct 2026): 28 items plus an Elaboration and Explanation document, built by a two-round modified Delphi following EQUATOR — [arXiv:2610.38748](https://arxiv.org/abs/2610.38748). BIBLIO (Montazeri et al., *Systematic Reviews*, Dec 2023) has 20 items for biomedical bibliometric reviews — [EQUATOR](https://www.equator-network.org/reporting-guidelines/preliminary-guideline-for-reporting-bibliometric-reviews-of-the-biomedical-literature-biblio-a-minimum-requirements/)
- "Same data—different results?" (*Scientometrics* 111, 2017 special issue). Different methods applied to 111,616 astronomy papers yielded different but each defensible structures. A hybrid coupling-plus-text clustering "did not show a strong similarity with other approaches" and offered "its own unique perspective" — [Gläser, Glänzel & Scharnhorst 2017, doi:10.1007/s11192-017-2296-z](https://link.springer.com/doi/10.1007/s11192-017-2296-z); follow-ups on validity (Held, Laudel & Gläser 2021, "Challenges to the validity of topic reconstruction", *Scientometrics* 126(5):4511–4536) — [IDEAS listing](https://ideas.repec.org/a/spr/scient/v111y2017i2d10.1007_s11192-017-2296-z.html)
- Xie & Waltman (2025, *Scientometrics* 130(5):2497–2522) compare topic modelling and citation-based clustering on cardiovascular research, to help users choose between them — [arXiv:2309.06160](https://arxiv.org/abs/2309.06160). A library summary citing them notes that citation-based topics (SciVal) may group papers "simply because they cite each other, not because they share a coherent theme" — [HKU Scholarly Communication blog](https://blog-sc.hku.hk/?p=2704)
- Sample size: Rogers, Szomszor & Adams (2020) ask whether a "practical" minimum sample size can be set, given skewed citation distributions; their example used samples of about 100 — [doi:10.1007/s11192-020-03647-7](https://link.springer.com/10.1007/s11192-020-03647-7)
- Thematic-map semantics are fragile. Sources disagree on what centrality and density mean (e.g., "isolated themes ... high centrality" in one review vs the Callon reading of high density and low centrality). bibliometrix's own documentation lists the map's structural limitations — [search summary citing arXiv 2603.06436](https://arxiv.org/html/2603.06436v1); [biblioshiny docs](https://bibliometrix.org/biblioshiny/biblioshiny3.html)
- Defaults and versions change results, as the tools' own changelogs show:
  - bibliometrix 5.6.0 moved community detection and PageRank onto normalised networks ("more stable networks with higher modularity")
  - it changed the thematic-evolution metric
  - it fixed `networkPlot()` reporting "the true modularity" and documents being assigned to clusters
  
  — [NEWS.md](https://github.com/massimoaria/bibliometrix/blob/master/NEWS.md). The VOSviewer manual asks users to "try out different values" of resolution and to explore how the 40% relevance cutoff changes the map, without saying how to report this — [manual 1.6.20](https://www.vosviewer.com/documentation/Manual_VOSviewer_1.6.20.pdf)
- LLM features hallucinate. bibliometrix 5.6.0 says Biblio AI "could cite publications that are not in the collection" because the prompt passed only short reference IDs, "so the model filled the missing content from its own memory" — [NEWS.md 5.6.0](https://github.com/massimoaria/bibliometrix/blob/master/NEWS.md)
- Black-box commercial classifications: InCites Citation Topics methodology "has yet to be published" — [InCites help](https://incites.help.clarivate.com/Content/Research-Areas/citation-topics.htm). SciVal Prominence "does not signify 'Importance'" — [SciVal Topics](https://www.elsevier.com/products/scival/overview/topics)

### Inferences
- Reproducibility of GUI workflows is weak by construction. Biblioshiny, VOSviewer and CiteSpace record no parameter log that a reader can re-run. Version reporting is around 20%. Results shift between versions. (Synthesis of the findings above; I found no single paper that measures GUI irreproducibility directly.)
- No mainstream tool helps users meet GLOBAL/BIBLIO. A tool that emits a filled reporting checklist (sources, query dates, versions, thresholds, seeds) would address the most frequent reviewer complaints.

### Gaps
- I found no peer-reviewed paper devoted only to the misuse of Callon strategic diagrams in 2022–2026. The criticism exists mostly as scattered remarks.
- I did not obtain the item list of GLOBAL, or Stephen et al.'s ranked list of most-missing items, from the full texts.
- Leximancer: found no recent (2024–2026) peer-reviewed critique of its opacity.

---

## 5. Literature-discovery tools (Connected Papers, Litmaps, ResearchRabbit, Inciteful, Semantic Scholar, Open Knowledge Maps)

### Takeaway
Discovery tools rank and visualise papers near a set of seed papers using co-citation, coupling, PageRank or embeddings. They mostly rely on open metadata (Semantic Scholar, OpenAlex, Crossref). They are fast, but they are not designed for rigorous reviews: their algorithms are partly undocumented, their outputs are not reproducible, they cap the number of papers, and advanced filters are paywalled.

### Cited Findings
- **Connected Papers**:
  - its similarity metric is "based on the concepts of Co-citation and Bibliographic Coupling"
  - data come from the Semantic Scholar corpus, shown as a force-directed graph
  - "prior" and "derivative" lists use plain citation links
  - "the exact algorithm ... is not clear"
  - coverage gaps for monographs and textbooks
  
  — [Connected Papers about](https://www.connectedpapers.com/about); [Medium announcement](https://medium.com/connectedpapers/announcing-connected-papers-a-visual-tool-for-researchers-to-find-and-explore-academic-papers-89146a54c7d4); [LMU LibGuide](https://libguides.lmu.edu/AIresearchtools/CP)
- **Litmaps**: candidate papers are ranked by the number of citation connections to the project. A "similar text" mode uses GenAI over titles and abstracts. Data come from Crossref, Semantic Scholar and OpenAlex (per third-party guides). "Citation mapping tools rely highly on open metadata" — [Bristol LibGuide](https://bristol.libguides.com/ai-and-the-library/citation-network-tools); [HKU blog](https://blog-sc.hku.hk/?p=3264); [UCL guide](https://library-guides.ucl.ac.uk/research-metrics/citation-network-tools)
- **ResearchRabbit**:
  - Litmaps announced it had acquired ResearchRabbit on 8 May 2025 (ResearchRabbit calls it a partnership) — [IT Brief NZ](https://itbrief.co.nz/story/litmaps-acquires-researchrabbit-raises-1-million-for-ai); [ResearchRabbit release](https://www.researchrabbit.ai/announcement-researchrabbit-release-2025)
  - The relaunch (Oct 2025) added "Similar" recommendations, likely embedding-based ("It's challenging to be 100% certain about their underlying algorithms").
  - Free tier: 50 input papers and one project. Premium: 300 papers and filters including retraction exclusion.
  - Zotero two-way sync was missing at relaunch.
  - Going back in the "rabbit hole" wipes later iterations, which hampers documenting search steps.
  - The reviewer recommends citationchaser as the most transparent option for systematic reviews.
  
  — [Aaron Tay, 2 Nov 2025](https://aarontay.substack.com/p/researchrabbits-2025-revamp-iterative)
- **Inciteful**:
  - free; built on OpenAlex (one paper also lists Semantic Scholar, Crossref and OpenCitations)
  - "Similar" uses Adamic/Adar-weighted bibliographic coupling; "Important" uses PageRank within the local network (biased toward older, highly cited papers)
  - Literature Connector finds undirected citation paths between two papers
  - inciteful.xyz now redirects to incitefulmed.com/academic (observed 2026-12-10)
  - offered as a remote MCP server for AI assistants
  
  — [ISTL article](https://journals.library.ualberta.ca/istl/index.php/istl/article/view/2974); [HKUST Library](https://library.hkust.edu.hk/sc/inciteful/); [MCP listing](https://mcpservers.org/servers/incitefulmed-com-academic-mcp)
- **Semantic Scholar Research Feeds**: an adaptive recommender that uses a contrastively trained paper-embedding model to find papers similar to those in each Library folder, with relevance feedback — [Semantic Scholar FAQ](https://www.semanticscholar.org/faq/what-are-research-feeds). SPECTER embeds titles and abstracts with SciBERT, trained with a citation-informed triplet loss — [SPECTER, arXiv:2004.07180](https://arxiv.org/pdf/2004.07180)
- **Open Knowledge Maps**:
  - each map uses "the top 100 resources" from BASE or PubMed
  - builds "a word co-occurrence matrix between articles" from titles, abstracts, authors, journals and subject keywords
  - then applies "clustering and ordination algorithms"
  - area labels are TF-IDF-ranked subject keywords
  - open source (Headstart, MIT); content under CC BY 4.0
  - acknowledged limits: "we may still miss important resources", and correct language metadata exists "for a minority of resources"
  
  — [OKM FAQ](https://openknowledgemaps.org/faq); [Headstart](https://github.com/OpenKnowledgeMaps/Headstart)

### Inferences
- Of these, only Open Knowledge Maps is open source. Only Inciteful documents its ranking metrics in its own materials (Adamic/Adar, PageRank). None exports a parameterised, re-runnable record of how a set of papers was assembled.
- The trend is toward embedding-based "similar" recommendations (ResearchRabbit 2025, Litmaps "similar text", Semantic Scholar) and toward agent access (Inciteful MCP).

### Gaps
- Could not retrieve Connected Papers' current pricing or free-tier graph limits from a primary source.
- No primary documentation for Litmaps' data sources or ResearchRabbit's 2025 algorithm.

---

## 6. What is new in 2024–2026

### Takeaway
2024–2026 brought three shifts. OpenAlex became the default open data source, now behind API keys and a usage budget. LLM summaries were bolted onto the main tools (Biblio AI, CiteSpace GPT summaries, pybibx, WoS Research Assistant, Scopus AI). The leading tools also made method revisions that change results (bibliometrix 5.6.0 networks and thematic evolution, CiteSpace 7.0).

### Cited Findings
- **bibliometrix**:
  - Biblio AI assistant (5.0.0)
  - Gemini 2.5 models (5.1.0)
  - AI article summaries, OpenAlex/PubMed API search, Content Analysis menu (`contentanalysis` package), Life Cycle analysis and seed parameters (5.2.0, Nov 2025)
  - async AI calls via Gemini and OpenRouter, AI summary button, PRISMA flow-diagram module, OpenAlex API-key panel (5.3.0, Apr 2026)
  - Gemini 3.5 Flash Lite default and OpenAlex exact-match search (5.5.0)
  - normalised-network communities, new thematic-evolution lineage metric, `plotThematicLayers()`, and Biblio AI citation rules against hallucination (5.6.0, 30 Nov 2026)
  
  — [NEWS.md](https://github.com/massimoaria/bibliometrix/blob/master/NEWS.md)
- **VOSviewer**: 1.6.21 (Jun 2026) OpenAlex API keys, full-text search and topic maps. 1.6.22 (5 Dec 2026) OpenAlex Query Language — [vosviewer.com](https://www.vosviewer.com/)
- **CiteSpace**: GPT-4o cluster labelling and summarisation (6.4.R2, Mar 2025). 7.0.x line (Jan–Nov 2026) with newer LLMs and larger networks, "still an experiment version" — [CiteSpace blog](https://citespace.podia.com/blog)
- **OpenAlex**: API keys mandatory from 13 Feb 2026 — [announcement](https://groups.google.com/g/openalex-users/c/rI1GIAySpVQ). Usage-based pricing with $1/day free — [pricing](https://help.openalex.org/access/pricing/). CWTS Leiden Ranking Open Edition (2024–2025) built on OpenAlex, with a 4,521-field classification — [Leiden Madtrics](https://www.leidenmadtrics.nl/articles/introducing-the-leiden-ranking-open-edition)
- **New Python tools**: Biblium (Scientometrics 2026) — [PyPI](https://pypi.org/project/biblium/); pyBiblioNet (2025) — [doi](https://doi.org/10.1007/s11192-025-05458-0); pybibx 5.9.x web app, Temporal Scholarly Graph Explorer, disruption index — [README](https://github.com/Valdecy/pybibx)
- **Gephi** 0.11 line (2026) and Gephi Lite 1.0 to 1.1.2 (2025–2026) — [releases](https://github.com/gephi/gephi/releases); [gephi-lite](https://github.com/gephi/gephi-lite)
- **Commercial**: next-generation SciVal Topics (May 2024) — [SciVal](https://www.elsevier.com/products/scival/overview/topics). WoS Research Assistant agentic literature-review guide; WoS Research Intelligence platform launched 6 May 2026 (per search summary) — [Clarivate blog](https://clarivate.com/academia-government/blog/advancing-research-with-ai-new-features-in-the-web-of-science-research-assistant/). Scopus AI "Deep Research" — [Karlstad Univ.](https://www.kau.se/en/news/explore-ai-tools-scopus-and-web-science)
- **Reporting standards**: GLOBAL guideline (Oct 2026) — [arXiv:2610.38748](https://arxiv.org/abs/2610.38748)
- **Discovery**: ResearchRabbit relaunch and Litmaps deal (2025) — [Aaron Tay](https://aarontay.substack.com/p/researchrabbits-2025-revamp-iterative). Inciteful MCP server — [MCP listing](https://mcpservers.org/servers/incitefulmed-com-academic-mcp)

### Inferences
- The LLM features are generic "explain this plot/cluster" summaries tied to one vendor (Gemini or OpenAI). None does evaluated, schema-constrained extraction, and none reports agreement between the LLM and human coders.
- Moving to OpenAlex with metered access raises the value of local caching, snapshot pinning and provenance records.

### Gaps
- Found no information on Dimensions-specific AI analytics features for 2025–2026.
- Did not verify whether VOSviewer has added any LLM features (the homepage mentions none as of 2026-12-10).

---

## 7. Gap analysis: capabilities missing or weak across tools

### Takeaway
No tool combines, in one scripted and reproducible pipeline, all of the following: citation-based and text-based structure, embedding topic models, stability and uncertainty reporting, validation, structured LLM extraction with provenance, and agent/API access. The individual pieces exist in scattered places: pybibx has embeddings, bibliometrix has seeds and thematic evolution, VOSviewer has rigorous normalisation, Inciteful has MCP.

### Cited Findings
Each gap below is a synthesis; the evidence is cited inline.

1. **Hybrid text + citation structure.** The literature shows hybrid clusterings give a distinct view — [Gläser et al. 2017](https://link.springer.com/doi/10.1007/s11192-017-2296-z) — and that citation-based and topic-model maps differ — [Xie & Waltman 2025](https://arxiv.org/abs/2309.06160). The mainstream tools keep these separate:
   - VOSviewer has separate citation and term maps — [manual](https://www.vosviewer.com/documentation/Manual_VOSviewer_1.6.20.pdf)
   - bibliometrix only labels coupling clusters with terms — [couplingMap.R](https://github.com/massimoaria/bibliometrix/blob/master/R/couplingMap.R)
2. **Semantic embeddings and modern topic models.** Only pybibx (BERTopic, sentence embeddings) offers these among the analysis tools — [pybibx](https://github.com/Valdecy/pybibx). VOSviewer text mining is English-only, uses noun phrases from OpenNLP, and excludes 40% of terms by relevance score — [manual](https://www.vosviewer.com/documentation/Manual_VOSviewer_1.6.20.pdf). bibliometrix uses keywords or n-grams with Porter stemming — [thematicMap.R](https://github.com/massimoaria/bibliometrix/blob/master/R/thematicMap.R).
3. **Stability and uncertainty reporting.** Both leading tools keep only the best of several random runs:
   - bibliometrix picks the highest-modularity run of 10 seeds, with a fixed Leiden resolution of 0.75 — [networkPlot.R](https://github.com/massimoaria/bibliometrix/blob/master/R/networkPlot.R)
   - VOSviewer keeps the best of its random starts and asks users to "try out different values" of resolution by hand — [manual](https://www.vosviewer.com/documentation/Manual_VOSviewer_1.6.20.pdf)
   
   No tool reviewed reports partition agreement across seeds, resolutions or thresholds (absence inferred from the reviewed docs).
4. **Validation of clusters and themes.** Validity concerns about topic reconstruction are well documented — [IDEAS listing incl. Held, Laudel & Gläser 2021](https://ideas.repec.org/a/spr/scient/v111y2017i2d10.1007_s11192-017-2296-z.html). Tools offer modularity and silhouette (CiteSpace) — [CiteSpace101](https://sites.google.com/site/citespace101/first-example/4-3-interpret-results) — but no external validation against expert labels, MeSH, or held-out structure.
5. **Scripted reproducibility together with a GUI, plus run provenance.** Version reporting is about 20–24%, and version changes alter clusters — [Omer & Dong 2025](https://mdpi.com/2304-6775/13/3/40). bibliometrix changed its network computation in 5.6.0 and its GUI menu availability in 5.5.0 — [NEWS.md](https://github.com/massimoaria/bibliometrix/blob/master/NEWS.md). VOSviewer and CiteSpace are closed source; CiteSpace is paid and "use it at your own risk" — [CiteSpace](https://citespace.podia.com). I found no tool with content-addressed run identifiers or an automatically generated reporting checklist (GLOBAL/BIBLIO).
6. **Reporting-guideline support.** GLOBAL (28 items) and BIBLIO (20 items) exist — [GLOBAL](https://arxiv.org/abs/2610.38748); [BIBLIO](https://www.equator-network.org/reporting-guidelines/preliminary-guideline-for-reporting-bibliometric-reviews-of-the-biomedical-literature-biblio-a-minimum-requirements/). The only tool-side support found is bibliometrix's PRISMA flow diagram — [NEWS.md 5.3.0](https://github.com/massimoaria/bibliometrix/blob/master/NEWS.md).
7. **Grounded LLM use.** Biblio AI hallucinated out-of-collection citations until 5.6.0 — [NEWS.md](https://github.com/massimoaria/bibliometrix/blob/master/NEWS.md). CiteSpace and pybibx offer free-text summaries — [CiteSpace blog](https://citespace.podia.com/blog); [pybibx](https://github.com/Valdecy/pybibx). None offers schema-validated per-paper extraction, batch processing with cost control, or measured accuracy.
8. **API and agent access.** Agent access exists for discovery (Inciteful MCP) — [listing](https://mcpservers.org/servers/incitefulmed-com-academic-mcp) — and for data (OpenAlex LLM guide) — [docs](https://docs.openalex.org/api-guide-for-llms). Commercial platforms are adding agentic assistants (WoS Research Assistant) — [Clarivate](https://clarivate.com/academia-government/blog/advancing-research-with-ai-new-features-in-the-web-of-science-research-assistant/). I found no science-mapping tool (bibliometrix, VOSviewer, CiteSpace) that exposes its analyses as an API or MCP for agents.
9. **Full text and multilingual corpora.** VOSviewer 1.6.21 can query OpenAlex full text, but its text mining stays English-only on titles and abstracts — [vosviewer.com](https://www.vosviewer.com/); [manual](https://www.vosviewer.com/documentation/Manual_VOSviewer_1.6.20.pdf). Open Knowledge Maps has correct language metadata for only "a minority of resources" — [OKM FAQ](https://openknowledgemaps.org/faq).
10. **Robustness to changing export formats.** Repeated breakages are documented across tools:
    - Scopus CSV: bibliometrix 5.2.0 — [NEWS.md](https://github.com/massimoaria/bibliometrix/blob/master/NEWS.md); VOSviewer 1.6.20 and 1.6.22 — [vosviewer.com](https://www.vosviewer.com/); CiteSpace (2025) — [podia](https://citespace.podia.com/blog/18e7be16-762b-44cb-8395-59274d663985)
    - WoS export: CiteSpace 7.0.2 — [blog](https://citespace.podia.com/blog)
    - OpenAlex CSV: bibliometrix 5.5.0 — [NEWS.md](https://github.com/massimoaria/bibliometrix/blob/master/NEWS.md)
11. **Open alternative to Leximancer.** Leximancer is commercial and proprietary — [Capterra](https://www.capterra.com/p/205199/Leximancer/). I found no maintained open-source tool that explicitly replicates its concept co-occurrence maps (none surfaced in this search; see Gaps).
12. **Main-path analysis together with topic/temporal text analysis.** Main path is in pybibx and Pajek, but not in bibliometrix, VOSviewer or CiteSpace (per the feature lists reviewed) — [pybibx](https://github.com/Valdecy/pybibx). Concept drift and diachronic embedding analysis do not appear in any tool reviewed. The closest are bibliometrix thematic evolution — [NEWS.md](https://github.com/massimoaria/bibliometrix/blob/master/NEWS.md) — and CiteSpace bursts — [Chen 2006](https://doi.org/10.1002/asi.20317).

### Inferences
- The clearest gaps a fully scripted, configurable Python tool could fill:
  - hybrid citation and text structure
  - embedding topics with stability diagnostics across seeds and resolutions
  - per-run provenance (input hashes, versions, parameters) with an auto-filled GLOBAL/BIBLIO checklist
  - schema-validated LLM extraction with measured accuracy, plus RAG grounded only in the collection
  - an MCP/API layer so agents can run and query analyses
- Adoption risk: bibliometrix has about 440k CRAN downloads a year and VOSviewer about 29k citations. A newcomer probably needs import compatibility (WoS/Scopus/OpenAlex), and export to VOSviewer JSON/GML and bibliometrix-compatible tables, to be adopted.

### Gaps
- Absence claims (no stability reporting, no MCP for science-mapping tools, no open Leximancer replacement) come from the documentation reviewed here, not from an exhaustive survey of all tools. Smaller GitHub projects may cover individual gaps.
- Did not check R packages beyond bibliometrix and openalexR (e.g., `tidygraph`-based workflows) or KNIME/Orange text-mining add-ons.
