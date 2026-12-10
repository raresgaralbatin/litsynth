# Adoption, sustainability, usability and agent-readiness of research software (state: December 2026)

Notes compiled 2026-12-10. All statistics below were retrieved on **2026-12-10** unless another date is given.

How the numbers were collected:
- Citation counts come from the OpenAlex API (`cited_by_count`, plus `counts_by_year` for 2019–2026). The 2026 figures cover only part of the year (to 10 Dec). OpenAlex counts are usually lower than Google Scholar's.
- CRAN download counts come from cranlogs, which covers only the RStudio/Posit CRAN mirror.
- PyPI download counts come from pypistats (`last_month` = the last 30 days, mirrors excluded). They include CI and automated installs, so downloads are not the same as users.
- GitHub figures come from the GitHub REST API.

---

## 1. Adoption case studies: bibliometrix/biblioshiny, VOSviewer, CiteSpace, BERTopic, Gephi, spaCy, scverse/Seurat, ASReview, and what explains their uptake

### Takeaway
The most adopted tools have five things in common:
- a free, no-code front end (biblioshiny, VOSviewer, ASReview LAB, Gephi) sitting on a scriptable core;
- direct import of the exports and APIs researchers already use (WoS, Scopus, and increasingly OpenAlex);
- one canonical, citable paper;
- years of steady releases;
- training events, institutional backing or a company spin-off.

Citations take years to build up. bibliometrix needed about 4 years to pass 1,000 citations a year, and by 2025 its annual OpenAlex citations had overtaken VOSviewer's. Leximancer's methods paper is cited about 50–120 times a year and is declining.

### Cited Findings

**Citations of the canonical papers (OpenAlex, accessed 2026-12-10; 2026 is partial)**

bibliometrix (Aria & Cuccurullo 2017, *J. Informetrics*) — [OpenAlex](https://api.openalex.org/works/doi:10.1016/j.joi.2017.08.007)
- 24,120 citations in total.
- Per year: 136 (2019), 476 (2020), 1,012 (2021), 1,741 (2022), 2,783 (2023), 4,093 (2024), 6,051 (2025), 7,744 (2026).

VOSviewer (van Eck & Waltman 2010, *Scientometrics*) — [OpenAlex](https://api.openalex.org/works/doi:10.1007/s11192-009-0146-3)
- 29,287 citations in total.
- Per year: 677 (2019), 1,860 (2021), 3,643 (2023), 4,623 (2024), 5,905 (2025), 7,542 (2026).
- bibliometrix overtook VOSviewer in annual citations in 2025 (6,051 vs 5,905) and stayed ahead in 2026 (7,744 vs 7,542). This comparison is my own, made from the two OpenAlex records above.

CiteSpace
- CiteSpace II (Chen 2006, *JASIST*): 7,653 citations; 1,266 in 2025 and 1,376 in 2026 — [OpenAlex](https://api.openalex.org/works/doi:10.1002/asi.20317)
- Chen 2004 (*PNAS*): 3,050 citations — [OpenAlex](https://api.openalex.org/works/doi:10.1073/pnas.0307513100)

CitNetExplorer (the citation-network tool from the same Leiden group as VOSviewer, 2014)
- 826 citations in total. It peaked at 121 in 2024 and fell to 94 in 2025 — [OpenAlex](https://api.openalex.org/works/doi:10.1016/j.joi.2014.07.006)

Gephi (Bastian et al. 2009, ICWSM)
- 12,753 citations in total, flat at about 1,200–1,360 a year since 2021 — [OpenAlex](https://api.openalex.org/works/doi:10.1609/icwsm.v3i1.13937)

Leximancer (Smith & Humphreys 2006, *Behavior Research Methods*)
- 1,402 citations in total.
- Per year: 120 (2021), 86 (2022), 120 (2023), 100 (2024), 79 (2025), 54 (2026, partial) — [OpenAlex](https://api.openalex.org/works/doi:10.3758/bf03192778)
- Leximancer is commercial. A third-party listing gives a starting price of A$750 per year, flat rate, with academic, commercial, annual and monthly options. This is not an official price — [Capterra](https://www.capterra.com/p/205199/Leximancer/)

BERTopic (Grootendorst 2022; arXiv preprint only)
- 6,546 citations in total.
- Per year: 147 (2022), 678 (2023), 1,246 (2024), 1,906 (2025), 2,553 (2026) — [OpenAlex](https://api.openalex.org/works/doi:10.48550/arxiv.2203.05794)
- Its competitor Top2Vec has 1,029 citations, flat at about 200–230 a year — [OpenAlex](https://api.openalex.org/works/doi:10.48550/arxiv.2008.09470)

Single-cell analysis (ecosystem models from another field)
- Scanpy (Wolf 2018): 9,985 citations; 3,265 in 2026, still accelerating — [OpenAlex](https://api.openalex.org/works/doi:10.1186/s13059-017-1382-0)
- Seurat:
  - v3 (Stuart 2019): 15,444 citations — [OpenAlex](https://api.openalex.org/works/doi:10.1016/j.cell.2019.05.031)
  - v4 (Hao 2021): 15,781 citations — [OpenAlex](https://api.openalex.org/works/doi:10.1016/j.cell.2021.04.048)
  - original (Satija 2015): 7,125 citations — [OpenAlex](https://api.openalex.org/works/doi:10.1038/nbt.3192)
  - Seurat publishes a new paper with each major version.
- The scverse ecosystem paper (Virshup 2023, *Nat. Biotechnol.*): 417 citations — [OpenAlex](https://api.openalex.org/works/doi:10.1038/s41587-023-01733-8)

ASReview (van de Schoot 2021, *Nat. Mach. Intell.*)
- 1,563 citations in total.
- Per year: 140 (2023), 283 (2024), 419 (2025), 615 (2026) — [OpenAlex](https://api.openalex.org/works/doi:10.1038/s42256-020-00287-7)

Text-analysis R packages with JOSS papers
- quanteda (Benoit 2018): 1,761 citations — [OpenAlex](https://api.openalex.org/works/doi:10.21105/joss.00774)
- tidytext (Silge 2016): 1,182 citations — [OpenAlex](https://api.openalex.org/works/doi:10.21105/joss.00037)
- LDAvis (Sievert 2014): 1,820 citations — [OpenAlex](https://api.openalex.org/works/doi:10.3115/v1/w14-3110)

Leiden algorithm (Traag 2019)
- 7,244 citations; 2,475 in 2026 — [OpenAlex](https://api.openalex.org/works/doi:10.1038/s41598-019-41695-z)

A cautionary Python example: litstudy (*SoftwareX* 2022, a Python literature-analysis package)
- 59 citations in total — [OpenAlex](https://api.openalex.org/works/doi:10.1016/j.softx.2022.101207)
- 157 PyPI downloads in the last month — [pypistats](https://pypistats.org/api/packages/litstudy/recent)
- 229 GitHub stars; last push 2025-05-27 — [GitHub API](https://api.github.com/repos/NLeSC/litstudy)

**Downloads**

bibliometrix CRAN downloads per year (RStudio mirror only) — [cranlogs](https://cranlogs.r-pkg.org/downloads/total/2012-10-01:2026-12-09/bibliometrix)

| Year | Downloads |
|---|---|
| 2017 | 47,201 |
| 2018 | 44,313 |
| 2019 | 57,408 |
| 2020 | 72,241 |
| 2021 | 87,827 |
| 2022 | 123,876 |
| 2023 | 190,781 |
| 2024 | 264,766 |
| 2025 | 386,914 |
| 2026 (to 9 Dec) | 415,878 |
| **Total** | **1,696,216** |

Totals for other R packages on the same mirror ([cranlogs](https://cranlogs.r-pkg.org/downloads/total/2012-10-01:2026-12-09/quanteda)):

| Package | Total downloads |
|---|---|
| quanteda | 2.30 M |
| tidytext | 5.23 M |
| topicmodels | 1.69 M |
| stm | 0.70 M |

PyPI downloads in the last month ([pypistats](https://pypistats.org/api/packages/bertopic/recent); swap the package name in the URL for the others):

| Package | Downloads, last month |
|---|---|
| bertopic | 317,709 |
| top2vec | 2,405 |
| asreview | 8,537 |
| pybliometrics | 11,905 |
| tmtoolkit | 1,026 |
| metaknowledge | 138 |
| litstudy | 157 |
| scanpy | 1.31 M |
| gensim | 2.71 M |
| spacy | 25.9 M |
| leidenalg | 2.0 M |
| streamlit | 22.5 M |

**GitHub (2026-12-10)** ([GitHub API](https://api.github.com/repos/MaartenGr/BERTopic); same pattern for the other repositories)

| Repository | Stars | Open issues + PRs | Last push | Licence |
|---|---|---|---|---|
| MaartenGr/BERTopic | 8,006 (940 forks) | 483 | 2026-12-06 | MIT |
| massimoaria/bibliometrix | 686 | 6 | — | — |
| asreview/asreview | 1,086 | — | — | Apache-2.0 |
| scverse/scanpy | 2,636 | 407 | — | BSD-3 |
| gephi/gephi | 6,728 | — | — | GPL-3.0 |
| explosion/spaCy | 34,136 | — | — | MIT |
| satijalab/seurat | 2,828 | — | — | — |
| piskvorky/gensim | 16,520 | — | 2025-11-01 | LGPL-2.1 |
| ddangelov/Top2Vec | 3,117 | — | 2024-11-14 | — |

BERTopic's latest PyPI release is 0.17.4 (2025-12-03), a year before the access date, even though commits continue — [PyPI](https://pypi.org/pypi/bertopic/json)

**bibliometrix / biblioshiny design**
- biblioshiny is billed as "The shiny app for no coders … No R knowledge required: just launch the app and follow the workflow." — [bibliometrix.org](https://www.bibliometrix.org/biblioshiny/)
- It imports WoS, Scopus, PubMed, OpenAlex, Lens.org, Dimensions and Cochrane, and fetches directly from the OpenAlex and PubMed APIs — [bibliometrix.org](https://www.bibliometrix.org/biblioshiny/)
- It includes automatic PRISMA flow diagrams, filtering and merging across databases, thematic maps, and keyword extraction (TF-IDF, RAKE, YAKE) — [bibliometrix.org](https://www.bibliometrix.org/biblioshiny/)
- Biblio AI, an assistant built on Google Gemini, arrived in bibliometrix 5.0.0 (2025-05-22). Later releases changed the Gemini/Gemma models, and v5.5.0 was published in August 2026 — [CRAN NEWS](https://stat.ethz.ch/CRAN/web/packages/bibliometrix/NEWS); [rdocumentation](https://www.rdocumentation.org/packages/bibliometrix/versions/5.5.0)
- The software is backed by K-Synth Srl, an academic spin-off of the University of Naples Federico II, and the team runs a recurring summer school ("SSSM 2027") — [bibliometrix.org](https://www.bibliometrix.org/biblioshiny/)

**VOSviewer**
- Java desktop application that "can be used freely for any purpose" — [vosviewer.com](https://vosviewer.com/)
- VOSviewer Online runs in the browser and makes visualizations shareable and embeddable. It is integrated into Digital Science's Dimensions platform — [vosviewer.com](https://vosviewer.com/)
- Version 1.6.22 (5 Dec 2026) added the OpenAlex Query Language API. Earlier versions added Lens, Crossref (by ROR id), Europe PMC and Semantic Scholar sources — [vosviewer.com](https://vosviewer.com/)
- CWTS offers a course, "Visualizing science using VOSviewer" — [vosviewer.com](https://vosviewer.com/)
- Pan et al. (2018) analysed 481 articles and found VOSviewer used more often than CiteSpace and HistCite, with use of all three rising — [IDEAS/RePEc](https://ideas.repec.org/a/eee/infome/v12y2018i2p481-493.html)
- Tomaszewski (2023, *Scientometrics*) studied citing articles for eight bibliometric tools in WoS, 2010–2021 (2,882 articles). I could not retrieve per-tool shares — [Springer](https://link.springer.com/doi/10.1007/s11192-023-04725-2)

**ASReview**
- LAB v2 (May 2025) added crowd screening ("screenathons"), a multilingual model and a new default model — [Utrecht University](https://www.uu.nl/en/news/launch-asreviewlab-v2)
- A *Patterns* paper (3 July 2025) describes multi-agent screening with a human "oracle" making the final decision — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12416088)
- The project is hosted by Utrecht University's AI Labs. Development is user-driven through GitHub Discussions — [UU project page](https://www.uu.nl/en/research/ai-labs/disc-ai-lab/projects/software-tools-and-infrastructure/asreview-lab)
- The latest release is asreview 3.1 (2026-12-07) — [PyPI](https://pypi.org/pypi/asreview/json)
- It is not on conda-forge (the Anaconda API returned 404) — [Anaconda API](https://api.anaconda.org/package/conda-forge/asreview)

**scverse**
Usage and community (deRSE 2026 slides):
- 12 core packages, 107 ecosystem packages, 939 dependent packages and 4,650 dependent GitHub repositories
- about 72,569 downloads per day
- 343 unique contributors and 1,708 PRs to core packages in the last year
- 1,230 members on its Zulip chat
- a 20-person core team working part-time or as volunteers
- second scverse conference at Stanford in November 2025

Source: [deRSE26 slides](https://pmbio.github.io/deRSE-2026-scverse-slides)

Funding and governance:
- The DFG "Research Software Infrastructures" programme now funds 4 full-time positions at DKFZ, EMBL and Helmholtz Munich: lead developer/coordinator, full-stack developer, and training/community coordinator — [deRSE26 slides](https://pmbio.github.io/deRSE-2026-scverse-slides)
- NumFOCUS is the fiscal host. Governance consists of a steering council, a core team, and subprojects that may run their own governance — [scverse roles](https://scverse.org/about/roles); [Open Collective](https://opencollective.com/scverse)

### Inferences
- The recurring formula is a scriptable core plus a no-code GUI plus native import of standard exports and APIs. OpenAlex support is now table stakes: bibliometrix, VOSviewer 1.6.22 and the MCP servers in section 5 all added it.
- The ongoing Streamlit dashboard and OpenAlex/Scopus ingestion line up with this formula.
- Beating Leximancer's citation rate (under about 100 a year and falling) is realistic for a well-documented open tool.
- Beating bibliometrix (about 7.7k citations and about 416k CRAN downloads a year) needs an ecosystem-scale effort. bibliometrix needed about 8 years plus a company spin-off and summer schools to get there.
- Seurat shows that re-publishing a paper with each major version multiplies citations. A software paper followed by a methods paper follows the same logic.
- litstudy and Top2Vec show that a well-made Python package without a GUI, training or an active maintainer stays niche.

### Gaps
- I fetched no primary interviews or blog posts from the bibliometrix, BERTopic or ASReview maintainers on why their tools were adopted. The explanations above come from feature sets and the numbers.
- VOSviewer and CiteSpace publish no download statistics. Tool-usage shares in bibliometric papers after 2021 were not retrieved, because the Tomaszewski 2023 full text was paywalled.
- I gathered no sourced facts on spaCy's company backing (Explosion), CiteSpace's licence, or Gephi's governance or Gephi Lite.

---

## 2. Evidence from studies of research software: mentions and citations, predictors of adoption and longevity, abandonment

### Takeaway
Software use is often uncited. In Howison & Bullard's biology sample, only 31–43% of software mentions were formal citations. Recent large studies find that scientific open-source software outlives matched non-scientific projects. Longevity is predicted by:
- sitting lower in the stack, with downstream dependents;
- being mentioned in publications;
- having participants from government.

Projects driven mainly by academics, and newer projects, die sooner. Whether a project counts as "abandoned" depends heavily on the inactivity threshold chosen.

### Cited Findings

**Software mentions and citations**
- Howison & Bullard (2016, *JASIST* 67(9)) sampled 90 biology articles. 59 of them mentioned software, and only 31–43% of mentions were formal citations. Informal mentions were common even in high-impact journals — [EconPapers](https://econpapers.repec.org/RePEc:bla:jinfst:v:67:y:2016:i:9:p:2137-2155)
- A later study by Du et al. breaks the same data down differently: 43% informal name-only mentions, 39% in bibliographies, and 19% "like instrument" mentions. These figures do not map one-to-one onto the 31–43% range — [PMC9454791](https://pmc.ncbi.nlm.nih.gov/articles/PMC9454791)
- The CZ Software Mentions dataset reports 67 million software mentions, drawn from 3.8 million PMC open-access papers and 16 million other papers. This is CZI's headline figure — [CZI Medium](https://medium.com/czi-technology/new-data-reveals-the-hidden-impact-of-open-source-in-science-11cc4a16fea2)
- In the 2022 edition of that dataset, 1.12 million unique mentions came from 2.4 million PMC-OA Commercial papers, and about 185k mentions were linked to repositories — [arXiv 2209.00693](https://arxiv.org/abs/2209.00693)
- Citations of key papers on software citation (OpenAlex):
  - Howison & Bullard: 235 — [OpenAlex](https://api.openalex.org/works/doi:10.1002/asi.23538)
  - Software Citation Principles (Smith, Katz, Niemeyer 2016): 412 — [OpenAlex](https://api.openalex.org/works/doi:10.7717/peerj-cs.86)
  - Softcite dataset (Du 2021): 75 — [OpenAlex](https://api.openalex.org/works/doi:10.1002/asi.24454)
  - FAIR4RS principles (Barker 2022, *Sci. Data*): 767, of which 316 in 2026 — [OpenAlex](https://api.openalex.org/works/doi:10.1038/s41597-022-01710-x)

**Longevity and abandonment**
- Malviya Thakur, Milewicz, Jahanshahi, Paganini, Vasilescu and Mockus (arXiv, April 2025) curated more than 18,000 scientific software projects from World of Code, using LLMs to classify them. They found that scientific projects live longer than matched non-scientific open-source projects — [arXiv 2504.18971](https://arxiv.org/abs/2504.18971)
  - Longer life was associated with: infrastructural position in the stack, downstream dependencies, mentions in publications, and participants from government.
  - Shorter life was associated with: newer projects and participants from academia.
- A follow-up (Malviya Thakur, Vasilescu, Mockus, arXiv, June 2026) covered 18,247 repositories and found 2,984 dormant-then-revived candidates. Its findings — [arXiv 2606.20966](https://arxiv.org/abs/2606.20966):
  - The "abandoned" count is very sensitive to the threshold: 18,030 projects at a 1-month inactivity cutoff, 8,010 at 36 months.
  - Revivals that do not last outnumber lasting revivals 2.14 to 1.
  - 11.5% of apparent revivals are bot-only activity or single spikes.
  - The cause of dormancy cannot be determined for 52.5% of projects. Where it can, a feature or milestone freeze outnumbers "research output completed" 5.4 to 1.
  - Gap duration and contributor continuity tell projects apart better than any single threshold.

### Inferences
- A student-built project is in the higher-risk group: academic participants, new. Three levers address the documented predictors:
  - get downstream dependents, for example by exposing reusable components (the Paper schema and loaders) as a library;
  - be mentioned in publications;
  - involve non-academic or institutional maintainers.
- Under-citation is the default. Making citation easy (a "Cite this repository" button, run reports that print a citation string, methods text that names the tool) is the main lever on measured impact.

### Gaps
- I did not verify, in this session, abandonment or installability rates for bioinformatics tools (for example Mangul et al. 2019, *PLoS Biol.*, 117 citations, [OpenAlex](https://api.openalex.org/works/doi:10.1371/journal.pbio.3000333)). Its often-quoted percentages are not reported here.
- I found no study that isolates a "GUI effect" or a "JOSS-paper effect" on adoption quantitatively.

---

## 3. Sustainability and recognition: JOSS, pyOpenSci/rOpenSci, NumFOCUS, CZI and its successor, Sovereign Tech Agency, DFG/NFDI, CITATION.cff/Zenodo, FAIR4RS, governance

### Takeaway
JOSS is free and has published 3,829 papers. In January 2026 it tightened its scope: it now asks for evidence of research impact, design thinking, open practice and development history. Projects developed in private need at least 6 months of public history. pyOpenSci review leads to a fast-tracked JOSS paper.

Funding has changed:
- CZI's EOSS ($58M over more than 230 projects) has given way to the Renaissance Philanthropy Open Source for Science Fund (May 2026, $20M anchor, life-sciences focus, explicit "AI readiness" criterion).
- In Germany, the DFG funds software inside individual research grants and through the Research Software Infrastructures programme. scverse got 4 FTE from the latter.
- NFDI consortia (Text+, NFDI4DataScience, KonsortSWD) have entered second phases. Some run small flex-fund calls.

### Cited Findings

**JOSS**
- The homepage counter showed 3,829 published papers on 2026-12-10, and JOSS is committed to "zero article processing charges or subscription fees" — [JOSS](https://joss.theoj.org/)
- The January 2026 scope change (blog post, 5 Jan 2026) — [JOSS blog](https://blog.joss.theoj.org/2026/01/preparing-joss-for-a-generative-ai-future):
  - It evaluates four areas: research impact and significance, design thinking, open-source practice, and development history.
  - It replaces "proxies for effort, like lines of code". The previous benchmark was about 3 months of work, introduced in 2020 as "substantial scholarly effort".
  - Impact evidence means publications using the software or external adopters. For new tools, credible near-term significance (benchmarks, a reproducible tutorial) is accepted.
  - Expected practices include tests, documentation, governance statements and contribution paths ("ideally with open governance").
  - Single-use codebases are out of scope.
  - Projects developed privately need at least 6 months of public history (releases, public issues/PRs). Projects with only weeks of history get extra scrutiny.
  - On AI assistance: "Regardless of whether you leveraged AI assistance, show the human work."
- The pre-2026 author guide warned that software "generated wholly or in large part through AI assistance" may be out of scope, as an interim measure — [JOSS docs (pre-2026)](https://joss.readthedocs.io/en/pre-2026-submission/submitting.html)
- JOSS normally needs at least two reviewers, except for papers already reviewed by rOpenSci or pyOpenSci — [JOSS reviewer guidelines](https://joss.readthedocs.io/en/latest/reviewer_guidelines.html)
- If pyOpenSci accepts a package and it is in JOSS scope, it is fast-tracked through JOSS review. pyOpenSci reviews run openly as GitHub issues — [pyOpenSci software-submission](https://github.com/pyOpenSci/software-submission); [pyOpenSci peer review](https://deploy-preview-893--pyos-website.netlify.app/about-peer-review/)
- In July 2026 JOSS also published an updated commitment to the Principles of Open Scholarly Infrastructure (POSI) — [JOSS blog](https://blog.joss.theoj.org/2026/07/JOSS-POSI)

**CZI EOSS and its successor**
- EOSS "deployed $58M across over 230 software projects" over six funding cycles. Cycle 6 was co-funded with Wellcome and Kavli and closed on 17 Oct 2023 — [Renaissance Philanthropy](https://www.renaissancephilanthropy.org/insights/open-source-for-science-fund-launches); [CZI RFA](https://chanzuckerberg.com/rfa/essential-open-source-software-for-science/)
- The Open Source for Science Fund was announced on 4 May 2026 and is hosted by Renaissance Philanthropy. Details — [Renaissance Philanthropy](https://www.renaissancephilanthropy.org/insights/open-source-for-science-fund-launches):
  - $20M anchor funding from Biohub and Wellcome, with support from Kavli and the Research Software Alliance.
  - Track 1: up to $250k for domain tools "with demonstrated adoption in the life sciences".
  - Track 2: up to $1M for foundational libraries, with attention to "AI readiness and interoperability".
  - It says open-source infrastructure is "not yet designed for AI-native use".
  - Letters of intent were accepted from 11 May 2026.

**Sovereign Tech Agency (Germany)**
- The Sovereign Tech Fund reports "over 23.5€ million invested in over 60 technologies". This figure was surfaced by search and the page was not fetched, so check the date — [sovereign.tech](https://sovereign.tech/news/stf-part-of-new-sovereign-tech-agency)
- The Fellowship started as a 2024 pilot for maintainers and in 2026 opened to community managers and technical writers — [Phoronix](https://phoronix.com/news/sovereign-tech-fellowship-2026); [sovereign.tech fellowship](https://sovereign.tech/news/fellowship)
- A Standards pilot pays up to €5,200 a month for work on IETF, W3C or ISO standards — [It's FOSS](https://itsfoss.com/news/sovereign-tech-standards-program/)

**DFG and NFDI**
- The DFG funds the development of research software within Individual Research Grants. Eligible costs include personnel at E9–E14 (no academic qualification required), outsourcing, and "project-specific workshops" and "public relations" modules — [DFG support options](https://www.dfg.de/en/basics-topics/digital-topics/research-software/support-options)
- The LIS programmes cover "Research Software Infrastructures" (launched May 2024; cross-site infrastructure, reuse preferred over new development, ideally joint proposals by researchers and infrastructure facilities) and "e-Research Technologies" (expanding mature research software) — [DFG support options](https://www.dfg.de/en/basics-topics/digital-topics/research-software/support-options); [DFG IfR 24-41](https://dfg.de/en/news/news-topics/announcements-proposals/2024/ifr-24-41)
- Text+ received about €6M for two more years from October 2026 — [Univ. Göttingen](https://uni-goettingen.de/en/73613.html?id=8232)
- NFDI4DataScience entered its second funding phase — [Fraunhofer FOKUS](https://www.fokus.fraunhofer.de/en/newsroom/news/NFDI4DataScience.html)
- KonsortSWD FlexFunds explicitly fund tools for research data management (software, scripts, workflows, portals), including proposals with no link to a Research Data Centre. The listed deadline was 15 Apr 2026 (2027 call) — [KonsortSWD FlexFunds](https://konsortswd.de/en/flexfunds)

**Citation infrastructure**
- GitHub added CITATION.cff support on 19 Aug 2021: a "Cite this repository" sidebar link offering APA and BibTeX — [GitHub blog](https://github.blog/2021-08-19-enhanced-support-citations-github); [GitHub docs](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-citation-files)
- The Zenodo–GitHub integration mints a DOI per release and reads CITATION.cff. However, if a `.zenodo.json` is also present, Zenodo uses only that file — [Zenodo help](https://help.zenodo.org/docs/github/describe-software/citation-file/)
- FAIR4RS (Barker et al. 2022, *Sci. Data*) adapts the FAIR principles to research software and is increasingly cited (767 citations) — [Sci. Data](https://doi.org/10.1038/s41597-022-01710-x); [OpenAlex](https://api.openalex.org/works/doi:10.1038/s41597-022-01710-x)

**Governance at ecosystem scale (scverse)**
- A steering council approves governance changes and funding decisions, a core team handles operations, and subprojects may run their own governance. NumFOCUS provides fiscal hosting. Its stated value lies in cross-institution costs: hackathons, cloud, a community manager — [scverse roles](https://scverse.org/about/roles); [NumFOCUS scverse](https://numfocus.org/project/scverse)

### Inferences
- JOSS 2026 is harder for a two-student course project. It needs public history (6 months or more if the repository was private), at least one external user or publication, a governance statement and CONTRIBUTING docs, and a clear account of the human design work, given the AI-assisted development.
- The pyOpenSci → JOSS fast-track can satisfy both reviews at once.
- The Open Source for Science Fund targets life sciences. A literature-synthesis tool fits only if framed as biomedical evidence-synthesis infrastructure with demonstrated adoption.
- The most direct German routes are:
  - a DFG individual grant with a chair at the home university (software plus workshop/PR modules);
  - later, a Research Software Infrastructures proposal jointly with a library or computing centre;
  - NFDI flex funds (KonsortSWD for social science, Text+ for text-based research).
- The Sovereign Tech Agency targets foundational infrastructure, not domain applications.

### Gaps
- I did not gather current numbers on rOpenSci and pyOpenSci accepted packages, NumFOCUS affiliation criteria, or the number of affiliated projects.
- I did not research software management plan templates (ELIXIR, SSI, NWO) or a 2026 Research Software Infrastructures call deadline. Neither the DFG pages nor the search results listed one.
- The 2026 Sovereign Tech Fellowship cohort size (14) comes from a third-party blog only.

---

## 4. Usability for non-programmers: no-code GUIs, hosted demos, templates, auto-generated reports, defaults, onboarding

### Takeaway
The adopted bibliometric and screening tools hide code completely: "No R knowledge required" in biblioshiny, a free desktop GUI plus a browser version in VOSviewer, and a web UI in ASReview LAB. They generate artefacts that researchers paste into papers (PRISMA diagrams, maps that can be shared). Free hosting can serve demos but not heavy NLP models: Streamlit Community Cloud gives about 1–2.7 GB of RAM, Hugging Face Spaces CPU Basic gives 2 vCPU and 16 GB.

### Cited Findings
- biblioshiny is billed as "The shiny app for no coders", with "No R knowledge required". It produces automatic PRISMA flow diagrams and AI-generated summaries (Biblio AI) to help turn "quantitative outputs into research narratives" — [bibliometrix.org](https://www.bibliometrix.org/biblioshiny/)
- VOSviewer Online produces shareable, embeddable interactive maps, and its integration in Dimensions puts VOSviewer inside a platform researchers already use — [vosviewer.com](https://vosviewer.com/)
- ASReview LAB v2 adds real-time crowd screening ("screenathons") and a context-aware default model — [Utrecht University](https://www.uu.nl/en/news/launch-asreviewlab-v2)
- The default Hugging Face Space has 2 CPU cores, 16 GB RAM and 50 GB of non-persistent disk, free of charge ("CPU Basic") — [HF Spaces docs](https://huggingface.co/docs/hub/spaces-overview)
  - Forum posts claim free CPU Basic access was restricted around July 2026. This is unconfirmed — [HF forum](https://discuss.huggingface.co/t/official-community-complaint-revert-free-cpu-basic-spaces-and-remove-anti-developer-sdk-restrictions/177703)
- Streamlit Community Cloud historically allowed about 1 GB per app (2021 blog). A forum moderator reply suggests about 2.7 GB now. Free increases are offered case by case for non-profits and education — [Streamlit blog](https://blog.streamlit.io/common-app-problems-resource-limits); [Streamlit docs](https://docs.streamlit.io/knowledge-base/deploy/resource-limits); [Streamlit forum](https://discuss.streamlit.io/t/topic/118484)
- JOSS 2026 accepts "a reproducible tutorial" as evidence of credible significance for new tools — [JOSS blog](https://blog.joss.theoj.org/2026/01/preparing-joss-for-a-generative-ai-future)
- The scverse lessons say to offer online support and in-person events and to "help users become developers" — [deRSE26 slides](https://pmbio.github.io/deRSE-2026-scverse-slides)

### Inferences
- A hosted demo with a precomputed run (the flow corpus) is feasible on a Hugging Face Space. A live SPECTER/BERTopic run would push free Streamlit limits.
- Auto-generated, paste-ready outputs are a proven adoption hook: biblioshiny already ships PRISMA diagrams and AI narrative. Examples are a methods-section paragraph with parameters and run id, a PRISMA-style curation flow, and parameter tables.

### Gaps
- I found no measured onboarding times (time to first result) for any of these tools, and no user studies comparing GUI and CLI adoption in bibliometrics.
- I gathered no Binder or Colab resource limits.

---

## 5. Agent-readiness: stable APIs, CLI with JSON, provenance, MCP servers in science, llms.txt / AGENTS.md, what agents need

### Takeaway
MCP is now a vendor-neutral standard under the Linux Foundation's Agentic AI Foundation (December 2025), alongside AGENTS.md. Scientific MCP practice in 2025–2026 follows three patterns:
- thin MCP wrappers over mature services (Argonne/Globus);
- large tool hubs (ToolUniverse: 600 to 1,000+ tools);
- literature servers for OpenAlex, arXiv, PubMed and DBLP that keep the LLM out of the data path when exporting citations.

Anthropic's tool-design guidance asks for consolidated tools, meaningful names, concise/detailed response modes, pagination with defaults, and actionable errors. llms.txt is widespread but rarely read.

### Cited Findings
- The Linux Foundation formed the Agentic AI Foundation on 9 Dec 2025, with MCP (contributed by Anthropic), goose (Block) and AGENTS.md (OpenAI) as founding projects — [Linux Foundation](https://www.linuxfoundation.org/press/linux-foundation-announces-the-formation-of-the-agentic-ai-foundation)
  - AGENTS.md was released in August 2025 and was reported to be used by more than 60,000 open-source projects — [InfoQ](https://www.infoq.com/news/2025/12/agentic-ai-foundation); [ITmedia](https://atmarkit.itmedia.co.jp/ait/articles/2512/16/news047.html)
- Pan, Chard, Blaiszik, Foster et al. (arXiv, Aug 2025) built thin MCP servers over Globus Transfer, Compute and Search, facility status APIs, the Octopus event fabric, Garden and Galaxy, making capabilities "discoverable, invokable, and composable" — [arXiv 2508.18489](https://arxiv.org/abs/2508.18489)
- MCP-DBLP (Szeider, Feb 2026, AAAI-26 workshop) addresses LLMs that "generate fabricated (hallucinated) citations at substantial rates". It searches and fuzzy-matches records, then exports verified entries directly from the authoritative source, bypassing the LLM — [arXiv 2602.01686](https://arxiv.org/abs/2602.01686)
- ToolUniverse (Harvard Zitnik lab) grew in tool count — [Zitnik lab](https://zitniklab.hms.harvard.edu/2025/06/03/ToolUniverse); [arXiv 2509.23426](https://arxiv.org/html/2509.23426v1); [docs](https://zitniklab.hms.harvard.edu/ToolUniverse/):
  - 211 or more MCP-integrated tools in June 2025;
  - more than 600 tools in the September 2025 paper;
  - more than 1,000 in current docs.
  - It offers a `tu` CLI and a Claude Code plugin install. Its protocol adds input validation and output standardisation across heterogeneous tools — [Kempner Institute](https://kempnerinstitute.harvard.edu/research/deeper-learning/from-models-to-scientists-building-ai-agents-for-scientific-discovery/)
- Community literature MCP servers exist. For example, Scientific-Papers-MCP covers arXiv, OpenAlex, PMC, Europe PMC, bioRxiv/medRxiv and CORE, and documents per-source rate limits such as 10 requests per minute for OpenAlex — [GitHub](https://github.com/benedict2310/Scientific-Papers-MCP)
- Anthropic's "Writing effective tools for agents" (11 Sep 2025) — [Anthropic Engineering](https://www.anthropic.com/engineering/writing-tools-for-agents):
  - "More tools don't always lead to better outcomes"; consolidate multi-step workflows.
  - Namespace tools.
  - Return natural-language names rather than UUIDs.
  - Offer a `response_format` option (concise or detailed).
  - Use "pagination, range selection, filtering, and/or truncation with sensible default parameter values". Claude Code caps tool responses at 25,000 tokens by default.
  - Write error messages that "clearly communicate specific and actionable improvements".
  - Evaluate tools with realistic, verifiable tasks.
- llms.txt adoption estimates range from about 5.9% to 28% of domains depending on method. Ahrefs (June 2026, 137k domains) found 97% of llms.txt files received zero requests, and Google said on 15 June 2026 that llms.txt is not needed for Search — [Rankability](https://www.rankability.com/data/llms-txt-adoption/); [Ahrefs](https://ahrefs.com/de/blog/llmstxt-study/); [PPC Land](https://ppc.land/llms-txt-adoption-rises-8-8x-but-97-of-files-get-zero-ai-requests/)
- The scverse 2026 recommendations include "make documentation usable by AI tools" — [deRSE26 slides](https://pmbio.github.io/deRSE-2026-scverse-slides)
- Funders now score "AI readiness and interoperability" (Open Source for Science Fund Track 2) — [Renaissance Philanthropy](https://www.renaissancephilanthropy.org/insights/open-source-for-science-fund-launches)
- Biblio AI in biblioshiny embeds an LLM *inside* the GUI. This is the reverse of exposing the tool *to* external agents — [bibliometrix.org](https://www.bibliometrix.org/biblioshiny/)

### Inferences
- The CLI, the Python API and the content-addressed run ids already provide the deterministic, idempotent operations agents need. A same-input → same-run-id → cached-output contract is exactly the "safe retry" property.
- The pieces that look missing compared with 2026 practice:
  - `--json` output on every CLI command, with a published JSON Schema;
  - a small MCP server that wraps a few consolidated operations (for example ingest, run, query results, ask RAG, export citations) and returns paths or run ids instead of bulky content;
  - an AGENTS.md file;
  - explicit cost controls for LLM and Batch calls (estimate before running, require confirmation).
- The MCP-DBLP pattern suggests that bibliographic exports and citation lists should be written straight to disk from the source data, never re-typed by the model.
- llms.txt is cheap to add but has little evidence of real use. AGENTS.md and an MCP server carry more weight in 2026.

### Gaps
- I found no published MCP server for a bibliometric or topic-modelling tool (bibliometrix, VOSviewer, BERTopic) as of December 2026. Absence is not confirmed.
- I found no peer-reviewed evaluation of how agent-readiness affects adoption.

---

## 6. Distribution and licensing: PyPI, conda-forge, Docker, desktop, web; GPL dependencies

### Takeaway
The successful Python tools ship on PyPI and on conda-forge (BERTopic, scanpy, gensim, leidenalg and spaCy are all on conda-forge; ASReview is not). The analysis stack mixes permissive licences with copyleft ones (leidenalg and igraph GPL; gensim LGPL). That is legal for an MIT project that depends on them, but distributed bundles that include GPL code carry GPL obligations.

### Cited Findings
- Latest versions on conda-forge: bertopic 0.17.4, scanpy 1.13.0, gensim 4.4.0, leidenalg 0.12.0, spacy 3.8.16. asreview returned 404 — [Anaconda API](https://api.anaconda.org/package/conda-forge/bertopic)
- PyPI licences and latest releases:

| Package | Licence | Latest release |
|---|---|---|
| leidenalg | GPL-3.0-or-later | 0.12.0 (2026-05-24) |
| igraph / python-igraph | GPL | 1.0.0 (2025-10-23) |
| gensim | LGPL-2.1-only | 4.4.0 (2025-10-18) |
| python-louvain | BSD | 0.16 (2022-01-29) |
| hdbscan | BSD | — |
| umap-learn | BSD | 0.6.0 (2026-11-10) |
| sentence-transformers | Apache-2.0 | 6.3.0 (2026-11-11) |
| spacy | MIT | 3.8.21 (2026-12-09) |
| bertopic | MIT | — |

  Source: [PyPI JSON](https://pypi.org/pypi/leidenalg/json) (same pattern for each package)
- Gephi is GPL-3.0 — [GitHub API](https://api.github.com/repos/gephi/gephi)
- scanpy 1.13.0 (2026-11-13) requires Python 3.13 or newer, showing how fast scientific Python drops old interpreters — [PyPI](https://pypi.org/pypi/scanpy/json)
- FSF: if a library is GPL (not LGPL), software that links to it must be under the GPL or a GPL-compatible licence when the combination is distributed. MIT/Expat is GPL-compatible — [GNU GPL FAQ](https://www.gnu.org/licenses/gpl-faq.html#IfLibraryIsGPL); [GNU licence list](https://www.gnu.org/licenses/license-list.html#Expat)
- VOSviewer is distributed as a free Java desktop application, with a browser version (VOSviewer Online). Version 1.6.21 added native Apple Silicon support — [vosviewer.com](https://vosviewer.com/)

### Inferences
- Keeping leidenalg and igraph as an optional extra (for example `litsynth[leiden]`), with the BSD python-louvain as a fallback, keeps the core MIT-clean for pip users.
- A Docker image or desktop bundle that includes leidenalg is a GPL-covered distribution and should be labelled as such.
- Publishing to conda-forge eases installation of the compiled dependencies (igraph, hdbscan) for non-programmers. ASReview's absence from conda-forge shows it is not strictly required.

### Gaps
- I did not verify the PyPI licence fields of bertopic and hdbscan beyond their raw strings.
- I collected no data on how much desktop installers or hosted web services, compared with pip, contribute to adoption.

---

## 7. Pitfalls: scope creep, dependency rot, model downloads, maintenance burden, and how small teams avoided them

### Takeaway
The documented failure modes:
- dependency churn breaking imports (gensim with SciPy 1.13 and NumPy 2);
- single-maintainer bottlenecks (BERTopic: 483 open issues and PRs, no release for 12 months);
- popular packages going dormant (Top2Vec: no push since November 2024; gensim: no push since November 2025);
- projects stopping at a "feature freeze" once the research output is done.

Small teams that lasted built a shared core, templates and CI, cultivated contributors, reused existing tools, and secured institutional or national funding for a full-time core.

### Cited Findings
- SciPy 1.13 removed `scipy.linalg.triu`, breaking `import gensim`. Users had to pin SciPy 1.12 — [gensim Google Group](https://groups.google.com/g/gensim/c/eEgDu8Fuobw); [gensim PR #3524](https://www.github.com/piskvorky/gensim/pull/3524)
- In March 2025 maintainers said gensim "hasn't yet been updated to work with numpy 2+" — [gensim Google Group](https://groups.google.com/g/gensim/c/mNKIPCeFju8)
- gensim 4.4.0 was released on 2025-10-18, and the repository's last push was 2025-11-01, more than 13 months before the access date — [PyPI](https://pypi.org/pypi/gensim/json); [GitHub API](https://api.github.com/repos/piskvorky/gensim)
- Top2Vec's last release (1.0.36) and last push were both on 2024-11-14. It has 3,117 stars, 84 open issues and PRs, and about 2.4k downloads a month — [PyPI](https://pypi.org/pypi/top2vec/json); [GitHub API](https://api.github.com/repos/ddangelov/Top2Vec); [pypistats](https://pypistats.org/api/packages/top2vec/recent)
- BERTopic has 483 open issues and PRs, and its last PyPI release was 0.17.4 (2025-12-03), even though commits continued into December 2026 — [GitHub API](https://api.github.com/repos/MaartenGr/BERTopic); [PyPI](https://pypi.org/pypi/bertopic/json)
- Scientific OSS dormancy: a feature or milestone freeze outnumbers "research output completion" 5.4 to 1 among resolvable cases, and non-sustained revivals outnumber sustained ones 2.14 to 1 — [arXiv 2606.20966](https://arxiv.org/abs/2606.20966)
- Academic participants are associated with shorter project lifespans, and downstream dependencies with longer ones — [arXiv 2504.18971](https://arxiv.org/abs/2504.18971)
- JOSS 2026 rules out "single-use codebases" and asks for "real or credible reuse and sustained value" — [JOSS blog](https://blog.joss.theoj.org/2026/01/preparing-joss-for-a-generative-ai-future)
- scverse lessons — [deRSE26 slides](https://pmbio.github.io/deRSE-2026-scverse-slides):
  - Shared templates, CI/CD and dependency management reduce developer overhead.
  - "Let real scientific needs drive development."
  - Reuse and interoperate rather than rebuild.
  - Contribute modular components.
  - Part-time or volunteer staffing is the core constraint, which the DFG full-time positions address.
- bibliometrix sustains development through a university spin-off (K-Synth Srl) and recurring training — [bibliometrix.org](https://www.bibliometrix.org/biblioshiny/)
- In LLM features, the model choice churns: bibliometrix's Biblio AI went through several Gemini and Gemma model changes between v5.0 (May 2025) and v5.5.0 (August 2026), including retiring Gemini 2.5 Flash — [CRAN NEWS](https://stat.ethz.ch/CRAN/web/packages/bibliometrix/NEWS)

### Inferences
- gensim is the highest-risk dependency: LGPL, slow NumPy 2 support, a dormant repository. If it is used only for Phrases and coherence, a lighter replacement or a strict pin plus CI against new NumPy and SciPy releases limits the exposure.
- LLM model ids, like Hugging Face model revisions, need pinning and a fallback policy. The bibliometrix changelog shows models being retired within months.
- "Feature freeze after the paper" is the most common dormancy cause. A post-publication maintenance plan is the explicit counter: a release cadence, a named maintainer, and a host institution.

### Gaps
- I retrieved no measured maintenance-hours or cost figures for small academic tools.
- No sourced post-mortems from abandoned bibliometric or topic-modelling tools were found.
- Model-download failure rates (Hugging Face availability, gated models) were not researched.
