# Text-analytic tools for literature reviews: Leximancer, QDA software with AI, topic-modelling toolkits, and computational literature review frameworks (state as of 10 December 2026)

Retrieval date for all live statistics (GitHub stars, release dates, PyPI/CRAN downloads, Crossref/Semantic Scholar citation counts): 10 December 2026. Older information is marked with its date. Where a fact came only from a search-engine summary (full text not read), this is flagged.

## 1. Leximancer: algorithm, current product, pricing, usage, criticisms

### Takeaway
Leximancer is a closed, commercial concept-mapping tool. It learns weighted "thesaurus" concept definitions from seed words, codes text in two-sentence blocks, and lays concepts out on a stochastic 2-D map with "theme" circles. Its own manual calls the map "indicative" rather than "a quantitative statement of fact" and says it should be re-run several times. As of December 2026 the vendor advertises "no LLMs" rather than adding generative AI. It publishes no prices, and the most recent public user guide is Release 5.0 (Dec 2021). Independent tests find it is much faster than manual coding but misses emotive and contextual concepts.

### Cited Findings

**Algorithm (from the vendor's User Guide, Release 5.0, dated 2 Dec 2021, and Release 4.5, dated 10 Mar 2021)**
- Concepts are "latent concept discovery": the definition of each concept is "the set of weighted terms … automatically learned from the text itself"; seed words are the starting point and "more appropriate central terms may be discovered, pushing the seeds away from the centre of the concept definition." — [Leximancer User Guide 5.0, §3.1.1](https://kangaroo-buffalo-xre9.squarespace.com/s/Leximancer-User-Guide-5.pdf)
- Automatic seed selection: Leximancer looks for words that "more frequently appear in the text and have more affiliated other words based on appearing together in text segments. The candidate seed words are ranked by how many other words are attached to that seed word based on co-occurrence." Users can also supply seeds manually. — [User Guide 5.0, §3.1.1](https://kangaroo-buffalo-xre9.squarespace.com/s/Leximancer-User-Guide-5.pdf)
- Thesaurus learning is iterative. Relevant words are added, and so are negatively correlated words ("words that rarely appear in sentence blocks containing the concept and frequently appear elsewhere"). The aim is to "discover clusters of words which can identify when in the text a concept is being discussed even when the seed words are not used." — [User Guide 5.0, §3.1.2](https://kangaroo-buffalo-xre9.squarespace.com/s/Leximancer-User-Guide-5.pdf)
- Tuning parameters:
  - "Concept Generality (1–21)" is "inversely related to the relevancy threshold required for a word to be included in the concept thesaurus".
  - The number of learning iterations "should ideally be between 3 and 8". Above 8, lower the threshold; if iterations are very low, raise it.
  - Thesaurus learning can be switched off, which turns concepts into keyword searches.
  - Learning type is "Normal" (seed-based) or "Supervised" (classifiers trained on tags or human codes).
  - "Learn From Tags" treats folder, file or speaker tags as seeds.
  — [User Guide 5.0, §5.5](https://kangaroo-buffalo-xre9.squarespace.com/s/Leximancer-User-Guide-5.pdf)
- Sentence blocks: "the co-occurrence is only measured within (and NOT across) blocks typically containing 2 sentences". A "Break at Paragraph" option stops blocks from crossing paragraph boundaries. Stop-list removal and name-like detection (capitalised tokens, with compound names bound into one token) happen at preprocessing. — [User Guide 5.0, §5.1](https://kangaroo-buffalo-xre9.squarespace.com/s/Leximancer-User-Guide-5.pdf)
- Map: "the mapping process finds a two dimensional projection of the original high dimensional co-occurrence matrix between the concepts. It must be emphasised that the process of generating this map is stochastic. Concepts on the map may settle in different positions with each generation of a new map." The guide recommends that "the clustering should be run several times from scratch"; "rotations and reflections are permitted variations." — [User Guide 5.0, §5.14](https://kangaroo-buffalo-xre9.squarespace.com/s/Leximancer-User-Guide-5.pdf)
- There are two layout algorithms: "Topical (Linear)", the default, and "Social Network (Gaussian)". "The Topical clustering algorithm is more stable than the Social, but will discover fewer indirect relationships. The cluster map should be considered as indicative and should be used for generating hypotheses … It is not a quantitative statement of fact." — [User Guide 5.0](https://kangaroo-buffalo-xre9.squarespace.com/s/Leximancer-User-Guide-5.pdf)
- Themes:
  - "Concepts that appear together often in the same pieces of text attract one another strongly, and so tend to settle near one another in the map space."
  - Themes are "a form of hierarchical clustering" and are heat-mapped by importance.
  - Theme Size opens at 33% and can be set from 10% to 65%.
  - "each theme takes its name from the most connected concept within that circle."
  — [User Guide 5.0, §3.3 and §5.14](https://kangaroo-buffalo-xre9.squarespace.com/s/Leximancer-User-Guide-5.pdf)
- Connectivity: "The size of a concept's dot reflects its connectivity … Connectivity in this sense is the sum of all the text co-occurrence counts of the concept with every other concept on the map." The brightness of the rays between concepts shows co-occurrence strength. — [User Guide 5.0, §3.3.2](https://kangaroo-buffalo-xre9.squarespace.com/s/Leximancer-User-Guide-5.pdf)
- Insight Dashboard statistics (category-versus-attribute profiling):
  - "Frequency" = P(attribute | category), shown on a log scale.
  - "Strength" = the reciprocal conditional probability, P(category | attribute).
  - "Prominence" "combines the Strength and Frequency scores using Bayesian statistics" and is described as an "absolute measure of correlation … [usable] to make comparisons over time."
  — [User Guide 5.0, §5.15](https://kangaroo-buffalo-xre9.squarespace.com/s/Leximancer-User-Guide-5.pdf)
- Release 5.0 added a "Topic Guide" for reviewing large document collections, along with the Concept Cloud, report tabs (Analyst Synopsis, Concepts, Thesaurus, Query, Summaries) and an online "LexiPortal". — [User Guide 5.0, Ch. 2–3](https://kangaroo-buffalo-xre9.squarespace.com/s/Leximancer-User-Guide-5.pdf); [Leximancer User Guide 4.5 (Mar 2021)](https://doc.leximancer.com/doc/LeximancerManual.pdf)
- Founding validation paper: Smith & Humphreys (2006), *Behavior Research Methods* 38(2), 262–279. Leximancer "employs two stages of co-occurrence information extraction—semantic and relational—using a different algorithm for each stage" (wording from the search-result abstract snippet). — [Springer](https://link.springer.com/article/10.3758/BF03192778)
- Citations of Smith & Humphreys (2006) on 10 Dec 2026: 931 (Crossref) and 1,217 (Semantic Scholar). The two indexes disagree. — [Crossref API](https://api.crossref.org/works/10.3758/BF03192778); [Semantic Scholar](https://www.semanticscholar.org/search?q=Evaluation%20of%20unsupervised%20semantic%20mapping%20of%20natural%20language%20with%20Leximancer%20concept%20mapping)

**Current product, AI features, pricing (Dec 2026)**
- leximancer.com lists Academic, Desktop & Portal and Science offerings and two tools: "Concept Explorer" (concept mapping for thematic analysis) and "Topic Guide" (uses "LexiReader" to build a subject index). The user manual it links is still v5.0. — [leximancer.com](https://www.leximancer.com/)
- The homepage positions Leximancer against generative AI ("No LLM's", "full control", "Zero hallucinations") and describes no LLM or GPT features. No prices are published, only "Quote Request", a "30-Day Free Trial", training and demo requests. — [leximancer.com](https://www.leximancer.com/)
- Aggregator listings give a starting price of A$750 per year (flat rate) with a free trial. One aggregator mentions "Leximancer 8" without a date or details. Neither claim appears on the vendor site, so both are unverified. — [Capterra](https://www.capterra.com/p/205199/Leximancer/); [Capterra AU](https://www.capterra.com.au/software/205199/leximancer); [SoftwareWorld](https://www.softwareworld.co/software/leximancer-reviews/)
- Vendor blog posts argue that Leximancer is more reproducible than manual coding because it "employs machine learning and Bayesian theory". These are vendor claims, not evidence. — [Leximancer blog: "Why Your Qualitative Research Isn't Reproducible"](https://www.leximancer.com/blog/nejglblz6lotackn6drfor7zxmtkna); [Leximancer blog: "5 Biggest Mistakes…"](https://www.leximancer.com/blog/2ikr25tgrbyo6cqd4oc4jwkx0o1obb)

**Use in tourism, management, health and review research**
- Goh & Wilk, "Showcasing Leximancer in tourism and hospitality research" (*Tourism Recreation Research* 49(5), 1005–1018; online Oct 2022):
  - It reviewed 33 tourism and 3 hospitality Leximancer papers from 2014–2020.
  - Data came mostly from online reviews, user-generated content, social media and news media.
  - Earlier studies "predominantly relied on thematic analysis only".
  - Australian researchers led, followed by Portugal and China.
  - The authors added a "tags' association" visual analysis.
  - The findings come from search-result summaries; the full text could not be fetched (HTTP 403).
  — [Bond University record](https://research.bond.edu.au/en/publications/showcasing-leximancer-in-tourism-and-hospitality-research-a-revie/); [DOI](https://doi.org/10.1080/02508281.2022.2129284)
- Klarin (2024), *International Journal of Consumer Studies*: guidelines for co-word (content co-occurrence) literature reviews. It compares Bibliometrix/Biblioshiny, Leximancer, NVivo and CiteSpace and gives a step-by-step VOSviewer protocol. Semantic Scholar shows 388 citations, a sign of heavy use as a methods reference. — [Wiley](https://onlinelibrary.wiley.com/doi/10.1111/ijcs.13031); [abstract via Semantic Scholar API](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1111/ijcs.13031?fields=title,abstract,citationCount)

**Documented criticisms and comparisons**
- Engstrom et al. (2022), *International Journal of Qualitative Methods* 21, compared Leximancer with manual content analysis on 20 hospital webcast transcripts:
  - Leximancer found 9 concepts, the manual analysis 12.
  - Leximancer's concepts mapped to 5 of the manual concepts, which accounted for 74% of manually tagged mentions.
  - "Leximancer missed concepts which required an emotional or contextual interpretation."
  - Leximancer took 21 hours (excluding learning time) against 73 hours for the manual analysis.
  — [DOI 10.1177/16094069221118993](https://doi.org/10.1177/16094069221118993)
- Harwood et al. (2015), *The Qualitative Report* 20(7): Leximancer is "not a panacea", still needs analytical sensitivity, and is best used as a cross-check on manual coding. This is from a search-result summary; the full text returned HTTP 403. — [eprints.soton.ac.uk](https://eprints.soton.ac.uk/378068/1/harwood2.pdf)
- Penn-Edwards (2010) on phenomenography found automatic analysis efficacious and free of coder bias. This is from a search snippet and is an older (2010) source. — [ResearchGate](https://www.researchgate.net/publication/45340673_Computer_Aided_Phenomenography_The_Role_of_Leximancer_Computer_Software_in_Phenomenographic_Investigation)
- A 2018 arXiv study compares topic-model reproducibility with semantic maps. It reports that topic structure is reproduced reliably across runs although the top-10 word lists vary, and warns about parameter dependency. — [arXiv 1806.01045](https://arxiv.org/pdf/1806.01045)
- Klarin (2024): "one advantage of VOSviewer against Leximancer is in the ability to conduct citation, co-citation, and bibliographic coupling analyses." In other words, Leximancer does no citation-network analysis. This is from the abstract and summary; the full text returned 403. — [Wiley](https://onlinelibrary.wiley.com/doi/10.1111/ijcs.13031)

### Inferences
- The vendor's own documentation supports the "black box and stochastic" critique. The map layout is a random-start optimisation whose result can change between runs, the theme count is set by a slider, and the core learning rule (relevance threshold, Bayesian weighting) is described only qualitatively. A transparent replacement can make a clear, checkable contribution by publishing the exact scoring, seeding and layout, fixing the seed, and reporting stability across reruns.
- Leximancer has no citation-network features and no topic-model comparison features. Wilden et al. (2018), per the project brief, had to combine separate tools (BibExcel to Gephi, plus Leximancer). This is a concrete integration gap.
- Leximancer's "no LLM" positioning (2026) leaves it without the LLM features its QDA competitors now ship. A transparent tool can offer both a deterministic, auditable concept map and optional, logged LLM layers.

### Gaps
- No primary 2023–2026 Leximancer release notes were found. Whether a "Leximancer 8" exists, and what it contains, is unverified.
- No official price list exists. The A$750/yr figure is aggregator-sourced.
- I found no reliable count of Leximancer-using papers in management or IS. OpenAlex rate-limited the query (HTTP 429), and Crossref metadata search covers only titles and abstracts (51 hits, not meaningful).
- I could not obtain the full Smith & Humphreys (2006) algorithm description (paywalled) or the Sotiriadou et al. (2014) NVivo-versus-Leximancer comparison.

## 2. QDA software with AI features (NVivo, ATLAS.ti, MAXQDA, Dedoose, QDA Miner/WordStat, KH Coder, Voyant)

### Takeaway
By 2026 the major commercial QDA packages ship LLM features (summaries, code suggestions, AI coding, chat over data, code grouping) built on third-party models: OpenAI for ATLAS.ti, Google Gemini for MAXQDA. Their vendor pages say nothing about determinism, reproducibility or validation. Peer-reviewed evaluations are few and small, and they recommend AI output only as a first pass that humans validate. Classical text-mining tools (WordStat, KH Coder, Voyant) offer co-occurrence, clustering and NMF or LDA topics, but no citation-network integration.

### Cited Findings

**ATLAS.ti**
- The official AI information page (last updated July 2026) lists:
  - Intentional AI Coding, which "Uses OpenAI's GPT model"; no version is specified.
  - Conversational AI (desktop and web), AI Summaries, and AI Auto-Transcription (43+ languages).
  - Sentiment Analysis & Opinion Mining.
  - Paper Search with AI Summaries (200M+ papers, web).
  - An ATLAS.ti MCP Server (Release 26.1) that connects to external clients such as Claude Desktop, Claude Code or LM Studio.
  — [atlasti.com/ai-info](https://atlasti.com/ai-info)
- The same page makes no statement on determinism, reproducibility, accuracy or validation. Its only performance claim is that AI-assisted coding "can reduce overall coding and analysis time by up to 90%". It also refers to "Lumivero's servers", which shows ATLAS.ti is now part of Lumivero, NVivo's publisher. — [atlasti.com/ai-info](https://atlasti.com/ai-info)
- Intentional AI Coding launched in the 2024 spring release (desktop and web). The 25.x and 26.x changelogs add a review-before-apply step for AI-suggested codes, multi-document Conversational AI, and wider availability of AI processing regions. — [ATLAS.ti spring release 2024](https://atlasti.com/spring-release-2024); [ATLAS.ti update history](https://atlasti.com/updates)
- The CAQDAS Networking Project (University of Surrey) published an independent "distinguishing features" review of ATLAS.ti 25 (Aug 2025). It was not read in detail. — [Surrey PDF](https://www.surrey.ac.uk/sites/default/files/2025-08/ATLAS.ti-v25-distinguishing-features.pdf)

**MAXQDA**
- AI Assist summarises documents, passages, coded segments and paraphrases. It suggests codes and subcodes, groups codes under new parent codes, supports AI coding, generates reports and offers AI Chat. — [MAXQDA help: What is AI Assist?](https://www.maxqda.com/help/ai-assist/what-is-ai-assist)
- 26.1 (released 10 Feb 2026) added multi-document AI Coding (one code across up to 50 documents) and in-project translation. Imported MAXQDA Tailwind projects now bring their AI reports with them. — [MAXQDA 26.1](https://www.maxqda.com/blogpost/maxqda-26-1)
- 26.4 added user instructions to steer code suggestions and "Chat with your Code System". — [MAXQDA 26.4](https://www.maxqda.com/blogpost/maxqda-update-26-4)
- 27.0 (blog dated 5 Oct 2026):
  - "Group Codes" proposes parent codes for a flat code system.
  - "Local AI" (AI Assist Premium) connects to a self-hosted LLM, with the caveat that "Results may be less accurate and responses slower".
  - "All AI features now run on the newest available Google Gemini models."
  - Nothing is said about reproducibility.
  — [MAXQDA 27.0](https://www.maxqda.com/blogpost/maxqda-update-27-0)
- MAXQDA Tailwind is a separate, AI-first product with its own pricing. This comes from a third-party blog. — [Skimle blog](https://skimle.com/blog/maxqda-pricing-2026)

**NVivo (Lumivero)**
- The NVivo 15 AI Assistant summarises content and suggests child codes. Sentiment autocoding now uses generative AI from 15.4.0 (dated 10 Mar 2026 per search summary). Theme-based autocoding was removed in 15.4. AI-created content is labelled "AI" in "Created By", described as supporting EU AI Act compliance. — [Lumivero: NVivo 15 Windows release notes](https://community.lumivero.com/s/article/TRC-Release-Notes-NVivo-15-Windows?language=en_US); [Lumivero: AI Assistant (NVivo 15 Windows)](https://community.lumivero.com/s/article/NV15Win-Content-ai-ai-assistant?language=en_US); [Lumivero: autocode sentiment](https://community.lumivero.com/s/article/NV15Win-Content-coding-auto-detect-code-sentiment?language=en_US)
- NVivo computes κ on overlapping character spans, which can inflate agreement when coders agree on broad spans. — [Taylor & Francis, Int. J. Social Research Methodology (2025)](https://www.tandfonline.com/doi/full/10.1080/13645579.2025.2595072)

**Dedoose, Provalis (QDA Miner/WordStat), KH Coder, Voyant**
- Dedoose 10 (released 31 Mar 2025) added "Auto-Coding and Text Analytics", mass code merging and deletion, and codebook export with metadata. No method documentation was found. — [Dedoose 10](https://www.dedoose.com/release-features/dedoose-10)
- WordStat (Provalis):
  - Topic extraction by "a combination of natural language processing and statistical analysis (NNMF or factor analysis)", with overlapping topics.
  - Hierarchical clustering and MDS, proximity plots with co-occurrence windows (case, sentence, paragraph, n-word), and link-analysis network graphs.
  - Dictionaries, and Naive Bayes and KNN classifiers with cross-validation.
  - No LLM features are described (tagline: "Powered by AI since 1998").
  — [Provalis WordStat features](https://provalisresearch.com/products/content-analysis-software/wordstat-features/); [QDA Miner features](https://provalisresearch.com/products/qualitative-data-analysis-software/qda-miner-features/)
- KH Coder is open source for quantitative content analysis: word frequencies, POS, clustering and correlation maps. Wikipedia lists 2.00f (Dec 2015) as stable and 3.Beta.01 (Mar 2020). The GitHub repo had 339 stars and was last pushed on 5 Nov 2026. — [Wikipedia: KH Coder](https://en.wikipedia.org/wiki/KH_Coder); [GitHub ko-ichi-h/khcoder](https://github.com/ko-ichi-h/khcoder)
- Voyant Tools:
  - The "Topics" tool runs jsLDA (by David Mimno) on, by default, only the first 1,000 words of each document.
  - "Every time topic modelling is run you are likely to get different results" because it starts from random assignments.
  - The GitHub repo had 143 stars.
  — [Voyant docs: Topics tutorial](https://voyant.lincsproject.ca/docs/tutorial-topics.html); [GitHub voyanttools/Voyant](https://github.com/voyanttools/Voyant)

**Evaluations of AI coding reliability**
- Schueller, Trettin & Huber (2026), *IJQM* 25, ran 101 cycles of MAXQDA AI deductive coding:
  - AI codes captured 64–66.5% of manually coded segments on average.
  - They were "broader in scope and less fine-grained".
  - 47.6% of AI-coded segments did not align with manual coding.
  - Highly complex, narrowly targeted instructions gave the most stable results.
  - The authors recommend a hybrid workflow in which humans give final judgement.
  — [DOI 10.1177/16094069251407046](https://doi.org/10.1177/16094069251407046)
- Williamson, van Rooyen & Dry (2025), *IJQM*: an action-research framework for coding "in tandem" with ATLAS.ti AI. Per a search-result summary, AI coded 58.7% fewer segments than human coders; the full text was not read. — [DOI 10.1177/16094069241306551](https://journals.sagepub.com/doi/10.1177/16094069241306551)
- A *Quality & Quantity* (2026) paper notes that AI coding in ATLAS.ti, NVivo and MAXQDA "has remained underresearched". — [Springer PDF](https://link.springer.com/content/pdf/10.1007/s11135-026-03036-x.pdf)
- Ayik et al. (2026) reportedly found that ATLAS.ti AI themes matched 16.7% of six human themes, against three matches for MAXQDA AI Assist. This is relayed only by vendor or competitor pages (MAXQDA blog, Evidano) and was not verified. — [MAXQDA blog](https://www.maxqda.com/blogpost/qda-software-comparison); [Evidano](https://www.evidano.com/alternatives)

### Inferences
- Commercial QDA AI features are designed for coding interview data, not for corpus-level synthesis of thousands of abstracts with citation metadata. None of them reads bibliographic records with references, so none links themes to citation clusters.
- None of the vendor documentation fetched reports model versions per run, prompts, seeds or temperature, or rerun stability. A tool that logs model ID, prompt hash and outputs per run, as Batch API workflows allow, would be ahead on transparency.
- The finding most often repeated across evaluations is that "AI codes are broader and less granular, so humans must validate". This argues for built-in agreement metrics (AI against human sample) and audit sampling.

### Gaps
- I found no independent evaluations of NVivo's or Dedoose's AI coding, and no published reproducibility tests (same prompt rerun) for any QDA vendor.
- QDA Miner/WordStat version numbers and any 2025–2026 LLM additions were not confirmed.
- I did not verify whether KH Coder 3 has been formally released after 3.Beta (2020).

## 3. Topic-modelling software for researchers

### Takeaway
BERTopic dominates adoption among embedding-based tools: about 318k PyPI downloads a month and about 3.6k Semantic Scholar citations. It covers dynamic, hierarchical, guided, seeded, zero-shot, online and LLM-labelled variants but has no built-in evaluation metrics. STM remains the reference for covariate (structural) modelling in social science. LLM-native approaches (TopicGPT, LLooM) generate natural-language topics or concepts with inclusion criteria and supporting quotes, but have small user bases. OCTIS is the main evaluation and hyperparameter-optimisation toolkit. Most tools assume programming skills, and several (Top2Vec, LLooM, CTM) have slowed maintenance.

### Cited Findings

Adoption and maintenance (all retrieved 10 Dec 2026):

| Tool | Key capabilities (source) | GitHub stars / last push / latest release | Downloads (last 30 days) | Citations of main paper |
|---|---|---|---|---|
| BERTopic | Guided, supervised, semi-supervised, manual, multi-topic distributions, hierarchical, class-based, dynamic (topics over time), online/incremental, multimodal, multi-aspect, LLM text-generation representations, zero-shot, merge models, seed words; 12 visualisation functions; docs say evaluation is "rather difficult" and subjective, and no metrics are built in ([BERTopic docs](https://maartengr.github.io/BERTopic/index.html)) | 8,006 / 2026-12-06 / v0.17.4 (2025-12-03) ([GitHub](https://github.com/MaartenGr/BERTopic)) | 317,709 PyPI ([pypistats](https://pypistats.org/packages/bertopic)) | 3,593 (S2; arXiv 2022) ([Semantic Scholar](https://www.semanticscholar.org/arxiv/2203.05794)) |
| STM (R) | Topic models with document-level covariates; model selection, visualisation, topic–covariate regressions ([CRAN stm 1.3.10, 2026-11-12](https://cran.r-project.org/package=stm)) | 420 / 2026-11-12 ([GitHub](https://github.com/bstewart/stm)) | 5,628 CRAN ([cranlogs](https://cranlogs.r-pkg.org/downloads/total/last-month/stm)) | 1,365 (Crossref, JSS 2019) ([Crossref](https://api.crossref.org/works/10.18637/jss.v091.i02)); S2 shows only 37, apparently a mis-index |
| MALLET (Java) | Classic Gibbs-sampling LDA toolkit (used e.g. by Hannigan et al. 2019) | 1,032 / 2026-08-04 / v2.1.1 (2026-08-04) ([GitHub](https://github.com/mimno/Mallet)) | n/a | n/a |
| Top2Vec | Joint document/word embedding topics | 3,117 / 2024-11-14 / 1.0.34 (2023-11-16) ([GitHub](https://github.com/ddangelov/Top2Vec)) | 2,405 PyPI ([pypistats](https://pypistats.org/packages/top2vec)) | 575 (S2) |
| tomotopy | Fast C++ Gibbs-sampling topic models for Python | 603 / 2026-02-21 / v0.14.0 (2026-02-21) ([GitHub](https://github.com/bab2min/tomotopy)) | 7,524 PyPI ([pypistats](https://pypistats.org/packages/tomotopy)) | n/a |
| Gensim | LDA/LSI, Phrases, coherence models | 16,520 / 2025-11-01 / 4.4.0 (2025-10-16) ([GitHub](https://github.com/piskvorky/gensim)) | 2,710,109 PyPI ([pypistats](https://pypistats.org/packages/gensim)) | n/a |
| OCTIS | Classical and neural models; "state-of-the-art evaluation metrics"; Bayesian-optimisation hyperparameter search; web dashboard (README) | 809 / 2026-06-21 / no releases ([GitHub](https://github.com/MIND-Lab/OCTIS)) | 509 PyPI ([pypistats](https://pypistats.org/packages/octis)) | n/a (EACL 2021 demo) |
| TopicGPT | LLM-prompted topic generation: `generate_topic_lvl1/lvl2` (two-level hierarchy), `refine_topics` (merge or remove), `assign_topics` "along with a quote that supports the assignment", `correct_topics` (README) | 431 / 2026-06-15 / v0.2.2 (2024-11-10) ([GitHub](https://github.com/chtmp223/topicGPT)) | 195 PyPI ([pypistats](https://pypistats.org/packages/topicgpt-python)) | 120 (Crossref) / 313 (S2), NAACL 2024 ([DOI](https://doi.org/10.18653/v1/2024.naacl-long.164)) |
| LLooM | "Concept induction": LLM produces high-level concepts "defined by explicit inclusion criteria in natural language"; Workbench with concept overview, concept matrix and detail views; supports exploratory and "theory-driven confirmatory analysis" (README) | 174 / 2025-06-04 / v0.8 (2024-11-05) ([GitHub](https://github.com/michelle123lam/lloom)) | 218 PyPI ([pypistats](https://pypistats.org/packages/text-lloom)) | 63 (Crossref) / 175 (S2), CHI 2024 ([DOI](https://doi.org/10.1145/3613904.3642830)) |
| FASTopic | Pretrained-transformer topic model (NeurIPS 2024) | 171 / 2026-08-13 / none ([GitHub](https://github.com/BobXWu/FASTopic)) | 499 PyPI ([pypistats](https://pypistats.org/packages/fastopic)) | 76 (S2) |
| Contextualized Topic Models | Contextual embeddings plus neural topic model (ACL 2021) | 1,276 / 2025-07-24 / none ([GitHub](https://github.com/MilaNLProc/contextualized-topic-models)) | 548 PyPI ([pypistats](https://pypistats.org/packages/contextualized-topic-models)) | 466 (S2) |
| keyATM (R) | Keyword-assisted topic models | 120 / v0.5.5 (2026-01-19) ([GitHub](https://github.com/keyATM/keyATM)) | 869 CRAN ([cranlogs](https://cranlogs.r-pkg.org/downloads/total/last-month/keyATM)) | n/a |
| seededlda (R) | Seeded sequential LDA ([CRAN 1.5.0, 2026-12-09](https://cran.r-project.org/package=seededlda)) | 78 ([GitHub](https://github.com/koheiw/seededlda)) | 1,314 CRAN ([cranlogs](https://cranlogs.r-pkg.org/downloads/total/last-month/seededlda)) | n/a |
| TopMost / Turftopic | Neural topic-model toolkit / embedding-based topic models | TopMost 294 stars, v0.0.2 (2024-03) ([GitHub](https://github.com/BobXWu/TopMost)) | Turftopic 3,067 PyPI ([pypistats](https://pypistats.org/packages/turftopic)) | n/a |

"S2" citation counts come from the Semantic Scholar Graph API title match, queried 10 Dec 2026 ([API](https://api.semanticscholar.org/graph/v1/paper/search/match?query=Top2Vec&fields=title,citationCount)). Crossref counts come from api.crossref.org/works/{DOI}. Download counts: PyPI for the 30 days before 10 Dec 2026 ([pypistats API](https://pypistats.org/api/packages/bertopic/recent)). CRAN for 10 Nov to 9 Dec 2026 ([cranlogs](https://cranlogs.r-pkg.org/downloads/total/last-month/stm)). For comparison, bibliometrix had 36,197 CRAN downloads in the same window, v5.6.0 (30 Nov 2026), and 686 GitHub stars. — [cranlogs bibliometrix](https://cranlogs.r-pkg.org/downloads/total/last-month/bibliometrix); [GitHub bibliometrix](https://github.com/massimoaria/bibliometrix)

- Validation and evaluation tools: OCTIS optimises hyperparameters "for a given metric using Bayesian Optimization". — [OCTIS README](https://github.com/MIND-Lab/OCTIS)
- Ying, Montgomery & Stewart (2022) provide crowdsourced procedures and software for validating topics and researcher-assigned labels. — [Political Analysis 30(4), 570–589](https://www.cambridge.org/core/journals/political-analysis/article/topics-concepts-and-measurement-a-crowdsourced-procedure-for-validating-topics-as-measures/F28DC93AFD4C8DE63CC235BC6D684257)
- The R package oolong (validation tests) had 708 CRAN downloads in the window. — [cranlogs oolong](https://cranlogs.r-pkg.org/downloads/total/last-month/oolong)
- Run-to-run variability: the arXiv reproducibility study reports a stable topic structure but variable top-word lists. — [arXiv 1806.01045](https://arxiv.org/pdf/1806.01045)
- A 2025 BERTopic discourse-analysis paper warns that BERTopic "risks being a 'black box'". — [arXiv 2508.19099](https://arxiv.org/pdf/2508.19099)

### Inferences
- No single toolkit combines (a) covariate or temporal modelling of STM quality, (b) embedding topics, (c) LLM concept labelling with inclusion criteria, (d) built-in validation such as intrusion tests, stability and coherence, and (e) bibliographic metadata. Researchers glue these together themselves.
- Non-programmers are served by GUI tools (Leximancer, QDA suites, Voyant, Biblioshiny) that have weak validation. Programmers are served by libraries that have no reporting layer. A config-driven CLI plus dashboard with auto-generated validation and methods reports sits in a gap between the two.
- LLM-native topic tools (TopicGPT, LLooM) have attracted academic citations but few users, measured in hundreds of downloads a month. Their key features are quote-grounded assignment and explicit natural-language criteria. These are good features to borrow for transparent LLM labelling.

### Gaps
- I did not verify detailed feature lists for MALLET, tomotopy, Top2Vec and FASTopic (README or docs not read). Citation counts for OCTIS, MALLET and tomotopy were not retrieved: OpenAlex returned HTTP 429 and Semantic Scholar failed to match.
- Semantic Scholar's 37 citations for the stm JSS paper conflicts with Crossref's 1,365; Crossref is the more plausible figure.
- I found no systematic usability study of these toolkits for non-programmers.

## 4. Computational literature review frameworks and validation guidance: what they require from tools

### Takeaway
The management-methods literature (Antons et al. 2023; Hannigan et al. 2019; Schmiedel et al. 2019; Kunisch et al. 2023) presents computational reviews as iterative, human-interpreted processes. It requires explicit design decisions, alignment of algorithm with review purpose, and documented reporting. The social-science validation literature (Grimmer/Roberts/Stewart 2022; Ying et al. 2022; Bernhard-Harrer et al. 2025) shows that validation is essential but rarely standardised or fully reported. Tools should therefore support several validation methods, qualitative inspection, and transparent reporting rather than a single metric.

### Cited Findings
- Antons, Breidbach, Joshi & Salge, "Computational Literature Reviews: Method, Algorithms, and Roadmap", *Organizational Research Methods* 26(1) (online 9 Mar 2021, issue 2023):
  - "actionable methodological guidance on how to design, conduct, and document such computationally augmented literature reviews is lacking".
  - They propose "a six-step roadmap, covering the CLR process from identifying the review objectives to selecting algorithms and reporting findings", identify "critical design decisions and typical challenges for each step", and tailor CLRs to "four conceptual review goals".
  - Citations: 130 (Crossref) or 150 (S2).
  — [SAGE](https://journals.sagepub.com/doi/abs/10.1177/1094428121991230); [Crossref](https://api.crossref.org/works/10.1177/1094428121991230); [Semantic Scholar](https://www.semanticscholar.org/paper/Computational-Literature-Reviews:-Method,-and-Antons-Breidbach/95a66035c591c42a6ada343802d759540e11439e)
- Hannigan et al. (2019), *Academy of Management Annals* 13(2), 586–632 (Crossref 564 citations):
  - They define rendering as "a three-part process of generating provisional knowledge by iterating between selecting and trimming raw textual data, applying algorithms and fitting criteria to surface topics, and creating and building with theoretical artifacts, such as processes, causal links, or measures". The three parts are rendering corpora, rendering topics and rendering theory.
  - They contrast a "logic of accuracy" (perplexity, log-likelihood, coherence) with a "logic of fit as validity". Citing Chang et al. (2009): "topic models that perform better on quantitative metrics tend to infer topics that humans judge to be semantically less meaningful".
  - They stress semantic (internal) and predictive (external) validity (DiMaggio et al. 2013), with expert evaluators choosing among models (Kaplan & Vakili, 2015).
  - Their own review used Jupyter notebooks "to track and visually annotate our process" and MALLET for LDA.
  — [Author PDF](https://keyvanvakili.github.io/files/topic_modeling.pdf); [DOI](https://doi.org/10.5465/annals.2017.0099)
- Schmiedel, Müller & vom Brocke (2019), *ORM* 22(4) (online 2018; Crossref 282 citations): a step-by-step tutorial on structural topic modelling for organisational research. Its example (organisational culture) relates inductively found topics to covariates, here employees' culture ratings. — [DOI 10.1177/1094428118773858](https://doi.org/10.1177/1094428118773858); [Semantic Scholar TLDR](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1177/1094428118773858?fields=title,tldr)
- Kunisch, Denyer, Bartunek, Menz & Cardinal, "Review Research as Scientific Inquiry", *ORM* 26(1) (online Dec 2022; Crossref 259 citations): "the alignment of purpose and methods is crucial for high-quality review research". It discusses review purposes and "criteria for assessing review research's rigor and impact". — [DOI 10.1177/10944281221127292](https://doi.org/10.1177/10944281221127292)
- Grimmer, Roberts & Stewart, *Text as Data* (Princeton UP, 2022) is organised around representation, discovery, measurement, prediction and causal inference. Relevant sections include "An Agnostic Approach to Text Analysis" (2.5), "Validations are Essential and Depend on the Theory and the Task" (2.7.6) and a "Checking Performance" chapter. Structure taken from table-of-contents snippets; full text not read. — [Princeton University Press](https://press.princeton.edu/books/paperback/9780691207551/text-as-data)
- The "validate, validate, validate" principle (Grimmer & Stewart 2013), as restated by Ying et al.: "confidence in the topics as measures comes from the validation that comes after the model is fit". — [Ying, Montgomery & Stewart 2022 (NSF PAR copy)](https://par.nsf.gov/servlets/purl/10427560)
- Egami et al. argue that iterative discovery threatens causal inference and propose a train/test split between discovery and estimation documents. — [arXiv 1802.02163](https://arxiv.org/pdf/1802.02163.pdf)
- Ying, Montgomery & Stewart (2022): "extensive model validation is increasingly rare, or at least not systematically reported in papers and appendices". — [Political Analysis](https://www.cambridge.org/core/journals/political-analysis/article/topics-concepts-and-measurement-a-crowdsourced-procedure-for-validating-topics-as-measures/F28DC93AFD4C8DE63CC235BC6D684257)
- Bernhard-Harrer, Ashour, Eberl, Tolochko & Boomgaarden, "Beyond standardization", *Political Science Research and Methods* 14(3), 833–851 (online 30 Jun 2025; issue July 2026):
  - It reviewed 789 topic-model studies (2004 to Mar 2022) that mention validation.
  - Method shares: model comparison 61.2%, internal qualitative inspection 54.2%, error-rate analysis 44.5%, downstream tasks 40.6%, information-theory metrics 24.2%, external qualitative inspection 22.4%, distinctiveness of top words 22.3%, similarity/distance metrics 8.4%.
  - Studies used about four individual methods on average. There was no convergence toward a standard.
  - Recommendations: report how and why the model was validated, combine methods, use qualitative criteria with "thick descriptions", and do not use downstream results to confirm hypotheses post hoc.
  — [Cambridge Core](https://www.cambridge.org/core/product/1D92CCD7C51491C9F6BE490BA5B434C4/core-reader)
- Klarin (2024) gives step-by-step guidelines for co-word reviews. It frames the contributions of algorithmic content analysis as "taxonomies, definitions, classifications, typologies, comparisons, and theoretical development" and notes generative AI (ChatGPT, Elicit, Scite and others) as a future direction. — [Wiley](https://onlinelibrary.wiley.com/doi/10.1111/ijcs.13031)

### Inferences
Tool requirements implied by these frameworks:
1. An explicit, recorded decision log covering corpus selection and trimming, preprocessing, algorithm, and number of topics or themes (Antons; Hannigan).
2. Comparison of several models or configurations (61% of studies do this, per Bernhard-Harrer).
3. Support for qualitative inspection: representative documents and quotes per theme (Hannigan; Bernhard-Harrer).
4. Human validation instruments such as word and topic intrusion and label validation (Ying et al.).
5. External validation: themes against covariates, time and events (Hannigan; Schmiedel/STM).
6. Reporting that ties purpose to method (Kunisch).
7. Separation of discovery from confirmation (Egami et al.).

Few tools generate a validation or methods report automatically. This is a plausible differentiator.

### Gaps
- The exact six steps and four review goals of Antons et al. (2023) could not be read (paywalled); only the abstract was used.
- The full text of Grimmer, Roberts & Stewart was not consulted.
- I found no management-specific 2024–2026 reporting standard for topic models. A targeted search returned only generic ML and health modelling guidance.
- Bernhard et al. (2023, *Computational Communication Research*) and Maier et al. (2018), cited by Bernhard-Harrer as guidance, were not retrieved.

## 5. Combining text mining with bibliometric networks: workflows and frictions

### Takeaway
Published reviews typically chain separate tools: VOSviewer, CiteSpace or bibliometrix for citation and co-citation networks, and Leximancer, NVivo or VOSviewer co-word maps for content. They then interpret the content of citation clusters by hand. bibliometrix 5.6.0 (Nov 2026) is converging on an integrated offering: coupling maps with modularity, a new thematic-evolution lineage measure, and a Gemini-based "Biblio AI" commentary. Its own changelog shows that AI commentary cited documents outside the collection.

### Cited Findings
- Klarin (2024): VOSviewer's advantage over Leximancer is citation, co-citation and bibliographic-coupling analysis. The guide compares Bibliometrix/Biblioshiny, Leximancer, NVivo and CiteSpace for content co-occurrence reviews. — [Wiley](https://onlinelibrary.wiley.com/doi/10.1111/ijcs.13031)
- A typical chain from a technology-mining review: VOSviewer co-citation and bibliographic coupling to cluster literature, then content analysis of each cluster. — [PMC10767374](https://pmc.ncbi.nlm.nih.gov/articles/PMC10767374/)
- VOSviewer builds co-citation and bibliographic-coupling networks of publications, journals and authors, using fractional counting. — [van Eck & Waltman, "Visualizing bibliometric networks"](https://www.vosviewer.com/media/download/f-x2.pdf)
- bibliometrix 5.6.0 (CRAN, 30 Nov 2026), from its NEWS file:
  - Bibliographic coupling "is back in the menu" in Biblioshiny after 5.5.0 had dropped it.
  - `couplingMap()` now returns modularity.
  - `thematicEvolution()` adopts a new lineage-strength measure (weighted inclusion index plus PageRank importance index) from Aria et al. (2026, *Journal of Informetrics* 20, 101877).
  - A new `plotThematicLayers()` draws stacked thematic maps.
  - Biblio AI uses Google Gemini models through a user API key. A fix notes that "Biblio AI could cite publications that are not in the collection".
  — [bibliometrix NEWS.md](https://github.com/massimoaria/bibliometrix/blob/master/NEWS.md)
- The citation counts of the leading science-mapping tools (S2, 10 Dec 2026) dwarf those of text-mining tools: VOSviewer software survey (*Scientometrics*, online 2009 / issue 2010) 21,635; bibliometrix (2017) 16,487. Compare Smith & Humphreys' Leximancer paper at 1,217. — [Semantic Scholar](https://www.semanticscholar.org/)
- Hannigan et al. note that topic modelling can help in "detecting novelty and emergence" and "developing inductive classification systems", among five theory-building contributions. These are uses that need linking to temporal and citation structure. — [Author PDF](https://keyvanvakili.github.io/files/topic_modeling.pdf)

### Inferences
- The frictions are mostly implied rather than documented. Separate exports per tool, manual re-keying of cluster memberships, no shared document IDs between a citation-cluster tool and a text-mining tool, and stochastic outputs in both (Leximancer layouts; Louvain or Leiden runs) make the combined analysis hard to reproduce. Wilden et al. (2018), as described in the project brief, show this chain (BibExcel to Gephi, plus Leximancer).
- bibliometrix is the nearest open competitor for "themes linked to citation clusters over time". Its thematic maps, however, are keyword co-occurrence (author keywords or Keywords Plus), not abstract-level concept learning or topic models. Its AI layer is a free-text commentary, not structured extraction with validation.

### Gaps
- I found no published study that explicitly reports frictions in a Leximancer plus VOSviewer (or Gephi) workflow. The search found no paper combining exactly Leximancer concept maps with VOSviewer coupling; Klarin's comparison is the closest.
- Klarin's full text, with any detailed workflow and friction discussion, was not accessible (HTTP 403).

## 6. Unmet needs and missing capabilities

### Takeaway
Across the evidence there is no tool that is simultaneously (a) a transparent, deterministic Leximancer-style concept map; (b) linked to citation clusters (coupling, co-citation, main path) through shared document IDs; (c) able to track theme evolution with stability diagnostics; (d) equipped with built-in multi-method validation and an exportable methods or validation report; and (e) offering optional LLM extraction whose prompts, models and outputs are logged and checked against human samples. Each existing tool covers one or two of these.

### Cited Findings
- Leximancer maps are stochastic and "indicative", and must be rerun to check stability. Theme granularity is a slider (10–65%). — [Leximancer User Guide 5.0](https://kangaroo-buffalo-xre9.squarespace.com/s/Leximancer-User-Guide-5.pdf)
- Leximancer misses emotive and contextual concepts against manual coding: 9 concepts against 12, 5 matched. — [Engstrom et al. 2022](https://doi.org/10.1177/16094069221118993)
- BERTopic's documentation offers no evaluation metrics ("rather difficult", subjective). — [BERTopic docs](https://maartengr.github.io/BERTopic/index.html)
- Voyant topic results change at every run. — [Voyant docs](https://voyant.lincsproject.ca/docs/tutorial-topics.html)
- Validation is not standardised and is often unreported. — [Bernhard-Harrer et al. 2025](https://www.cambridge.org/core/product/1D92CCD7C51491C9F6BE490BA5B434C4/core-reader); [Ying et al. 2022](https://www.cambridge.org/core/journals/political-analysis/article/topics-concepts-and-measurement-a-crowdsourced-procedure-for-validating-topics-as-measures/F28DC93AFD4C8DE63CC235BC6D684257)
- Guidance on documenting computational reviews was "lacking", which motivated the CLR roadmap. — [Antons et al.](https://journals.sagepub.com/doi/abs/10.1177/1094428121991230)
- QDA AI features publish no reproducibility or validation information. They rely on third-party LLMs (OpenAI for ATLAS.ti; Gemini for MAXQDA), and local models are flagged as "less accurate". — [ATLAS.ti AI info](https://atlasti.com/ai-info); [MAXQDA 27.0](https://www.maxqda.com/blogpost/maxqda-update-27-0)
- AI coding output is broader and less granular than human coding, and 47.6% of AI segments did not align. — [Schueller et al. 2026](https://doi.org/10.1177/16094069251407046)
- The bibliometrix AI commentary cited documents outside the corpus until fixed in 5.6.0. — [bibliometrix NEWS](https://github.com/massimoaria/bibliometrix/blob/master/NEWS.md)

### Inferences
Candidate capabilities that no surveyed tool provides together, given the project's existing features:
1. A deterministic, fully specified concept map (seeded layout, documented PPMI and community rules) with a rerun-stability report (for example, ARI or NMI across seeds). This answers the Leximancer guide's own "run several times" advice.
2. A theme-by-citation-cluster crosswalk: each concept or topic theme cross-tabulated against coupling and co-citation communities and main-path papers, using a shared document UID. Neither Leximancer nor the QDA suites can do this, and bibliometrix does it only with keywords.
3. Theme-evolution tables in the Wilden Appendix-A5 style, with drift and lineage metrics. bibliometrix now has a lineage measure (Aria et al. 2026), which is a benchmark to compare against.
4. Construct and variable maps from LLM structured extraction, using quote-grounded assignment (TopicGPT) and explicit inclusion criteria (LLooM). Each run would log model, prompt and parameters, and would report agreement on a human-coded sample, since evaluations stress hybrid validation.
5. A generated validation and methods report covering model comparison, intrusion or label tests (Ying et al.), coherence, stability and external validity against covariates. It would report the combinations Bernhard-Harrer et al. recommend, and map each step to the CLR roadmap (Antons) and purpose–method alignment (Kunisch).
6. A discovery/confirmation split option (Egami et al.).
7. Exportable artefacts in open formats (Parquet, JSON, GEXF) so that maps feed into VOSviewer or Gephi and can be audited.

Accessibility for non-programmers (dashboard or GUI) is a remaining gap. Researchers outside computing still choose Leximancer, the QDA suites and Biblioshiny for their interfaces.

### Gaps
- No survey of researchers' stated needs for computational review tools (for example, user interviews or questionnaires) was found in this search.
- No quantitative market data (user numbers, licence counts) was found for Leximancer or the QDA vendors.
- I did not systematically search whether any 2025–2026 open-source project already offers a transparent Leximancer clone combined with bibliometric coupling. None surfaced incidentally.
