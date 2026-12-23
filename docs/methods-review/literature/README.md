# Literature for the methods review

PDFs live in `docs/reference/methods/<ID>.pdf`. That folder is gitignored, because the
papers are copyrighted. Every entry below was resolved on 2026-12-10 against OpenAlex
(title, year, first author, DOI), and the items not indexed there were resolved against
the arXiv API or the ACL Anthology. A PDF marked "on disk" was downloaded from an
open-access source and accepted only if its first pages contain the expected title.

**Status:** "✓ on disk" = downloaded and checked. "**you supply**" = no open copy found;
please save it as `docs/reference/methods/<ID>.pdf` (via TUM access). "optional" =
needed only as a citation, get it later.

**Years:** OpenAlex gives the year of first online publication. For journal articles
that appeared in a later issue, the card cites the issue year. Examples: Antons et al.
(online 2021, *ORM* 26(1), 2023); Liu & Lu (online 2011, *JASIST* 63(3), 2012). Check
the issue year when an entry moves into `../REFERENCES.md`.

## Reading protocol

Reading happens one stage ahead, just in time: one Sonnet agent per paper, in waves of
≤ 8. Each agent writes `notes/<ID>.md` using exactly this template. The stage session
then checks every number it relies on against the PDF before logging the source in
`../REFERENCES.md`.

```markdown
# <ID>: <Authors> (<year>). <Title>. <Venue>.
DOI/arXiv: <…> · PDF: docs/reference/methods/<ID>.pdf · read: <date>, <model>, pages <all | list>

## What it establishes that matters for litsynth
<one paragraph, no adjectives>

## Definitions and formulas we may adopt
<exact definitions, equations with their numbers, default parameter values, each with
section/page locator>

## Evidence
<datasets, sizes, the numbers that support the claim, each with table/figure/page>

## Conditions and limitations
<when the result does not hold; what the authors say they did not test>

## Bearing on register ids
<register id → supports current choice | argues against it | candidate to compare, and why>

## Verbatim quotations (at most 3)
"<quote>" (p. <n>)

## Not in the paper
<claims we might attribute to it that it does not make; leave empty if none>
```

## Status by item

| ID | Stage | Work | DOI / id | Status |
|---|---|---|---|---|
| L101 | S1 | Visser et al. (2021). Large-scale comparison of bibliographic data sources: Scopus, Web of Science, Dimensions, Crossref, and Microsoft Academic. *Quantitative Science Studies* | doi:10.1162/qss_a_00112 | ✓ on disk |
| L102 | S1 | Martín‐Martín et al. (2020). Google Scholar, Microsoft Academic, Scopus, Dimensions, Web of Science, and OpenCitations’ COCI: a multidisciplinary comparison of coverage via citations. *Scientometrics* | doi:10.1007/s11192-020-03690-4 | ✓ on disk |
| L103 | S1 | Priem et al. (2022). OpenAlex: A fully-open index of scholarly works, authors, venues, institutions, and concepts. *arXiv* | doi:10.48550/arxiv.2205.01833 | ✓ on disk |
| L104 | S1 | Olensky et al. (2015). Evaluation of the citation matching algorithms of CWTS and i FQ in comparison to the W eb of science. *Journal of the Association for Information Science and Technology* | doi:10.1002/asi.23590 | ✓ on disk |
| L105 | S1 | Tkaczyk et al. (2018). Machine Learning vs. Rules and Out-of-the-Box vs. Retrained: An Evaluation of Open-Source Bibliographic Reference and Citation Parsers. *ACM/IEEE Joint Conference on Digital Libraries* | doi:10.1145/3197026.3197048 | ✓ on disk |
| L106 | S1 | Elmagarmid et al. (2006). Duplicate Record Detection: A Survey. *IEEE Transactions on Knowledge and Data Engineering* | doi:10.1109/tkde.2007.250581 | ✓ on disk |
| L107 | S1 | Page et al. (2021). The PRISMA 2020 statement: An updated guideline for reporting systematic reviews. *BMJ 372:n71 (also reprinted in other journals)* | doi:10.1136/bmj.n71 | ✓ on disk |
| L108 | S1 | Rethlefsen et al. (2021). PRISMA-S: an extension to the PRISMA Statement for Reporting Literature Searches in Systematic Reviews. *Systematic Reviews* | doi:10.1186/s13643-020-01542-z | ✓ on disk |
| L201 | S2 | Denny & Spirling (2018). Text Preprocessing For Unsupervised Learning: Why It Matters, When It Misleads, And What To Do About It. *Political Analysis* | doi:10.1017/pan.2017.44 | ✓ on disk (author version, 27 Sep 2017) |
| L202 | S2 | Schofield & Mimno (2016). Comparing Apples to Apple: The Effects of Stemmers on Topic Models. *Transactions of the Association for Computational Linguistics* | doi:10.1162/tacl_a_00099 | ✓ on disk |
| L203 | S2 | Schofield et al. (2017). Pulling Out the Stops: Rethinking Stopword Removal for Topic Models. *Conference of the European Chapter of the Association for Computational Linguistics* | doi:10.18653/v1/e17-2069 | ✓ on disk |
| L204 | S2 | Maier et al. (2018). Applying LDA Topic Modeling in Communication Research: Toward a Valid and Reliable Methodology. *Communication Methods and Measures* | doi:10.1080/19312458.2018.1430754 | ✓ on disk |
| L205 | S2 | Bouma (2009). Normalized (pointwise) mutual information in collocation extraction. *?* |  | ✓ on disk |
| L206 | S2 | Hannigan et al. (2019). Topic Modeling in Management Research: Rendering New Theory from Textual Data. *Academy of Management Annals* | doi:10.5465/annals.2017.0099 | ✓ on disk |
| L301 | S3 | Newman et al. (2010). Automatic evaluation of topic coherence. *NAACL-HLT 2010, pp. 100–108* |  | ✓ on disk |
| L302 | S3 | Lau et al. (2014). Machine Reading Tea Leaves: Automatically Evaluating Topic Coherence and Topic Model Quality. *Conference of the European Chapter of the Association for Computational Linguistics* | doi:10.3115/v1/e14-1056 | ✓ on disk |
| L303 | S3 | Röder et al. (2015). Exploring the Space of Topic Coherence Measures. *ACM International Conference on Web Search and Data Mining (WSDM)* | doi:10.1145/2684822.2685324 | ✓ on disk |
| L304 | S3 | Hoyle et al. (2021). Is Automated Topic Model Evaluation Broken?: The Incoherence of Coherence. *neural information processing systems* | doi:10.48550/arxiv.2107.02173 | ✓ on disk |
| L305 | S3 | Doogan & Buntine (2021). Topic Model or Topic Twaddle? Re-evaluating Semantic Interpretability Measures. *Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (NAACL-HLT)* | doi:10.18653/v1/2021.naacl-main.300 | ✓ on disk |
| L306 | S3 | Stammbach et al. (2023). Revisiting Automated Topic Model Evaluation with Large Language Models. *Conference on Empirical Methods in Natural Language Processing (EMNLP)* | doi:10.18653/v1/2023.emnlp-main.581 | ✓ on disk |
| L307 | S3 | Tan & D'Souza (2025). Toward Purpose-oriented Topic Model Evaluation enabled by Large Language Models. *International Journal on Digital Libraries 26(4) (arXiv:2509.07142)* | arXiv:2509.07142 | ✓ on disk |
| L308 | S3 | Yang et al. (2024). LLM Reading Tea Leaves: Automatically Evaluating Topic Models with Large Language Models. *TACL, forthcoming (arXiv:2406.09008)* | arXiv:2406.09008 | ✓ on disk |
| L309 | S3 | Li et al. (2025). Large Language Models Struggle to Describe the Haystack without Human Help: Human-in-the-loop Evaluation of Topic Models. *ACL 2025 (arXiv:2502.14748)* | arXiv:2502.14748 | ✓ on disk |
| L310 | S3 | Ying et al. (2021). Topics, Concepts, and Measurement: A Crowdsourced Procedure for Validating Topics as Measures. *Political Analysis* | doi:10.1017/pan.2021.33 | ✓ on disk (author manuscript, 29 Aug 2021) |
| L311 | S3 | Bernhard-Harrer et al. (2025). Beyond standardization: a comprehensive review of topic modeling validation methods for computational social science research. *Political Science Research and Methods* | doi:10.1017/psrm.2025.10008 | ✓ on disk |
| L312 | S3 | Chang et al. (2009). Reading Tea Leaves: How Humans Interpret Topic Models. *neural information processing systems* |  | ✓ on disk |
| L313 | S3 | Greene et al. (2014). How Many Topics? Stability Analysis for Topic Models. *Lecture notes in computer science* | doi:10.1007/978-3-662-44848-9_32 | ✓ on disk |
| L314 | S3 | Hennig (2006). Cluster-wise assessment of cluster stability. *Computational Statistics & Data Analysis* | doi:10.1016/j.csda.2006.11.025 | ✓ on disk |
| L315 | S3 | Luxburg (2010). Clustering Stability: An Overview. *Foundations and Trends® in Machine Learning* | doi:10.1561/2200000008 | ✓ on disk |
| L316 | S3 | Demšar (2006). Statistical Comparisons of Classifiers over Multiple Data Sets. *Journal of Machine Learning Research* |  | ✓ on disk |
| L317 | S3 | Benavoli et al. (2016). Time for a change: a tutorial for comparing multiple classifiers through Bayesian analysis. *Journal of Machine Learning Research* | doi:10.48550/arxiv.1606.04316 | ✓ on disk |
| L318 | S3 | Cawley & Talbot (2010). On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation. *Journal of Machine Learning Research* |  | ✓ on disk |
| L319 | S3 | Bouthillier et al. (2021). Accounting for Variance in Machine Learning Benchmarks. *arXiv* | doi:10.48550/arxiv.2103.03098 | ✓ on disk |
| L320 | S3 | Holm (1979). A Simple Sequentially Rejective Multiple Test Procedure. *Scandinavian Journal of Statistics* |  | ✓ on disk |
| L321 | S3 | Steegen et al. (2016). Increasing Transparency Through a Multiverse Analysis. *Perspectives on Psychological Science* | doi:10.1177/1745691616658637 | ✓ on disk |
| L322 | S3 | Simonsohn et al. (2020). Specification curve analysis. *Nature Human Behaviour* | doi:10.1038/s41562-020-0912-z | ✓ on disk in open versions: working paper of November 2015 (`L322.pdf`) and the publisher's supplement (`L322_supplement.pdf`); see "To supply" |
| L323 | S3 | Hayes & Krippendorff (2007). Answering the Call for a Standard Reliability Measure for Coding Data. *Communication Methods and Measures* | doi:10.1080/19312450709336664 | ✓ on disk |
| L324 | S3 | Grimmer & Stewart (2013). Text as Data: The Promise and Pitfalls of Automatic Content Analysis Methods for Political Texts. *Political Analysis* | doi:10.1093/pan/mps028 | ✓ on disk |
| L325 | S3 | Lakens (2017). Equivalence Tests: A Practical Primer for t Tests, Correlations, and Meta-Analyses. *Social Psychological and Personality Science* | doi:10.1177/1948550617697177 | ✓ on disk |
| L401 | S4 | Smith & Humphreys (2006). Evaluation of unsupervised semantic mapping of natural language with Leximancer concept mapping. *Behavior Research Methods* | doi:10.3758/bf03192778 | ✓ on disk |
| L402 | S4 | Leximancer user guide, release 4.5 (manual; optional) | — | optional |
| L403 | S4 | Levy et al. (2015). Improving Distributional Similarity with Lessons Learned from Word Embeddings. *Transactions of the Association for Computational Linguistics* | doi:10.1162/tacl_a_00134 | ✓ on disk |
| L404 | S4 | Role & Nadif (2011). HANDLING THE IMPACT OF LOW FREQUENCY EVENTS ON CO-OCCURRENCE BASED MEASURES OF WORD SIMILARITY - A Case Study of Pointwise Mutual Information. *International Conference on Knowledge Discovery and Information Retrieval* | doi:10.5220/0003655102260231 | ✓ on disk |
| L405 | S4 | Eck & Waltman (2009). How to normalize cooccurrence data? An analysis of some well‐known similarity measures. *Journal of the American Society for Information Science and Technology* | doi:10.1002/asi.21075 | ✓ on disk |
| L406 | S4 | Bullinaria & Levy (2007). Extracting semantic representations from word co-occurrence statistics: A computational study. *Behavior Research Methods* | doi:10.3758/bf03193020 | ✓ on disk |
| L407 | S4 | Traag et al. (2019). From Louvain to Leiden: guaranteeing well-connected communities. *Scientific Reports* | doi:10.1038/s41598-019-41695-z | ✓ on disk |
| L408 | S4 | Lancichinetti & Fortunato (2012). Consensus clustering in complex networks. *Scientific Reports* | doi:10.1038/srep00336 | ✓ on disk |
| L409 | S4 | Guimerà et al. (2004). Modularity from fluctuations in random graphs and complex networks. *Physical Review E* | doi:10.1103/physreve.70.025101 | ✓ on disk |
| L410 | S4 | Fortunato & Hric (2016). Community detection in networks: A user guide. *Physics Reports* | doi:10.1016/j.physrep.2016.09.002 | ✓ on disk |
| L411 | S4 | Peixoto (2023). Descriptive vs. Inferential Community Detection in Networks: Pitfalls, Myths and Half-Truths. *Cambridge University Press eBooks* | doi:10.1017/9781009118897 | ✓ on disk |
| L412 | S4 | Serrano et al. (2009). Extracting the multiscale backbone of complex weighted networks. *Proceedings of the National Academy of Sciences* | doi:10.1073/pnas.0808904106 | ✓ on disk |
| L413 | S4 | Lancichinetti et al. (2008). Benchmark graphs for testing community detection algorithms. *Physical Review E* | doi:10.1103/physreve.78.046110 | ✓ on disk |
| L414 | S4 | Monti et al. (2003). Consensus Clustering: A Resampling-Based Method for Class Discovery and Visualization of Gene Expression Microarray Data. *Machine Learning* | doi:10.1023/a:1023949509487 | ✓ on disk |
| L501 | S5 | O’Callaghan et al. (2015). An analysis of the coherence of descriptors in topic modeling. *Expert Systems with Applications* | doi:10.1016/j.eswa.2015.02.055 | ✓ on disk |
| L502 | S5 | Wallach et al. (2009). Rethinking LDA: Why Priors Matter. *neural information processing systems* |  | ✓ on disk |
| L503 | S5 | Wallach et al. (2009). Evaluation methods for topic models. *International Conference on Machine Learning* | doi:10.1145/1553374.1553515 | ✓ on disk |
| L504 | S5 | Griffiths & Steyvers (2004). Finding scientific topics. *Proceedings of the National Academy of Sciences* | doi:10.1073/pnas.0307752101 | ✓ on disk |
| L505 | S5 | Brunet et al. (2004). Metagenes and molecular pattern discovery using matrix factorization. *Proceedings of the National Academy of Sciences* | doi:10.1073/pnas.0308531101 | ✓ on disk |
| L506 | S5 | Févotte & Idier (2010). Algorithms for nonnegative matrix factorization with the beta-divergence. *arXiv* | doi:10.48550/arxiv.1010.1763 | ✓ on disk |
| L507 | S5 | Agrawal et al. (2018). What is wrong with topic modeling? And how to fix it using search-based software engineering. *Information and Software Technology* | doi:10.1016/j.infsof.2018.02.005 | ✓ on disk |
| L508 | S5 | Roberts et al. (2016). Navigating the Local Modes of Big Data: The Case of Topic Models. *Computational Social Science* | doi:10.1017/cbo9781316257340.004 | not needed, replaced by L509 |
| L509 | S5 | Roberts et al. (2019). stm: An R Package for Structural Topic Models. *Journal of Statistical Software* 91(2) (added 2026-12-23) | doi:10.18637/jss.v091.i02 | ✓ on disk |
| L510 | S5 | Belford et al. (2017). Stability of topic modeling via matrix factorization. *Expert Systems with Applications* (arXiv version; added 2026-12-23) | doi:10.1016/j.eswa.2017.08.047 | ✓ on disk |
| L601 | S6 | Grootendorst (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure. *arXiv* | doi:10.48550/arxiv.2203.05794 | ✓ on disk |
| L602 | S6 | Cohan et al. (2020). SPECTER: Document-level Representation Learning using Citation-informed Transformers. *Proceedings of the conference - Association for Computational Linguistics. Meeting* | doi:10.18653/v1/2020.acl-main.207 | ✓ on disk |
| L603 | S6 | Singh et al. (2023). SciRepEval: A Multi-Format Benchmark for Scientific Document Representations. *Conference on Empirical Methods in Natural Language Processing (EMNLP)* | doi:10.18653/v1/2023.emnlp-main.338 | ✓ on disk |
| L604 | S6 | Muennighoff et al. (2023). MTEB: Massive Text Embedding Benchmark. *Conference of the European Chapter of the Association for Computational Linguistics* | doi:10.18653/v1/2023.eacl-main.148 | ✓ on disk |
| L605 | S6 | Enevoldsen et al. (2025). MMTEB: Massive Multilingual Text Embedding Benchmark. *ICLR 2025 (arXiv:2502.13595)* | arXiv:2502.13595 | ✓ on disk |
| L606 | S6 | Brinner & Zarriess (2025). SemCSE: Semantic Contrastive Sentence Embeddings Using LLM-Generated Summaries For Scientific Abstracts. *arXiv:2507.13105* | arXiv:2507.13105 | ✓ on disk |
| L607 | S6 | Wilinski & Färber (2026). SciEmbed: Citation-Context Supervision for Scientific Document Embeddings. *Findings of EMNLP 2026, pp. 43793–43819* | doi:10.18653/2026.findings-emnlp.2057 | ✓ on disk |
| L608 | S6 | McInnes et al. (2018). UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction. *arXiv* | doi:10.48550/arxiv.1802.03426 | ✓ on disk |
| L609 | S6 | Campello et al. (2015). Hierarchical Density Estimates for Data Clustering, Visualization, and Outlier Detection. *ACM Transactions on Knowledge Discovery from Data* | doi:10.1145/2733381 | ✓ on disk |
| L610 | S6 | Malzer & Baum (2020). A Hybrid Approach To Hierarchical Density-based Cluster Selection. *IEEE International Conference on Multisensor Fusion and Integration for Intelligent Systems (MFI)* | doi:10.1109/mfi49285.2020.9235263 | ✓ on disk |
| L611 | S6 | Chari & Pachter (2023). The specious art of single-cell genomics. *PLoS Computational Biology* | doi:10.1371/journal.pcbi.1011288 | ✓ on disk |
| L612 | S6 | Zhang et al. (2022). Is Neural Topic Modelling Better than Clustering? An Empirical Study on Clustering with Contextual Embeddings for Topics. *Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (NAACL-HLT)* | doi:10.18653/v1/2022.naacl-main.285 | ✓ on disk |
| L613 | S6 | Hoyle et al. (2022). Are Neural Topic Models Broken?. *Findings of the Association for Computational Linguistics: EMNLP (Findings of EMNLP)* | doi:10.18653/v1/2022.findings-emnlp.390 | ✓ on disk |
| L614 | S6 | Wu et al. (2024). FASTopic: Pretrained Transformer is a Fast, Adaptive, Stable, and Transferable Topic Model. *neural information processing systems* | doi:10.52202/079017-2683 | ✓ on disk |
| L615 | S6 | Pham et al. (2024). TopicGPT: A Prompt-based Topic Modeling Framework. *Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (NAACL-HLT)* | doi:10.18653/v1/2024.naacl-long.164 | ✓ on disk |
| L616 | S6 | Wu et al. (2024). A survey on neural topic models: methods, applications, and challenges. *Artificial Intelligence Review* | doi:10.1007/s10462-023-10661-7 | ✓ on disk |
| L801 | S7–S8 | Hamilton et al. (2016). Diachronic Word Embeddings Reveal Statistical Laws of Semantic Change. *Proceedings of the conference - Association for Computational Linguistics. Meeting* | doi:10.18653/v1/p16-1141 | ✓ on disk |
| L802 | S7–S8 | Kutuzov et al. (2018). Diachronic word embeddings and semantic shifts: a survey. *arXiv* | doi:10.48550/arxiv.1806.03537 | ✓ on disk |
| L803 | S7–S8 | Gonen et al. (2020). Simple, Interpretable and Stable Method for Detecting Words with Usage Change across Corpora. *Proceedings of the conference - Association for Computational Linguistics. Meeting* | doi:10.18653/v1/2020.acl-main.51 | ✓ on disk |
| L804 | S7–S8 | Dubossarsky et al. (2017). Outta Control: Laws of Semantic Change and Inherent Biases in Word Representation Models. *Conference on Empirical Methods in Natural Language Processing (EMNLP)* | doi:10.18653/v1/d17-1118 | ✓ on disk |
| L805 | S7–S8 | Shoemark et al. (2019). Room to Glo: A Systematic Comparison of Semantic Change Detection Approaches with Word Embeddings. *Conference on Empirical Methods in Natural Language Processing (EMNLP)* | doi:10.18653/v1/d19-1007 | ✓ on disk |
| L806 | S7–S8 | Schlechtweg et al. (2020). SemEval-2020 Task 1: Unsupervised Lexical Semantic Change Detection. *International Workshop on Semantic Evaluation (SemEval)* | doi:10.18653/v1/2020.semeval-1.1 | ✓ on disk |
| L807 | S7–S8 | Ehrenworth & Keith (2023). Literary Intertextual Semantic Change Detection: Application and Motivation for Evaluating Models on Small Corpora. *Workshop on Computational Approaches to Historical Language Change (LChange)* | doi:10.18653/v1/2023.lchange-1.1 | ✓ on disk |
| L808 | S7–S8 | Blei & Lafferty (2006). Dynamic topic models. *International Conference on Machine Learning* | doi:10.1145/1143844.1143859 | ✓ on disk |
| L809 | S7–S8 | Wilson (1927). Probable Inference, the Law of Succession, and Statistical Inference. *Journal of the American Statistical Association* | doi:10.1080/01621459.1927.10502953 | ✓ on disk |
| L810 | S7–S8 | Agresti & Coull (1998). Approximate is Better than “Exact” for Interval Estimation of Binomial Proportions. *The American Statistician* | doi:10.1080/00031305.1998.10480550 | ✓ on disk |
| L811 | S7–S8 | Rosvall & Bergstrom (2010). Mapping Change in Large Networks. *PLoS ONE* | doi:10.1371/journal.pone.0008694 | ✓ on disk |
| L812 | S7–S8 | Glänzel & Thijs (2017). Using hybrid methods and ‘core documents’ for the representation of clusters and topics: the astronomy dataset. *Scientometrics* | doi:10.1007/s11192-017-2301-6 | ✓ on disk |
| L901 | S9 | Klavans & Boyack (2016). Which Type of Citation Analysis Generates the Most Accurate Taxonomy of Scientific and Technical Knowledge?. *Journal of the Association for Information Science and Technology* | doi:10.1002/asi.23734 | ✓ on disk |
| L902 | S9 | Šubelj et al. (2016). Clustering Scientific Publications Based on Citation Relations: A Systematic Comparison of Different Methods. *PLoS ONE* | doi:10.1371/journal.pone.0154404 | ✓ on disk |
| L903 | S9 | Waltman et al. (2020). A principled methodology for comparing relatedness measures for clustering publications. *Quantitative Science Studies* | doi:10.1162/qss_a_00035 | ✓ on disk |
| L904 | S9 | Waltman & Eck (2012). A new methodology for constructing a publication‐level classification system of science. *Journal of the American Society for Information Science and Technology* | doi:10.1002/asi.22748 | ✓ on disk |
| L905 | S9 | Hummon & Doreian (1989). Connectivity in a citation network: The development of DNA theory. *Social Networks* | doi:10.1016/0378-8733(89)90017-8 | ✓ on disk |
| L906 | S9 | Batagelj (2003). Efficient Algorithms for Citation Network Analysis. *arXiv* | doi:10.48550/arxiv.cs/0309023 | ✓ on disk |
| L907 | S9 | Liu & Lu (2011). An integrated approach for main path analysis: Development of the Hirsch index as an example. *Journal of the American Society for Information Science and Technology* | doi:10.1002/asi.21692 | ✓ on disk |
| L908 | S9 | Liu et al. (2019). A few notes on main path analysis. *Scientometrics* | doi:10.1007/s11192-019-03034-x | ✓ on disk |
| L909 | S9 | Kuan & Liao (2024). Assessing main paths by uncovering their coverage with key-node path search. *Scientometrics* | doi:10.1007/s11192-024-05155-4 | ✓ on disk |
| L910 | S9 | Price & Evans (2025). Understanding Main Path Analysis. *arXiv:2512.12355* | arXiv:2512.12355 | ✓ on disk |
| L911 | S9 | Sjögårde et al. (2021). Algorithmic labeling in hierarchical classifications of publications: Evaluation of bibliographic fields and term weighting approaches. *Journal of the Association for Information Science and Technology* | doi:10.1002/asi.24452 | ✓ on disk |
| L912 | S9 | Koopman & Wang (2017). Mutual information based labelling and comparing clusters. *Scientometrics* | doi:10.1007/s11192-017-2305-2 | ✓ on disk |
| L913 | S9 | Eck & Waltman (2017). Citation-based clustering of publications using CitNetExplorer and VOSviewer. *Scientometrics* | doi:10.1007/s11192-017-2300-7 | ✓ on disk |
| L914 | S9 | Aria & Cuccurullo (2017). bibliometrix : An R-tool for comprehensive science mapping analysis. *Journal of Informetrics* | doi:10.1016/j.joi.2017.08.007 | ✓ on disk |
| L1001 | S10 | Ziems et al. (2024). Can Large Language Models Transform Computational Social Science?. *Computational Linguistics* | doi:10.1162/coli_a_00502 | ✓ on disk |
| L1002 | S10 | Gilardi et al. (2023). ChatGPT outperforms crowd workers for text-annotation tasks. *Proceedings of the National Academy of Sciences* | doi:10.1073/pnas.2305016120 | ✓ on disk |
| L1003 | S10 | Khraisha et al. (2024). Can large language models replace humans in systematic reviews? Evaluating GPT ‐4's efficacy in screening and extracting data from peer‐reviewed and grey literature in multiple languages. *Research Synthesis Methods* | doi:10.1002/jrsm.1715 | ✓ on disk |
| L1004 | S10 | Reiss (2023). Testing the Reliability of ChatGPT for Text Annotation and Classification: A Cautionary Remark. *OSF Preprints (OSF Preprints)* | doi:10.31219/osf.io/rvy5p | ✓ on disk |
| L1101 | S11 | Robertson & Zaragoza (2009). The Probabilistic Relevance Framework: BM25 and Beyond. *Foundations and Trends® in Information Retrieval* | doi:10.1561/1500000019 | ✓ on disk |
| L1102 | S11 | Cormack et al. (2009). Reciprocal rank fusion outperforms condorcet and individual rank learning methods. *International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR)* | doi:10.1145/1571941.1572114 | ✓ on disk |
| L1103 | S11 | Nogueira & Cho (2019). Passage Re-ranking with BERT. *arXiv* | doi:10.48550/arxiv.1901.04085 | ✓ on disk |
| L1104 | S11 | Thakur et al. (2021). BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models. *arXiv* | doi:10.48550/arxiv.2104.08663 | ✓ on disk |
| L1105 | S11 | Gao et al. (2023). Enabling Large Language Models to Generate Text with Citations. *Conference on Empirical Methods in Natural Language Processing (EMNLP)* | doi:10.18653/v1/2023.emnlp-main.398 | ✓ on disk |
| L1106 | S11 | Bonifacio et al. (2022). InPars: Data Augmentation for Information Retrieval using Large Language Models. *SIGIR 2022 (arXiv:2202.05144)* | arXiv:2202.05144 | ✓ on disk |
| L1201 | S12 | Antons et al. (2021). Computational Literature Reviews: Method, Algorithms, and Roadmap. *Organizational Research Methods* | doi:10.1177/1094428121991230 | ✓ on disk |
| L1202 | S12 | Kunisch et al. (2022). Review Research as Scientific Inquiry. *Organizational Research Methods* | doi:10.1177/10944281221127292 | ✓ on disk |
| L1203 | S12 | Schmiedel et al. (2018). Topic Modeling as a Strategy of Inquiry in Organizational Research: A Tutorial With an Application Example on Organizational Culture. *Organizational Research Methods* | doi:10.1177/1094428118773858 | ✓ on disk |
| L1204 | S12 | Lamprecht et al. (2019). Towards FAIR principles for research software. *Data Science* | doi:10.3233/ds-190026 | ✓ on disk |
| L1205 | S12 | Chen et al. (2018). Metamorphic Testing: A Review of Challenges and Opportunities. *ACM Computing Surveys* | doi:10.1145/3143561 | ✓ on disk |
| L1206 | S12 | Jia & Harman (2010). An Analysis and Survey of the Development of Mutation Testing. *IEEE Transactions on Software Engineering* | doi:10.1109/tse.2010.62 | ✓ on disk |
| L1207 | S12 | MacIver et al. (2019). Hypothesis: A new approach to property-based testing. *The Journal of Open Source Software* | doi:10.21105/joss.01891 | ✓ on disk |
| L1208 | S12 | JOSS review criteria, https://joss.readthedocs.io/en/latest/review_criteria.html (web page) | — | web |

### Added by the strategy review (2026-12-10, signed off 2026-12-23)

Resolved on 2026-12-23 against OpenAlex (title, year, first author, DOI); the two RAISE
documents against their OSF project. Same acceptance rule for PDFs as above.

| ID | Stage | Work | DOI / id | Status |
|---|---|---|---|---|
| L109 | S1 | Borrego & Urbano (2025). OpenAlex: Features, advantages and limitations of an open database for retrieving and analysing scholarly outputs. *arXiv* | doi:10.48550/arxiv.2512.16434 | ✓ on disk |
| L110 | S1 | [CWTS Leiden Ranking Open Edition: methodology, 2025] (web page) | leidenmadtrics.nl | web |
| L617 | S6 | Huang et al. (2022). Towards a comprehensive evaluation of dimension reduction methods for transcriptomic data visualization. *Communications Biology* (the strategy notes name the wrong journal) | doi:10.1038/s42003-022-03628-x | ✓ on disk |
| L813 | S8 | Cassotti et al. (2023). XL-LEXEME: WiC Pretrained Model for Cross-Lingual LEXical sEMantic changE. *ACL (short papers)* | doi:10.18653/v1/2023.acl-short.135 | ✓ on disk |
| L915 | S9 | Ahlgren et al. (2020). Enhancing direct citations: A comparison of relatedness measures for community detection in a large set of PubMed publications. *Quantitative Science Studies* | doi:10.1162/qss_a_00027 | ✓ on disk |
| L916 | S7, S9 | Xie & Waltman (2025). A comparison of citation-based clustering and topic modeling for science mapping. *Scientometrics* | doi:10.1007/s11192-025-05324-z | ✓ on disk (arXiv version, 2309.06160) |
| L917 | S9 | Gläser et al. (2017). Same data—different results? Towards a comparative approach to the identification of thematic structures in science. *Scientometrics* | doi:10.1007/s11192-017-2296-z | ✓ on disk |
| L918 | S9 | [CWTS cluster stability by resampling.] Leads: van Eck's CWTS slides on cluster stability; arXiv:2505.18180 | — | to resolve in S9 |
| L1005 | S10 | Kataoka et al. (2025). Automating the data extraction process for systematic reviews using GPT-4o and o3. *Research Synthesis Methods* | doi:10.1017/rsm.2025.10030 | ✓ on disk |
| L1006 | S10 | Gartlehner et al. (2025). Artificial Intelligence–Assisted Data Extraction With a Large Language Model: A Study Within Reviews. *Annals of Internal Medicine* | doi:10.7326/annals-25-00739 | ✓ on disk (medRxiv preprint, 21 Mar 2025; check numbers against the published version) |
| L1107 | S11 | Asai et al. (2026). Synthesizing scientific literature with retrieval-augmented language models (OpenScholar). *Nature* | doi:10.1038/s41586-025-10072-4 | ✓ on disk |
| L1108 | S11 | Rao et al. (2026). Detecting and Correcting Reference Hallucinations in Commercial LLMs and Deep Research Agents. *arXiv* | doi:10.48550/arxiv.2604.03173 | ✓ on disk |
| L1209 | SC | Ng et al. (2026). Guidance List for repOrting Bibliometric AnaLyses (GLOBAL): A Reporting Guideline Informed by a Two-Round Modified Delphi Study. *arXiv* | doi:10.48550/arxiv.2610.38748 | ✓ on disk |
| L1210 | SC | Montazeri et al. (2023). Preliminary guideline for reporting bibliometric reviews of the biomedical literature (BIBLIO): a minimum requirements. *Systematic Reviews* | doi:10.1186/s13643-023-02410-2 | ✓ on disk |
| L1211 | SC | Flemyng et al. (2025). Position statement on artificial intelligence (AI) use in evidence synthesis across Cochrane, the Campbell Collaboration, JBI and the Collaboration for Environmental Evidence 2025. *Environmental Evidence* (also in the three other organisations' journals) | doi:10.1186/s13750-025-00374-5 | ✓ on disk |
| L1212 | SC, S10 | Thomas et al. (2026). Responsible use of AI in evidence SynthEsis (RAISE 2026) 1: Living recommendations for practice. Version 4, 23 Sep 2026, draft for consultation (the strategy notes used v2) | osf.io/fwaud | ✓ on disk |
| L1213 | SC, S12a | Anthropic. [Writing effective tools for agents] (web page) | anthropic.com/engineering | web |
| L1214 | S0b, S12b | JOSS (2026). [Preparing JOSS for a generative AI future] (blog, 5 Jan 2026) | blog.joss.theoj.org | web |
| L1215 | S12b | Malviya Thakur et al. (2026). Beyond the Grave: An Empirical Study of Dormancy and Revival in Scientific Open-Source Software. *arXiv* | doi:10.48550/arxiv.2606.20966 | ✓ on disk |
| L1216 | S12a | Howison & Bullard (2016). Software in the scientific literature: Problems with seeing, finding, and using software mentioned in the biology literature. *JASIST* 67(9) | doi:10.1002/asi.23538 | optional |
| L1217 | SC, S10 | Thomas et al. (2026). RAISE 2: Living guidance for building and evaluating AI evidence synthesis tools. Version 4, 25 Aug 2026, draft for consultation (added 2026-12-23) | osf.io/fwaud | ✓ on disk |

## To supply

**Nothing is missing.** The last three items were settled on 2026-12-23:

- **L917:** supplied by the user and renamed after its title was checked.
- **L322** (*Nature Human Behaviour* 4, 1208–1214) is not available through TUM. S12b needs
  the three steps and the joint tests, and the working paper has both (pp. 6 and 14). The
  publisher's supplement adds bootstrapped inference and other ways to draw the curve.
  Cite the version a statement was read in. If the article itself has to be quoted, order
  it through the library's document delivery. A publisher correction exists
  (doi:10.1038/s41562-020-00974-w).
- **L508** is not available to the user. **L509**, by the same three authors and open access,
  covers what S5 needs from it: the estimation problem is multi-modal and sensitive to
  initialisation (PDF p. 9), many runs are compared with `selectModel` (p. 10), and
  multi-modality is checked across runs (appendix A.3, p. 38). **L510** adds the same
  question for NMF, the production model of Track C.

Archived author copies exist for L322 (2018 version) and L508. They timed out for scripts;
in a browser they may open:
`web.archive.org/web/20250711044529/https://urisohn.com/sohn_files/wp/wordpress/wp-content/uploads/Paper-Specification-curve-2018-11-02.pdf`
and `web.archive.org/web/20250405020451/https://scholar.harvard.edu/files/dtingley/files/multimod.pdf`.

Optional: L1216, and the published version of L1006 (doi:10.7326/annals-25-00739).

History: on 2026-12-10 the user supplied 24 files; each was renamed only after its title
was found on its first pages. On 2026-12-23 open copies were found for 17 more, the user
supplied L917, and L322 (open versions), L509 and L510 were added.
