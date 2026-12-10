# References for the methods review (verified only)

Rule: a source is cited in a method card, config comment or paper draft only if it is
logged here, checked against a primary source (publisher page, DOI record, ACL Anthology,
arXiv, or the PDF itself). Each new entry records the date it was verified and, where a
claim rests on a number inside the source, that number and its locator.

## Added during the methods review

<!-- Format: **Authors (year).** Title. *Venue* vol(issue), pages. DOI.
     — Verified YYYY-MM-DD against <source>. Used in: <card ids>. Numbers used: <...>. -->

---

# Seed: the project-study report's verified list

Copied unchanged on 2026-12-10 from the course folder,
`report/sources/REFERENCES.md` (verified 9–12 September 2026). Its "Still to verify"
section is still unverified. Chapter and section numbers refer to the report.

## (report) References — verified

Every entry below was checked against a primary source (publisher page, ACL Anthology,
arXiv, or the PDF itself) while drafting. Nothing here is cited from memory. Where a
claim in the drafts rests on a specific number inside a source, that number is recorded
here too, so it can be re-checked without re-reading the paper.

Entries are grouped by where they are used. Format is author–date; convert to your
citation style at the end.

---

## The reference study and the focal work

**Wilden, R., Hohberger, J., Devinney, T. M., & Lavie, D. (2018).** Revisiting James March
(1991): Whither exploration and exploitation? *Strategic Organization, 16*(3), 352–369.
DOI 10.1177/1476127018765031.
— Cite the journal version (verified 9 September 2026: SAGE DOI page and university
repositories). Facts and quotations were checked in the SSRN working-paper PDF
(`docs/reference/wilden_2018_main.pdf`, SSRN 3266456) and its online appendix; in-text locators
use appendix, table and figure numbers, not page numbers, because pagination differs between
the two versions. **Note:** two places in
the codebase cite this incorrectly (see open decision D10). Key facts used: 3,949 citing
articles, 3,684 with abstracts (their footnote 2); coupling on the 500 most-cited
articles; five clusters; Leximancer for theme extraction; modularity floor 0.4;
Salton cosine tested and rejected; Appendix A2 method description; Appendix A5
theme-connectivity table normalised to each year's top theme; footnote 4 manual
relevance verification of dictionary hits.

**March, J. G. (1991).** Exploration and exploitation in organizational learning.
*Organization Science, 2*(1), 71–87. DOI 10.1287/orsc.2.1.71.
— Verified from the reference strings of the Scopus export (Organization Science, 2(1),
71–87). The focal work of the reference study; cited in Chapter 2 and wherever the Wilden
corpus is described.

**Csikszentmihalyi, M. (1975).** *Beyond Boredom and Anxiety.* Jossey-Bass.
— and/or **Csikszentmihalyi, M. (1975).** Play and intrinsic rewards. *Journal of
Humanistic Psychology, 15*(3), 41–63. See open decision D2: the project has not settled
which is the focal work, and the retrieval cannot distinguish them.

---

## Bibliometric method and practice (Chapters 2, 3, 5)

**Zupic, I., & Čater, T. (2015).** Bibliometric methods in management and organization.
*Organizational Research Methods, 18*(3), 429–472. DOI 10.1177/1094428114562629.
— Verified from the full text (Goldsmiths open-access copy). Numbers used, all from
**Table 2** (n = 81 reviewed studies):

| Item | Figure |
|---|---|
| Bibliometric software **not reported** | **49 (60.5%)** |
| BibExcel | 11 (13.6%) |
| Microsoft Excel | 12 (14.8%) |
| Sitkis | 6 (7.4%) |
| Visualisation software **not reported** | **36 (44.4%)** |
| UCINET | 21 (25.9%) |
| Pajek | 4 (4.9%) |
| Method: co-citation | 59 (72.8%) |
| Method: bibliographic coupling | **3 (3.7%)** |
| Method: co-word | 11 (13.6%) |
| Database: SSCI/WoS | 56 (69.1%) |
| Database: Scopus | **3 (3.7%)** |
| Uses multiple time periods | 42 (51.9%) |

Also used (Chapter 3): their statement that Sitkis "is no longer being actively developed" and
that "the last version of this software dates from 2005".

Also used: their five-step science-mapping workflow (research design → data compilation →
analysis → visualisation → interpretation); their explicit statement that at the analysis
step "researchers can write their own computer code"; and their recommendation to "use
several grouping methods simultaneously to check the robustness of the results."

**Boyack, K. W., & Klavans, R. (2010).** Co-citation analysis, bibliographic coupling, and
direct citation: Which citation approach represents the research front most accurately?
*JASIST, 61*(12), 2389–2404. DOI 10.1002/asi.21419.
— Verified. Corpus of 2,153,769 biomedical articles (2004–2008); four approaches
compared; each clustered over 92% of the corpus; bibliographic coupling and a
coupling-based citation–text hybrid performed best on research-front accuracy.

**Cobo, M. J., López-Herrera, A. G., Herrera-Viedma, E., & Herrera, F. (2011).** Science
mapping software tools: Review, analysis, and cooperative study among tools. *JASIST,
62*(7), 1382–1402. DOI 10.1002/asi.21525.
— Verified. The standard comparative review of science-mapping software; Zupic & Čater
defer to it for software comparison.

**van Eck, N. J., & Waltman, L. (2009).** How to normalize co-occurrence data? An analysis
of some well-known similarity measures. *JASIST, 60*(8), 1635–1651. DOI 10.1002/asi.21075.
— Verified. Central to §5.2. Key result: similarity measures split into **set-theoretic**
(cosine, inclusion index, Jaccard) and **probabilistic** (association strength); both
theoretical and empirical analysis favour the probabilistic family for co-occurrence data.

**van Eck, N. J., & Waltman, L. (2010).** Software survey: VOSviewer, a computer program
for bibliometric mapping. *Scientometrics, 84*(2), 523–538.

**van Eck, N. J., & Waltman, L. (2014).** CitNetExplorer: A new software tool for
analyzing and visualizing citation networks. *Journal of Informetrics, 8*(4), 802–823.

**Aria, M., & Cuccurullo, C. (2017).** bibliometrix: An R-tool for comprehensive science
mapping analysis. *Journal of Informetrics, 11*(4), 959–975.

**Chen, C. (2006).** CiteSpace II: Detecting and visualizing emerging trends and transient
patterns in scientific literature. *JASIST, 57*(3), 359–377.

**Cobo, M. J., López-Herrera, A. G., Herrera-Viedma, E., & Herrera, F. (2012).** SciMAT: A
new science mapping analysis software tool. *JASIST, 63*(8), 1609–1630.
— Verified. SciMAT is Java, open source under GPLv3 (project site sci2s.ugr.es/scimat, checked
9 September 2026); used for the Table 2 transparency reason in Chapter 3.

**Persson, O., Danell, R., & Schneider, J. W. (2009).** How to use Bibexcel for various
types of bibliometric analysis. In *Celebrating scholarly communication studies: A Festschrift
for Olle Persson at his 60th birthday* (pp. 9–24). International Society for Scientometrics and
Informetrics.
— Verified 9 September 2026 (Semantic Scholar, University of Copenhagen research portal):
author form "Schneider, J. W.", pages 9–24, publisher ISSI. Add the editors (Åström, Danell,
Larsen & Schneider) only after checking them against the chapter PDF. In-text: Persson et al. (2009).

**Bastian, M., Heymann, S., & Jacomy, M. (2009).** Gephi: An open source software for
exploring and manipulating networks. *ICWSM 2009.*

**Batagelj, V., & Mrvar, A. (1998).** Pajek — Program for large network analysis.
*Connections, 21*(2), 47–57.

**Donthu, N., Kumar, S., Mukherjee, D., Pandey, N., & Lim, W. M. (2021).** How to conduct a
bibliometric analysis: An overview and guidelines. *Journal of Business Research, 133*,
285–296.

**Mongeon, P., & Paul-Hus, A. (2016).** The journal coverage of Web of Science and Scopus:
A comparative analysis. *Scientometrics, 106*(1), 213–228.
— Used in §4.1 for database coverage asymmetry.

**Kessler, M. M. (1963).** Bibliographic coupling between scientific papers. *American
Documentation, 14*(1), 10–25.

**Small, H. (1973).** Co-citation in the scientific literature: A new measure of the
relationship between two documents. *JASIS, 24*(4), 265–269.

---

## Networks and community detection (Chapter 5)

**Blondel, V. D., Guillaume, J.-L., Lambiotte, R., & Lefebvre, E. (2008).** Fast unfolding
of communities in large networks. *Journal of Statistical Mechanics, 2008*(10), P10008.

**Traag, V. A., Waltman, L., & van Eck, N. J. (2019).** From Louvain to Leiden:
Guaranteeing well-connected communities. *Scientific Reports, 9*, 5233.
DOI 10.1038/s41598-019-41695-z.
— Verified. Numbers used: in their experiments **up to 25% of Louvain communities are
badly connected and up to 16% are disconnected**. This is the empirical backbone of §3.3
and of open decision D6.

**Newman, M. E. J., & Girvan, M. (2004).** Finding and evaluating community structure in
networks. *Physical Review E, 69*(2), 026113.

**Fortunato, S., & Barthélemy, M. (2007).** Resolution limit in community detection.
*PNAS, 104*(1), 36–41.

**Freeman, L. C. (1977).** A set of measures of centrality based on betweenness.
*Sociometry, 40*(1), 35–41.

**Hubert, L., & Arabie, P. (1985).** Comparing partitions. *Journal of Classification,
2*(1), 193–218.
— Adjusted Rand Index, used for all partition-stability reporting.

*Added 2026-09-08 for the Chapter 5 citation pass. Each was checked against the publisher
page, JMLR/arXiv, or the journal's own listing before being cited.*

**Breiger, R. L. (1974).** The duality of persons and groups. *Social Forces, 53*(2),
181–190. DOI 10.1093/sf/53.2.181.
— Verified. The classic statement that a two-mode (person–group) matrix yields two dual
one-mode networks by multiplication with its transpose. Cited in §5.1 for the projection
and for the duality of $AA^T$ and $A^TA$.

**Borgatti, S. P., & Everett, M. G. (1997).** Network analysis of 2-mode data. *Social
Networks, 19*(3), 243–269. DOI 10.1016/S0378-8733(96)00301-2.
— Verified. Standard reference for two-mode (affiliation) data and how one-mode techniques
apply to it. §5.1.

**Batagelj, V., & Cerinšek, M. (2013).** On bibliographic networks. *Scientometrics,
96*(3), 845–864. DOI 10.1007/s11192-012-0940-1.
— Verified. Formal treatment of bibliographic networks as two-mode matrices and of
coupling / co-citation as their matrix products. §5.1.

**Salton, G., & McGill, M. J. (1983).** *Introduction to Modern Information Retrieval.*
McGraw-Hill.
— Verified (publisher / ACM listing). Source of the cosine similarity used as "Salton's
cosine" in bibliometrics. §5.2.

**Lund, K., & Burgess, C. (1996).** Producing high-dimensional semantic spaces from lexical
co-occurrence. *Behavior Research Methods, Instruments, & Computers, 28*(2), 203–208.
DOI 10.3758/BF03204766.
— Verified. The HAL model: canonical source for building a term–term co-occurrence matrix
from a sliding window over running text. §5.1 (window counting), also §10.2.

**Turney, P. D., & Pantel, P. (2010).** From frequency to meaning: Vector space models of
semantics. *Journal of Artificial Intelligence Research, 37*, 141–188.
— Verified (JAIR / arXiv 1003.1141). Survey establishing PPMI as the standard weighting for
word–context matrices and discussing PMI's bias toward rare events. §5.2.

**Seidman, S. B. (1983).** Network structure and minimum degree. *Social Networks, 5*(3),
269–287.
— Verified. Origin of the $k$-core. §5.3.

**Reichardt, J., & Bornholdt, S. (2006).** Statistical mechanics of community detection.
*Physical Review E, 74*, 016110. DOI 10.1103/PhysRevE.74.016110.
— Verified. Introduces the resolution parameter $\gamma$ in the modularity objective;
Newman–Girvan modularity is the $\gamma = 1$ case. §5.4.

**Brandes, U., Delling, D., Gaertler, M., Görke, R., Hoefer, M., Nikoloski, Z., & Wagner, D.
(2008).** On modularity clustering. *IEEE Transactions on Knowledge and Data Engineering,
20*(2), 172–188. DOI 10.1109/TKDE.2007.190689.
— Verified. Proves that modularity maximisation is NP-hard (decision version NP-complete).
§5.4.

**Good, B. H., de Montjoye, Y.-A., & Clauset, A. (2010).** Performance of modularity
maximization in practical contexts. *Physical Review E, 81*, 046106.
DOI 10.1103/PhysRevE.81.046106.
— Verified. Shows the modularity landscape is highly degenerate: an exponential number of
near-optimal partitions, typically no clear global maximum. The reason different seeds and
heuristics return different partitions. §5.4.

**Bastian, M., Heymann, S., & Jacomy, M. (2009)** — already listed under bibliometric
software; cited in §5.4 as the tool whose default community algorithm is Louvain.

**Vinh, N. X., Epps, J., & Bailey, J. (2010).** Information theoretic measures for
clusterings comparison: Variants, properties, normalization and correction for chance.
*Journal of Machine Learning Research, 11*, 2837–2854.
— Verified (JMLR). Defines Adjusted Mutual Information. §5.4.

**Romano, S., Vinh, N. X., Bailey, J., & Verspoor, K. (2016).** Adjusting for chance
clustering comparison measures. *Journal of Machine Learning Research, 17*(134), 1–32.
— Verified (JMLR). Result used: AMI is preferable when the reference partition is
unbalanced or has small clusters; ARI when clusters are large and of similar size. §5.4
wording was aligned to this.

**Freeman, L. C. (1978).** Centrality in social networks: Conceptual clarification. *Social
Networks, 1*(3), 215–239.
— Verified. Degree, closeness and betweenness as the three conceptions of centrality.
§5.5 (degree).

**Bonacich, P. (1987).** Power and centrality: A family of measures. *American Journal of
Sociology, 92*(5), 1170–1182. DOI 10.1086/228631.
— Verified. The eigenvector-centrality family. §5.5.

**Guimerà, R., & Amaral, L. A. N. (2005).** Functional cartography of complex metabolic
networks. *Nature, 433*(7028), 895–900. DOI 10.1038/nature03288.
— Verified. Defines the participation coefficient (and within-module degree) relative to a
partition. §5.5.

**Borgatti, S. P. (2005).** Centrality and network flow. *Social Networks, 27*(1), 55–71.
DOI 10.1016/j.socnet.2004.11.008.
— Verified. Each centrality measure presupposes a flow process; the source for the caution
that a central position in a similarity network is not evidence of influence. §5.5.

---

## Distributional semantics and weighting (§10.1)

**Jurafsky, D., & Martin, J. H. (2026).** *Speech and Language Processing* (3rd ed. draft,
January 2026), **Chapter 5, "Embeddings."**
— Verified against `data/ed3book_jan26-104-124.pdf`. **Cite the draft date**: chapter
numbers move between drafts (this material is Chapter 6 in several earlier ones).

**Scope check, 2026-09-08 — this draft does NOT cover TF-IDF or PPMI.** The January 2026
restructure moved both to Chapter 11. Section 5.3 introduces the word-context matrix and
stops there, and the chapter states twice that tf-idf "we will introduce in Chapter 11".
PPMI occurs only twice in the whole excerpt, both incidental. Earlier drafts (where this was
Chapter 6) did contain a PPMI section — do not cite this edition for it. PPMI is cited to
Niwa & Nitta (1994), Church & Hanks (1990) and Bullinaria & Levy (2007) instead.

What the excerpt does support, and what we cite it for:
- the distributional hypothesis, attributed by J&M to Joos (1950), Harris (1954) and Firth
  (1957), with the Harris quotation (Section 5.1);
- the ±window word-context matrix construction (Section 5.3);
- context-window size: 1–10 tokens per side, shorter windows giving more syntactic and
  longer ones more topical association (Section 5.7). **They do not name ±5 as a default** —
  that framing came from the supervisor's parameter guide
  (`data/cooccurrence_analysis_guide.pdf`), not from J&M;
- the first-order/second-order distinction, which J&M attribute to Schütze & Pedersen (1993)
  (Section 5.7);
- word2vec as implicitly optimising a PPMI-weighted count matrix (Section 5.5).

**Harris, Z. S. (1954).** Distributional structure. *Word, 10*(2–3), 146–162.

**Firth, J. R. (1957).** A synopsis of linguistic theory 1930–1955. In *Studies in
Linguistic Analysis* (pp. 1–32). Blackwell.

**Church, K. W., & Hanks, P. (1990).** Word association norms, mutual information, and
lexicography. *Computational Linguistics, 16*(1), 22–29.
— The PMI formulation used in Section 10.2, **and** the source of the argument for
discarding negative values: positive association can be estimated from corpora of realistic
size, negative association cannot be estimated with confidence from the same data. Often
cited as 1989 (the ACL conference version); the 1990 journal paper is the same work.

**Niwa, Y., & Nitta, Y. (1994).** Co-occurrence vectors from corpora vs. distance vectors
from dictionaries. *COLING 1994, Volume 1*, Kyoto. ACL Anthology C94-1049.
— Verified. Earliest source for replacing negative PMI values with zero, i.e. for PPMI as
distinct from PMI.

**Bullinaria, J. A., & Levy, J. P. (2007).** Extracting semantic representations from word
co-occurrence statistics: A computational study. *Behavior Research Methods, 39*(3),
510–526.
— Verified. Systematic comparison of weighting schemes, window sizes and distance measures;
found PPMI combined with cosine the most consistently effective across semantic tasks. Note
their optimum used *very small* windows (one token each side). Our ±5 is a deliberate
divergence: they optimise for lexical similarity, we for topical association.

**Spärck Jones, K. (1972).** A statistical interpretation of term specificity and its
application in retrieval. *Journal of Documentation, 28*(1), 11–21.
— IDF.

**Schütze, H., & Pedersen, J. (1993).** A vector model for syntagmatic and paradigmatic
relatedness. *Proceedings of the 9th Annual Conference of the UW Centre for the New OED
and Text Research*, 104–113.
— Verified. The citation J&M themselves use for first- vs. second-order association.

**Schütze, H. (1998).** Automatic word sense discrimination. *Computational Linguistics,
24*(1), 97–123.
— Verified. The fuller development of second-order co-occurrence vectors; cite alongside
Schütze & Pedersen where the mechanism, not just the distinction, is at issue.

**Levy, O., & Goldberg, Y. (2014).** Neural word embedding as implicit matrix
factorization. *NeurIPS 27.*
— Used for the claim that counting methods and neural embeddings are the same object
under a transformation.

**Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013).** Distributed
representations of words and phrases and their compositionality. *NeurIPS 26.*
— The collocation score implemented by gensim `Phrases`, used for our bigram/trigram
detection.

**Callon, M., Courtial, J. P., & Laville, F. (1991).** Co-word analysis as a tool for
describing the network of interactions between basic and technological research: The case
of polymer chemistry. *Scientometrics, 22*(1), 155–205. DOI 10.1007/BF02019280.
— Verified. The canonical statement of co-word analysis in science mapping; the ancestor
of our Track A.

---

## Topic models (§10.3–10.5)

**Deerwester, S., Dumais, S. T., Furnas, G. W., Landauer, T. K., & Harshman, R. (1990).**
Indexing by latent semantic analysis. *JASIS, 41*(6), 391–407.

**Lee, D. D., & Seung, H. S. (1999).** Learning the parts of objects by non-negative matrix
factorization. *Nature, 401*, 788–791.

**Blei, D. M., Ng, A. Y., & Jordan, M. I. (2003).** Latent Dirichlet allocation. *Journal
of Machine Learning Research, 3*, 993–1022.

**Grootendorst, M. (2022).** BERTopic: Neural topic modeling with a class-based TF-IDF
procedure. arXiv:2203.05794.
— Verified.

**Cohan, A., Feldman, S., Beltagy, I., Downey, D., & Weld, D. S. (2020).** SPECTER:
Document-level representation learning using citation-informed transformers. *ACL 2020*,
2270–2282. ACL Anthology 2020.acl-main.207.
— Verified. The embedding used in production: pre-trained on the citation graph with a
triplet objective.

**McInnes, L., Healy, J., & Melville, J. (2018).** UMAP: Uniform manifold approximation
and projection for dimension reduction. arXiv:1802.03426.
— Verified.

**Campello, R. J. G. B., Moulavi, D., & Sander, J. (2013).** Density-based clustering based
on hierarchical density estimates. *PAKDD 2013*, 160–172.
— Verified. HDBSCAN.

**Reimers, N., & Gurevych, I. (2019).** Sentence-BERT: Sentence embeddings using Siamese
BERT-networks. *EMNLP-IJCNLP 2019*, 3982–3992.
— Used to explain why raw token encoders (SciBERT) collapse in our benchmark.

**Angelov, D. (2020).** Top2Vec: Distributed representations of topics. arXiv:2008.09470.

**Bianchi, F., Terragni, S., & Hovy, D. (2021).** Pre-training is a hot topic:
Contextualized document embeddings improve topic coherence. *ACL-IJCNLP 2021*, 759–766.
— CombinedTM (CTM).

---

## Evaluation (§10.1.6, §10.7)

**Röder, M., Both, A., & Hinneburg, A. (2015).** Exploring the space of topic coherence
measures. *WSDM 2015*, 399–408. DOI 10.1145/2684822.2685324.
— Verified. Source of the $c_v$ measure and of the systematic framework for constructing
coherence measures.

**Mimno, D., Wallach, H. M., Talley, E., Leenders, M., & McCallum, A. (2011).** Optimizing
semantic coherence in topic models. *EMNLP 2011*, 262–272.
— $u_{mass}$.

**Aletras, N., & Stevenson, M. (2013).** Evaluating topic coherence using distributional
semantics. *IWCS 2013*, 13–22.
— $c_{npmi}$.

**Hoyle, A., Goel, P., Hian-Cheong, A., Peskov, D., Boyd-Graber, J., & Resnik, P. (2021).**
Is automated topic model evaluation broken? The incoherence of coherence. *NeurIPS 34.*
arXiv:2107.02173.
— Verified. Used wherever $c_v$ is reported: automated coherence was developed and
validated for classical models and has not been validated against human judgement for
neural ones.

**Chang, J., Boyd-Graber, J., Gerrish, S., Wang, C., & Blei, D. M. (2009).** Reading tea
leaves: How humans interpret topic models. *NeurIPS 22.*
— The word-intrusion task; the origin of the human-evaluation tradition Hoyle et al.
return to.

**Dieng, A. B., Ruiz, F. J. R., & Blei, D. M. (2020).** Topic modeling in embedding spaces.
*TACL, 8*, 439–453.
— Topic diversity as a complement to coherence.

**Webber, W., Moffat, A., & Zobel, J. (2010).** A similarity measure for indefinite
rankings. *ACM TOIS, 28*(4), 1–38.
— Rank-Biased Overlap, used for cross-model topic-list comparison.

**Antoniak, M., & Mimno, D. (2018).** Evaluating the stability of embedding-based word
similarities. *TACL, 6*, 107–119.
— The case for reporting stability across seeds rather than single-run results.

---

## Text-analysis software (Chapter 3)

**Smith, A. E., & Humphreys, M. S. (2006).** Evaluation of unsupervised semantic mapping of
natural language with Leximancer concept mapping. *Behavior Research Methods, 38*(2),
262–279. DOI 10.3758/BF03192778.
— Verified. The methodological reference for Leximancer: two stages of co-occurrence
extraction (semantic and relational), statistical algorithms using non-linear dynamics
and machine learning, validated against content-analysis criteria.

**Smith, A. E. (2003).** Automatic extraction of semantic networks from text using
Leximancer. *HLT-NAACL 2003 Demonstrations*, 23–24.
— The source Wilden et al. quote for Leximancer's concept-seeding step.

---

## Still to verify

Two references are cited in the drafts as standard background but were **not** checked
against the primary source, because the drafts do not rest a number on them. Verify or
drop before submission:

- Joos (1950), cited only via Jurafsky & Martin's attribution of the distributional
  hypothesis.
- Persson (1994) on research front vs. knowledge base — no longer cited anywhere (Section 2.3
  was removed on 9 September 2026); drop unless Tobias uses it.

---

## Software and libraries cited in Chapter 3 (all verified 9 September 2026 unless noted)

In-text forms (APA 7): three or more authors → "et al." from the first citation; two authors →
both names every time. The Word library must hold exactly one van Eck & Waltman (2014) entry,
otherwise Word prints "2014a"; and the three Borgatti entries must carry the same author form
("Borgatti, S. P.") so that Word stops printing "S. Borgatti et al.".

**Persson, O. (2017).** *Bibexcel* (Version 2017) [Computer software].
https://homepage.univie.ac.at/juan.gorraiz/bibexcel/
— Verified: the download page states "latest version updated in 2017". Supports "last release 2017".

**Schildt, H. A. (2002).** *SITKIS: Software for bibliometric data management and analysis*
(Version 2.0) [Computer software]. Helsinki University of Technology, Institute of Strategy
and International Business.
— Verified (ResearchGate record; Zupic & Čater's reference list).

**Chen, C. (2004).** Searching for intellectual turning points: Progressive knowledge domain
visualization. *PNAS, 101*(Suppl. 1), 5303–5310. DOI 10.1073/pnas.0307513100.
— Verified. First CiteSpace paper; pairs with Chen (2006).

**Waltman, L., van Eck, N. J., & Noyons, E. C. M. (2010).** A unified approach to mapping and
clustering of bibliometric networks. *Journal of Informetrics, 4*(4), 629–635.
— Verified. VOSviewer's clustering: a weighted, parameterised variant of modularity-based
clustering, derived from the same principle as the VOS mapping technique.

**Borgatti, S. P., Everett, M. G., & Freeman, L. C. (2002).** *Ucinet 6 for Windows: Software
for social network analysis* [Computer software]. Analytic Technologies.
— Verified.

**Krippendorff, K. (2004).** *Content analysis: An introduction to its methodology* (2nd ed.).
Sage.
— Verified. Cited for inter-coder reliability in Section 3.3.2.

**Randhawa, K., Wilden, R., & Hohberger, J. (2016).** A bibliometric review of open innovation:
Setting a research agenda. *Journal of Product Innovation Management, 33*(6), 750–772.
DOI 10.1111/jpim.12312.
— Verified. Example of a Leximancer-based review (Section 3.3.1).

**Honnibal, M., Montani, I., Van Landeghem, S., & Boyd, A. (2020).** *spaCy: Industrial-strength
natural language processing in Python* [Computer software]. Zenodo. DOI 10.5281/zenodo.1212303.
— Verified (spaCy CITATION.cff).

**Bird, S., Klein, E., & Loper, E. (2009).** *Natural language processing with Python.* O'Reilly
Media.
— Verified. NLTK.

**Qi, P., Zhang, Y., Zhang, Y., Bolton, J., & Manning, C. D. (2020).** Stanza: A Python natural
language processing toolkit for many human languages. *Proceedings of the 58th Annual Meeting of
the ACL: System Demonstrations*, 101–108.
— Verified (ACL Anthology 2020.acl-demos.14).

**Neumann, M., King, D., Beltagy, I., & Ammar, W. (2019).** ScispaCy: Fast and robust models for
biomedical natural language processing. *Proceedings of the 18th BioNLP Workshop and Shared
Task*, 319–327. DOI 10.18653/v1/W19-5034.
— Verified.

**Řehůřek, R., & Sojka, P. (2010).** Software framework for topic modelling with large corpora.
*Proceedings of the LREC 2010 Workshop on New Challenges for NLP Frameworks*, 45–50.
— Verified. gensim.

**Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M.,
Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher,
M., Perrot, M., & Duchesnay, É. (2011).** Scikit-learn: Machine learning in Python. *Journal of
Machine Learning Research, 12*, 2825–2830.
— Verified (JMLR). Author list as printed on the JMLR page; check spelling against the PDF when
entering it in Word.

**Hagberg, A. A., Schult, D. A., & Swart, P. J. (2008).** Exploring network structure, dynamics,
and function using NetworkX. *Proceedings of the 7th Python in Science Conference (SciPy 2008)*,
11–15.
— Verified.

**Csárdi, G., & Nepusz, T. (2006).** The igraph software package for complex network research.
*InterJournal, Complex Systems*, 1695.
— Verified (CRAN citation info).

**Hunter, J. D. (2007).** Matplotlib: A 2D graphics environment. *Computing in Science &
Engineering, 9*(3), 90–95. DOI 10.1109/MCSE.2007.55.
— Verified.

**McInnes, L., Healy, J., & Astels, S. (2017).** hdbscan: Hierarchical density based clustering.
*Journal of Open Source Software, 2*(11), 205. DOI 10.21105/joss.00205.
— Verified. The implementation; Campello et al. (2013) is the algorithm.

Not given a reference (software without a paper, cited by name only in Table 3): Plotly, PyVis,
WordCloud, python-louvain (its algorithm is Blondel et al., 2008).

**Martin, F., & Johnson, M. (2015).** More efficient topic modelling through a noun only
approach. *Proceedings of the Australasian Language Technology Association Workshop 2015*,
111–115.
— Verified 9 September 2026 (ACL Anthology U15-1013). Supports the noun/adjective-only token
filter in Section 4.5.2: a nouns-only corpus gave a topic model as coherent as, and more
efficient than, the full corpus.

**Salton, G., & Buckley, C. (1988).** Term-weighting approaches in automatic text retrieval.
*Information Processing & Management, 24*(5), 513–523. DOI 10.1016/0306-4573(88)90021-0.
— Verified 10 September 2026 (ScienceDirect / ACM DL). The tf–idf weighting family used for the
classical topic models (Chapter 8); pairs with Spärck Jones (1972) for the idf component.

---

## Added for Chapter 8 theory (all verified 11 September 2026)

**Eckart, C., & Young, G. (1936).** The approximation of one matrix by another of lower rank.
*Psychometrika, 1*(3), 211–218. DOI 10.1007/BF02288367.
— Verified (Springer). The theorem that makes the truncated SVD the best rank-K approximation
in the least-squares sense; the guarantee LSA rests on (Section 8.3.1).

**Lee, D. D., & Seung, H. S. (2001).** Algorithms for non-negative matrix factorization.
*Advances in Neural Information Processing Systems 13*, 556–562.
— Verified (NIPS proceedings). The multiplicative update rules for the Frobenius and
Kullback–Leibler objectives; pairs with Lee & Seung (1999), which gives the parts-based
interpretation.

**Boutsidis, C., & Gallopoulos, E. (2008).** SVD based initialization: A head start for
nonnegative matrix factorization. *Pattern Recognition, 41*(4), 1350–1362.
— Verified (ScienceDirect / ADS). NNDSVD, the deterministic SVD-based initialisation used in
production (`nndsvda`), which is why NMF is nearly reproducible across seeds (Section 8.3.4).

**Hoffman, M. D., Blei, D. M., & Bach, F. (2010).** Online learning for latent Dirichlet
allocation. *Advances in Neural Information Processing Systems 23*.
— Verified (NeurIPS proceedings; NeurIPS 2021 Test of Time award). The online variational Bayes
algorithm behind scikit-learn's `learning_method="online"` (Section 8.4.1).

**Carbonell, J., & Goldstein, J. (1998).** The use of MMR, diversity-based reranking for
reordering documents and producing summaries. *SIGIR '98*, 335–336. DOI 10.1145/290941.291025.
— Verified (ACM DL). Maximal marginal relevance, used to re-rank BERTopic's keyword lists
(Section 8.5.1).

**Callon, M., Courtial, J.-P., Turner, W. A., & Bauin, S. (1983).** From translations to
problematic networks: An introduction to co-word analysis. *Social Science Information, 22*(2),
191–235. DOI 10.1177/053901883022002003.
— Verified (SAGE). The origin of co-word analysis: mapping a field's structure from the
co-occurrence of its terms. Cited in Section 8.2.1 as the lineage of the co-occurrence track;
Callon et al. (1991) remains the citation for the method's later, indexed-term form.

**Justeson, J. S., & Katz, S. M. (1995).** Technical terminology: Some linguistic properties and
an algorithm for identification in text. *Natural Language Engineering, 1*(1), 9–27.
— Verified 11 September 2026 (Cambridge Core). The linguistic basis for taking noun phrases as
the unit of a domain vocabulary: technical terms are overwhelmingly noun phrases of nouns and
adjectives, and rarely contain verbs, adverbs or conjunctions. Section 8.2.2.

**Halko, N., Martinsson, P.-G., & Tropp, J. A. (2011).** Finding structure with randomness:
Probabilistic algorithms for constructing approximate matrix decompositions. *SIAM Review,
53*(2), 217–288.
— Verified (SIAM / Caltech). The randomised range-finder behind scikit-learn's
`algorithm="randomized"` truncated SVD and the `nndsvda` initialisation; the reason LSA and NMF
carry a seed at all (Sections 8.3.2, 8.3.4).

**Rousseeuw, P. J. (1987).** Silhouettes: A graphical aid to the interpretation and validation of
cluster analysis. *Journal of Computational and Applied Mathematics, 20*, 53–65.
DOI 10.1016/0377-0427(87)90125-7.
— Verified (ScienceDirect / ACM DL). The tightness-against-separation construction that the
cohesion measure of Section 8.2.4 follows, applied to communities rather than to single points.

## Added for Chapter 8 benchmark and temporal sections (all verified 12 September 2026)

**Beltagy, I., Lo, K., & Cohan, A. (2019).** SciBERT: A pretrained language model for
scientific text. *EMNLP-IJCNLP 2019*, 3615–3620. ACL Anthology D19-1371.
— Verified. Section 8.5.6, encoder benchmark.

**Singh, A., D'Arcy, M., Cohan, A., Downey, D., & Feldman, S. (2023).** SciRepEval: A
multi-format benchmark for scientific document representations. *EMNLP 2023*, 5548–5566.
ACL Anthology 2023.emnlp-main.338.
— Verified. The paper that introduces SPECTER2; Section 8.5.6.

**Ostendorff, M., Rethmeier, N., Augenstein, I., Gipp, B., & Rehm, G. (2022).** Neighborhood
contrastive learning for scientific document representations with citation embeddings.
*EMNLP 2022*, 11670–11688. ACL Anthology 2022.emnlp-main.802.
— Verified. SciNCL; Section 8.5.6.

**Song, K., Tan, X., Qin, T., Lu, J., & Liu, T.-Y. (2020).** MPNet: Masked and permuted
pre-training for language understanding. *Advances in Neural Information Processing Systems,
33*, 16857–16867.
— Verified. Base model of all-mpnet-base-v2; Section 8.5.6.

**Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., & Zhou, M. (2020).** MiniLM: Deep
self-attention distillation for task-agnostic compression of pre-trained transformers.
*Advances in Neural Information Processing Systems, 33*, 5776–5788.
— Verified. Base model of all-MiniLM-L6-v2; Sections 8.5.6 and 8.6.3.

**Wilcoxon, F. (1945).** Individual comparisons by ranking methods. *Biometrics Bulletin,
1*(6), 80–83.
— Verified. The paired signed-rank test of Sections 8.5.6 and 8.6.3.
