# Open scholarly data infrastructure for an open, reproducible literature-synthesis tool (state: 10 December 2026)

All pages were retrieved on 2026-12-10 unless a different date is given. Where a source's own date is known, it is shown in brackets. Some findings rest on search-engine summaries rather than a fetched page, and they are marked "(search summary)". Several OpenAlex blog posts from November–December 2026 had no individual URL in the fetched page, so they are cited to the blog index page.

## 1. OpenAlex in 2025–2026: API, pricing, snapshot, the Walden rewrite, topics, abstracts, references, quality

### Takeaway
OpenAlex is still the only CC0, full-scale, ID-linked open alternative to Scopus and WoS. Two things changed in 2025–2026:
- **Walden.** A rewrite of the whole system became the default on 4 Nov 2025 and added about 190M works.
- **Metered access.** In 2026 the API moved to usage-based pricing with API keys: $1/day free, and a key is needed for cursor paging.

Late 2026 brought big quality changes:
- 17.3M duplicates merged (4 Nov 2026).
- A new reference matcher: linked references went from 67% to 84%, and citations from 3.04B to 3.48B (16 Nov 2026).
- Full reference lists, including unmatched raw strings, at `/works/{id}/references`.

Abstracts remain a weak point: they are stored only as an inverted index, about 40% of records lack one, and publishers have had abstracts removed.

### Cited Findings
**Access, pricing, rate limits (2026)**
- Free tier: $1 of API usage per day, no payment method, resets at midnight UTC. A new account spends its first $1 at "up to $0.10 every 5 minutes". Pay-as-you-go prepaid credit expires 3 months after the last purchase. The page was "Last updated November 29, 2026" — [OpenAlex pricing](https://help.openalex.org/access/pricing/)
- Paid tiers:
  - Member: $5,000/yr with a $20/day API budget.
  - Member+: $10,000/yr with $100/day, plus daily sync.
  - Partner: from $20,000/yr with $200+/day, plus daily sync.
  - PDF sync add-on (Member+ or Partner only), priced by quote.
  - — [OpenAlex pricing](https://help.openalex.org/access/pricing/)
- Third-party summaries give different tier figures, for example "Member $100/day". The official page above is authoritative — [search summary incl. casrai.org](https://casrai.org/news/openalex-api-keys-mandatory-usage-based-pricing-2026)
- Per-call prices:
  - Singleton lookup by ID or DOI: $0.
  - List/filter: $0.10 per 1,000.
  - Search: $1.00 per 1,000.
  - PDF/TEI-XML download: $10.00 per 1,000.
  - — ["New Features and Usage-Based Pricing", OpenAlex blog](https://blog.openalex.org/category/openalex); same figures as per-request costs in [OpenAlex authentication docs](https://help.openalex.org/api/authentication/)
- API keys:
  - Introduced 13 Feb 2026 — third-party summaries ([freeapihub](https://freeapihub.com/blog/openalex-api-keys-required-guide), [casrai](https://casrai.org/news/openalex-api-keys-mandatory-usage-based-pricing-2026)); I found no primary date.
  - The pricing blog post says "API keys are now required" — [OpenAlex blog](https://blog.openalex.org/category/openalex)
  - The current docs instead say basic queries work without a key, but a free key is required for cursor paging past the first page. A key gives 10× the keyless budget, which implies about $0.10/day keyless — [OpenAlex authentication docs](https://help.openalex.org/api/authentication/)
  - The two statements conflict; the current docs are the later source.
- Per-second rate limits:
  - No key 10, free key 30, Member 50, Member+/Partner 50.
  - Semantic search: 1/s for every tier.
  - Searches with more than 5 boolean operators: 1–5/s.
  - Before 27 June 2026, every caller could send 100 requests/s.
  - — [OpenAlex authentication docs](https://help.openalex.org/api/authentication/)
- Data licence: the data is CC0, and you "pay for API capacity rather than the data" — [OpenAlex authentication docs](https://help.openalex.org/api/authentication/)

**Snapshot and bulk data**
- The full snapshot is free, CC0 and "refreshed every quarter". Daily snapshot/sync is part of Member+ and Partner. More than 70M OA PDFs (plus TEI XML) are available through the paid PDF sync add-on — [OpenAlex pricing](https://help.openalex.org/access/pricing/)
- The pricing-launch post said PDFs and TEI XML for 60M OA works could be downloaded in bulk via the API or a new CLI. It also launched semantic search (beta, embedding-based; "we don't recommend using it for sensitive production workflows yet") and advanced search (proximity, exact match, wildcards, queries up to 8 kB) — [OpenAlex blog](https://blog.openalex.org/category/openalex)

**Walden (data pipeline rewrite)**
- Walden became the default dataset for API and UI on 4 Nov 2025. The schema stayed the same, and 190M new works came from DataCite and institutional repositories — [openalex-users Google Group, 4 Nov 2025](https://groups.google.com/g/openalex-users/c/-1_wU8yQXGk)
- The legacy dataset (`data-version=1`) was to be dropped by 1 Dec 2025. The OREO comparison tool was taken down because legacy data was no longer updated — [search summary of OpenAlex blog](https://blog.openalex.org/were-rebuilding-openalex-while-its-running-heres-whats-changing)
- The 2025 review [published 6 Jan 2026] reported:
  - Walden "added more than 190 million new works".
  - Repository-only records sit in a subset called "xpac".
  - 1.5B monthly API calls (OpenAlex 1B + Unpaywall 0.5B).
  - $800k ARR target reached and a $3.5M Wellcome grant for funding metadata.
  - Higher costs than projected from running both systems in parallel.
  - 2026 plans: community curation, funding metadata, research software as first-class objects.
  - — [OpenAlex: 2025 in Review](https://blog.openalex.org/?p=3924)
- Walden runs on a new Databricks-based codebase, and "fixes that used to take two weeks now take a day" — (search summary of the Q2 2026 Town Hall post; the post itself was not fetched) [OpenAlex blog](https://blog.openalex.org/category/uncategorized/)
- Corpus size, late 2026:
  - Core corpus about 323M works; default view about 295M.
  - The expansion corpus ("xpac") holds about 122M thinner records, mostly datasets and repository items, included only with `corpus=all`.
  - — [OpenAlex blog index, works-nesting post, ~Nov 2026](https://blog.openalex.org/)
- Independent pre/post-Walden comparison: September 2025 snapshot vs Walden 2026-02-25, journal articles 2018–2024 [24 Mar 2026] — [Haupka, SUB Göttingen](https://subugoe.github.io/scholcomm_analytics/posts/walden_analysis/main.html)
  - Journal articles grew from 34,884,266 to 35,249,948 (+1.05%); about 240,000 come from xpac.
  - Referenced-works counts rose: Elsevier +8.02%, IEEE +15.32%, MDPI +6.35%, attributed to better reference parsing.
  - OA labels changed sharply: diamond +249%, gold −41.8%, closed −8.8%.

**Late-2026 data-quality releases** (all from the [OpenAlex blog index](https://blog.openalex.org/) and the [category page](https://blog.openalex.org/category/uncategorized/); individual post URLs were not visible)
- **Duplicates:** 17,315,197 duplicate works merged, published 4 Nov 2026. The matcher was right 99.1% of the time when it joined records and found 92.2% of copies.
- **Reference matcher:** run over 1.76B reference strings. On 16 Nov 2026 citations rose by 444M (+15%, from 3.04B to 3.48B), and linked references rose from 67% to 84% of references to works in OpenAlex.
  - Next steps: nightly matching of new references, and fixes for edition-level matches, PDF run-ons and links inherited from Microsoft Academic Graph.
- **Reference lists:** full lists at `/works/{id}/references`; about 165M works have one.
  - Unmatched references now appear with raw text, raw DOI and a null work ID.
  - In the daily snapshot (`references` folder) from 26 Nov 2026, and in the public snapshot from its next release.
  - Reference text is not yet searchable.
- **Other additions:**
  - CRediT contributor roles for about 3M works.
  - Funders and grants extracted from OA full text, covering about 15.7M works.
  - Parent/child "works nesting".
  - 7.4M component DOIs added.
  - Open Journal Systems (OJS) journal coverage up from 80% to 95%.
  - `listed_in` source lists (61 lists).
  - Review links (about 2.7M).
  - `software-agent` author type.
- **Breaking change:** old relationship field names were removed on 7 Dec 2026.

**Topics**
- Hierarchy: 4 domains, 26 fields, 252 subfields, 4,516 topics. Built with CWTS from the citation network. A deep-learning classifier assigns topics from title, abstract, citations and journal name; each work gets a primary topic plus additional ones. Topic keywords were LLM-written from top-cited papers — [OpenAlex help: topics](https://help.openalex.org/data/topics/)
- Another OpenAlex page gives 254 subfields (search summary). An arXiv paper says the model fine-tunes multilingual BERT and assigns up to 3 topics — [arXiv 2408.04163](https://arxiv.org/pdf/2408.04163)
- Critique: each work has one main topic, which limits thematic retrieval. Example: an article on regulating animal cruelty in China got no law topic — [arXiv 2512.16434 (Dec 2025 review)](https://arxiv.org/html/2512.16434v1)

**Abstracts**
- OpenAlex gives abstracts only as `abstract_inverted_index` (word → positions). Like Microsoft Academic Graph, it does not offer plaintext abstracts "due to legal constraints" — [OpenAlex work object docs](https://docs.openalex.org/api-entities/works/work-object) (search summary)
- Springer Nature's non-OA abstracts were removed in Nov 2022, and Elsevier apparently did the same in Nov 2024. The Elsevier removal is estimated at about 1.1M abstracts for current closed journal articles, up to 11.5M across all years — [Kramer, "More open abstracts?" (Nov 2024)](https://bmkramer.github.io/SesameOpenScience_site/thought/202411_open_abstracts)
- 40% of records in the standard (non-xpac) release (107.3M) lack an abstract — [arXiv 2512.16434](https://arxiv.org/html/2512.16434v1)
- Elsevier, Taylor & Francis, IEEE and ACS deposited no abstracts in Crossref in 2023–2024 (Van Eck & Waltman 2025, as cited in [arXiv 2512.16434](https://arxiv.org/html/2512.16434v1))

**Coverage and quality compared with Scopus and WoS (2024–2026 studies)**
- Culbert et al., *Scientometrics* 2025, 16.8M publications shared by all three databases:
  - Average source-reference counts and internal coverage comparable to WoS and Scopus.
  - OpenAlex has more ORCIDs and fewer abstracts.
  - — [arXiv 2401.16359](https://arxiv.org/abs/2401.16359)
  - The same study counts 586M references in OpenAlex vs 725M (WoS) and 727M (Scopus) for those records — [arXiv 2512.16434 citing Culbert et al.](https://arxiv.org/html/2512.16434v1)
  - Internal reference coverage is 83.2% relative to WoS and 83.6% relative to Scopus — (search summary of the [Scientometrics article](https://link.springer.com/article/10.1007/s11192-025-05293-3); paywalled, not fetched)
- Record counts: OpenAlex 243M, WoS 71.2M, Scopus 65.6M. The overlap of about 16.7M is 74% of WoS, 60% of Scopus and 21% of OpenAlex — (search summary) [Torres-Salinas & Arroyo-Machado, arXiv 2601.21908 (Jan 2026)](https://arxiv.org/pdf/2601.21908v1); the abstract page itself gave no figures.
- Reference retrieval rates of 94.2% (WoS), 89.9% (Scopus) and 68.9% (OpenAlex) appeared in a search snippet of the same review, but I could not trace them to an original study — [arXiv 2601.21908](https://arxiv.org/pdf/2601.21908v1). Treat them as unverified; they predate the Nov 2026 reference matcher.
- Gaps documented in a Dec 2025 review — [arXiv 2512.16434](https://arxiv.org/html/2512.16434v1):
  - **References:** 64% of records (173.5M) have no references, and OpenAlex dropped references to non-indexed items. The Nov 2026 reference-list release partly fixes this.
  - **"Clandestine" references:** at least 9% of references in three journals were deposited in Crossref but absent from the article (Besançon et al. 2024).
  - **Author splits:** Claudia Goldin's works are spread over 3 author profiles; a correction request was unresolved after 3 months.
  - **Affiliations:** more than 60% of records lack full institutional information (Zhang et al. 2024). For École des Ponts, recall was 93% but 24% of retrieved works belonged to other institutions (Bordignon 2024).
  - **Document types:** more than 300k works labelled article/review in OpenAlex have a different type in WoS, and OpenAlex was mostly wrong (Mongeon et al. 2025). Only 20% of "new editor in chief" items were typed as editorials.
  - **Language:** language errors overestimate English (Céspedes et al. 2025).
  - **Citation splits between versions:** a PubMed record and the Nature version of the same article had 66,550 and 3,729 citations.
- Other studies:
  - Thelwall & Jiang (2025): OpenAlex is suitable for citation analysis in most fields.
  - Scheidsteger et al. (2025), 335k articles from 48 German universities: article-level agreement, but differences by university and subject.
  - — [arXiv 2512.16434](https://arxiv.org/html/2512.16434v1)

### Inferences
- **References for coupling.** For the planned OpenAlex adapter, `referenced_works` (IDs) now covers about 84% of references to indexed works. The new `/works/{id}/references` endpoint also gives the raw strings of unmatched references. A tool can therefore use IDs for coupling and co-citation and fall back to string matching (as for Scopus/WoS) for the rest. That keeps the existing reference-string parser useful.
- **Reproducibility needs frozen data.** OpenAlex changes in large, sudden steps: +444M citations on one day, 17M merges, an OA relabelling. "Re-query the API" therefore does not reproduce a run. The tool should:
  - store the retrieved raw JSON as the corpus file (so it enters the run_id digest);
  - record the retrieval date and the API or snapshot version;
  - offer "rebuild from the quarterly CC0 snapshot" as the canonical reproducible path.
- **Cost of a typical harvest.** Assuming 200 records per page, a ~2–5k-paper corpus is roughly 10–25 list calls, far inside the free $1/day. A free key is still needed because cursor paging requires one, so the adapter needs key handling from config or environment. Bulk PDF downloads ($10 per 1,000) and semantic search are the expensive operations.
- **Abstracts must not be redistributed.** The inverted index is a legal workaround. A tool should rebuild abstracts locally for text mining but should not redistribute rebuilt abstract text in published outputs. Share work IDs and code instead (the "hydration" pattern).
- **Topics are not a substitute for the tool's own models.** OpenAlex topics come from a fixed taxonomy (4,516 topics) with one primary topic per work. They are useful as a baseline or external label set for evaluation.

### Gaps
- No primary date found for when API keys became mandatory (third-party sources say 13 Feb 2026), and the official docs disagree on whether keyless use still works.
- No price found for the new `/works/{id}/references` endpoint, and no date for when reference lists reach the public quarterly snapshot.
- No 2026 peer-reviewed comparison of OpenAlex with Scopus/WoS after the Nov 2026 reference matcher and deduplication. All published coverage figures predate them.
- No accuracy figure found for the topic classifier. The methods paper and the `ourresearch/openalex-topic-classification` repository were not checked.
- The Q2 2026 Town Hall post (Databricks, one-day fixes) and the Walden blog post were seen only through search summaries.

## 2. Crossref, OpenCitations and Semantic Scholar

### Takeaway
- **Crossref:** the upstream DOI metadata source. All references have been open since 2022, but abstract coverage depends on the publisher (about 50% of current journal articles in early 2024; the large closed publishers deposit none). Public API rate limits were tightened on 1 Dec 2025.
- **OpenCitations:** 2.56B open DOI-to-DOI citations (July 2026), with a bibliographic store (Meta) aligned to OpenAlex IDs.
- **Semantic Scholar:** the richest source of free derived data: citation contexts, intents, SPECTER2 embeddings, TLDRs and 16M parsed full texts. However, its API licence restricts sharing and commercial use, which conflicts with the ODC-BY labels on its bulk datasets.

### Cited Findings
**Crossref**
- **References open:** the 2022 membership-terms amendment removed the "reference distribution preference", so all references in Crossref are open metadata from 3 June 2022 — [Crossref blog](https://crossref.org/blog/amendments-to-membership-terms-to-open-reference-distribution-and-include-uk-jurisdiction/). Crossref lists "100% of references made open by default (2022)" — [Crossref operations](https://www.crossref.org/operations-and-sustainability/) (search summary)
- **Abstract coverage:**
  - 21% of journal articles from 2018–2020 had abstracts in Crossref, against 86% with abstracts in WoS (2020 figures) — [Crossref blog "Open abstracts: where are we?" (25 Sep 2020)](https://www.crossref.org/blog/open-abstracts-where-are-we/)
  - Early 2024: 49.7% of current journal articles had open abstracts (up from 20.7% at the launch of the Initiative for Open Abstracts, I4OA). Wiley reached 77% by end of 2023; Elsevier and T&F did not yet deposit abstracts — (search summary) [Crossref I4OA hall of fame 2023](https://www.crossref.org/blog/i4oa-hall-of-fame-2023-edition)
  - A 2026 biomedical preprint audit found MDPI, Frontiers, OUP, PLOS and SAGE at 100% and Wiley at 99.1% (non-peer-reviewed sample) — (search summary) [arXiv 2606.24897](https://arxiv.org/pdf/2606.24897)
- **Participation Reports:** per-member completeness for 11 metadata elements, including references and abstracts. Expanded in Oct 2025 to all members and resource types (more than 175M records) — (search summary) [Crossref participation reports](https://crossref.org/documentation/reports/participation-reports/)
- **REST API rate limits** [post 5 Nov 2025; effective 1 Dec 2025; first change since 2013]:
  - Public pool: 5 req/s for single records and 1 req/s for lists, concurrency 1.
  - Polite pool (mailto): 10 req/s single and 3 req/s lists, concurrency 3.
  - Annual public data file contains all metadata; monthly snapshots only with paid Metadata Plus.
  - — [Crossref blog](https://crossref.org/blog/announcing-changes-to-rest-api-rate-limits/)
- **Retraction Watch:** retractions are queryable in the REST API through update-type filters and updated every working day. A CSV is available from a git repository, and Labs API annotations are being deprecated in favour of the GitLab file — (search summary) [Crossref Retraction Watch docs](https://crossref.org/documentation/retrieve-metadata/retraction-watch/), [Crossref community](https://community.crossref.org/t/deprecating-retraction-watch-annotations-in-the-labs-api/15884)

**OpenCitations**
- **Index** (dump of 2026-07-28): 2,559,460,009 citations. Sources: Crossref (Feb 2026 version), JaLC (Aug 2025), and the new sources OUTCITE and Matilda. Formats: CSV, N-Triples, Scholix, RDF, QLever DB.
- **Meta** (dump of 2026-06-27): 147M+ bibliographic entities, 422M+ authors, 2.3M+ venues, aligned with OpenAlex identifiers.
- DataCite appears in the Jan 2026 Meta dump, not in the latest ones. The page does not state a licence.
- — [OpenCitations downloads](https://download.opencitations.net/)
- As of July 2025 the Index held more than 2.2B citations from five sources — [OpenAIRE OpenCitations guide](https://www.openaire.eu/opencitations-guide) (search summary)

**Semantic Scholar (Ai2)**
- Datasets release "2026-12-01" (records; licence):
  - papers: 200M; ODC-BY.
  - abstracts: 100M; ODC-BY.
  - authors: 75M; ODC-BY.
  - citations: 2.4B; ODC-BY. Each citation carries an influence flag, intent classification and citation context.
  - embeddings-specter_v2: 120M; Apache 2.0.
  - s2orc_v2: 16M full texts parsed from OA PDFs, with sentences, paragraphs and bibliography entries; ODC-BY. It replaces s2orc (10M).
  - tldrs: 58M; ODC-BY.
  - paper-ids: 450M; ODC-BY.
  - — [S2 datasets API, latest release](https://api.semanticscholar.org/datasets/v1/release/latest)
- API licence agreement:
  - Use is for "legitimate, non-commercial, research and/or educational purposes".
  - Licensees may not "sell, lease, share, transfer, sublicense, commercialize" data obtained through the API.
  - Public use must point back to Semantic Scholar, with name and logo.
  - Commercial use needs an expanded licence.
  - Terms can change with 30 days' notice.
  - — [S2 API License Agreement](https://api.semanticscholar.org/license)
- API keys: a 1 RPS introductory limit across endpoints, higher after review. Bulk datasets need a key for download links — (search summary) [S2 API overview](https://semanticscholar.org/product/api)
- The 2020 S2ORC release was CC BY-NC (non-commercial), and S2ORC has since become a continuously updated part of the PDF pipeline — (search summary) [allenai/s2orc GitHub](https://github.com/allenai/s2orc)

### Inferences
- **Crossref is the right upstream source** for DOI-level checks (metadata, retractions, update relations) and for references. It is a poor sole abstract source for business and management literature, where Elsevier, T&F and others dominate and deposit no abstracts.
- **Crossref polite-pool limits** (3 list requests/s) make bulk harvesting through the REST API slow. Corpora above a few hundred thousand records should start from the annual public data file or from OpenAlex.
- **OpenCitations as a cross-check.** It is a DOI-to-DOI graph and so misses books and grey literature without DOIs. It is a good independent validator for a citation network built from OpenAlex, which also uses Crossref as its main reference source.
- **Semantic Scholar is the best ready-made source** of SPECTER2 embeddings and citation contexts and intents. Two cautions:
  - The licensing is layered: the datasets say ODC-BY, but the API licence forbids "sharing" data. A reproducible tool should fetch S2 data at run time and not redistribute it, and should cite the release ID (e.g. "2026-12-01").
  - SPECTER2 vectors computed locally from the open model avoid the problem for abstracts the user already holds.

### Gaps
- No current global percentage of Crossref records with abstracts or references; Participation Reports give per-member figures only.
- OpenCitations' data licence was not visible on the download page. It is widely reported as CC0, but I did not verify that in this session.
- Not verified: whether the S2 API licence terms override the ODC-BY dataset licence for bulk downloads, and the current API rate limits for keyless use (sources conflict: 100 req per 5 min vs a shared pool).

## 3. Other open and free sources: Unpaywall, CORE, Europe PMC/PMC, arXiv, DBLP, Dimensions, Lens, ORKG, Wikidata/Scholia, ORCID/ROR

### Takeaway
None of these replaces OpenAlex as a general corpus source, but several fill specific needs:
- Unpaywall (OA status, now a slice of OpenAlex).
- PMC OA (biomedical full text, moved to AWS S3 in Aug 2026).
- arXiv (preprint full text, redistribution-restricted).
- CORE (repository full text, machine-processing licence).
- DBLP (CC0 computer-science metadata, no citations).
- Dimensions (free for non-commercial scientometric research by application).
- ORKG (structured contribution comparisons).
- Wikidata (scholarly graph split off in May 2025).
- ORCID and ROR (CC0 identifier data).

### Cited Findings
- **Unpaywall**
  - Now treated as a slice of OpenAlex in a specific format — [OpenAlex 2025 in Review](https://blog.openalex.org/?p=3924)
  - Its move to the new codebase changed about 23% of works, about 10% in oa_status and 5% in is_oa, with "overall precision the same" — [OpenAlex blog, Major update to Unpaywall](https://blog.openalex.org/major-update-to-unpaywall-database) (search summary)
  - In Dec 2025 up to 10M records were changed to match OpenAlex; diamond OA shows as gold in Unpaywall — [Unpaywall Google Group](https://groups.google.com/g/unpaywall/c/u0HqzH_MzXo) (search summary)
- **CORE**
  - Data is for machine processing, not for reading the original publications. Users must acknowledge CORE. Academic members get a free non-commercial API licence for internal use — [CORE terms](https://www.core.ac.uk/terms) (search summary)
  - API rate limit: 1 batch request or 5 single requests per 10 s. Older dataset dumps are free under ODC-BY; recent ones need a purchased licence or Sustaining membership — [CORE services](https://core.ac.uk/services) (search summary)
  - 207M searchable papers from more than 10k data providers (undated flyer) — [CORE API flyer](https://oai.core.ac.uk/resources/Flyer-API-Service.pdf) (search summary)
- **PMC Open Access subset**
  - Distribution moved from FTP to the PMC Cloud Service. Legacy FTP and Cloud files were removed the week of 24 Aug 2026 [notice 26 Aug 2026] — [NLM Technical Bulletin](https://www.nlm.nih.gov/pubs/techbull/jf26/jf26_Changes_to_PMC_ArtDsDistribServs_2026.html) (search summary)
  - The public S3 bucket `pmc-oa-opendata` (us-east-1) allows anonymous `--no-sign-request` access and is organised by article version — [PMC AWS](https://pmc.ncbi.nlm.nih.gov/tools/pmcaws), [AWS Open Data registry](https://registry.opendata.aws/ncbi-pmc/) (search summary)
  - Licence groups: commercial use allowed (CC0, CC BY, CC BY-SA, CC BY-ND) and non-commercial (CC BY-NC*) — [PMC OA subset](https://pmc.ncbi.nlm.nih.gov/tools/openftlist) (search summary)
- **Europe PMC**
  - The REST Articles API offers citations, references and `fullTextXML` methods. The Annotations API serves text-mined annotations over abstracts and OA full text (W3C Open Annotation model). No key required — [europepmc R package docs](https://cloud.r-project.org/web/packages/europepmc/refman/europepmc.html), [Annotations API](https://www.ebi.ac.uk/europepmc/annotations_api/v2/api-docs.json) (search summary)
  - About 1.7M OA full texts as of 2018 — [NAR 2018](https://academic.oup.com/nar/article/46/D1/D1254/4637578) (search summary, dated)
- **arXiv**
  - OAI-PMH is "the preferred way to bulk-download or keep an up-to-date copy of arXiv metadata". The full dataset is on Kaggle; processed PDFs and source files are on Amazon S3.
  - Under the default licence, arXiv has only non-exclusive distribution rights and so cannot grant others redistribution rights. "If you build indexes or tools based on the full-text, you must link back to arXiv". "Please do not attempt to download the complete corpus programmatically"; custom harvesting should use bursts of 4 req/s.
  - — [arXiv bulk data help](https://info.arxiv.org/help/bulk_data.html)
- **DBLP**
  - Metadata has been CC0 since Nov 2019; citable monthly snapshots with DOIs (e.g. 10.4230/dblp.xml.2026-11-01). No abstracts and no citation links; bots are blocked, so use the dumps — [Dagstuhl news](https://www.dagstuhl.de/en/dblp/news/2019/license-change-to-cc0), [DataHub dblp](https://datahub.io/commons/dblp) (search summary)
- **Dimensions**
  - Free version for personal, non-commercial use, with a 500-record export limit — [Dimensions help](https://help.dimensions.ai/en/articles/9777473) (search summary)
  - Free access (Analytics, API, BigQuery) for non-commercial scientometric research projects ("2000+ research projects") — [Dimensions scientometric research](https://www.dimensions.ai/scientometric-research) (search summary)
  - Free Metrics API for non-commercial use — [Dimensions metrics API](https://www.dimensions.ai/products/all-products/metrics-api) (search summary)
- **Lens**
  - Scholarly API access is requested from the user profile; one library guide describes a 14-day free trial after approval. Use is governed by the Lens Terms of Use — [Lens API docs](https://docs.api.lens.org/), [Syracuse guide](https://researchguides.library.syr.edu/lensguide/use) (search summary)
  - A third-party claim of "1,000 requests/day free" was not verified.
- **ORKG**
  - Versionable tabular "comparisons" of research contributions, accessible through a REST API, a Python/R package and a web frontend — [arXiv 2401.13365](https://arxiv.org/pdf/2401.13365) (search summary)
  - More than 10k papers and more than 1k comparisons (2023 figure, likely outdated) — (search summary)
  - A Jan 2026 paper reports that symbolic querying over ORKG comparisons gives the most precise and reproducible answers to review-style questions — [arXiv 2601.05051](https://arxiv.org/pdf/2601.05051) (search summary)
- **Wikidata / Scholia**
  - The Wikidata Query Service (WDQS) graph split went live on 9 May 2025. Scholarly articles moved to `query-scholarly.wikidata.org`, so queries that span both graphs need federation. The legacy full-graph endpoint was to be deprecated in Nov 2025, and users report incomplete or misplaced items — [Wikidata: WDQS graph split](https://www.wikidata.org/wiki/Wikidata:SPARQL_query_service/WDQS_graph_split), [Meta: WikiCite/WDQS graph split](https://meta.wikimedia.org/wiki/WikiCite/WDQS_graph_split) (search summary)
  - Scholia depends heavily on WDQS — [CEUR-WS Vol-4064](https://ceur-ws.org/Vol-4064/PD-paper3.pdf) (search summary)
- **ORCID and ROR**
  - The ORCID Public Data File is published at least annually under CC0 — [ORCID annual data files](https://info.orcid.org/documentation/features/annual-data-files) (search summary)
  - The ROR data dump is CC0 (GeoNames location data is CC BY 4.0), versioned on Zenodo and moving to schema v2 — [Zenodo ROR dump](https://zenodo.org/records/17178491) (search summary)

### Inferences
- **For a management or psychology corpus** (like the flow and March 1991 studies), DBLP and arXiv are marginal. PMC/Europe PMC matter only for the psychology and health parts. OpenAlex plus Crossref plus Semantic Scholar is the core open stack.
- **Dimensions' free scientometric programme** is the only legal route to a second, curated citation database at no cost. It is useful for validation, but its outputs cannot be redistributed, so it is not a basis for reproducibility.
- **Wikidata/Scholia is no longer a practical bulk source** for bibliometrics after the graph split. Treat it as an identifier crosswalk only.

### Gaps
- No 2026 figures for CORE full-text counts, Europe PMC OA full-text counts, or the PubMed baseline.
- No official Lens rate limits or free-tier terms for 2026, and no official ORKG 2025–2026 API documentation or size statistics.
- Not established whether Wikidata's legacy full-graph endpoint actually closed in Nov 2025.

## 4. Licensed sources and the law: Scopus and WoS terms, EU DSM Directive Art. 3/4, German §60d UrhG

### Takeaway
Scopus API terms allow text and data mining (TDM) for academic research by subscribing institutions, and TDM rights are automatic only in the EU Schengen area and the UK. Sharing the data even for reproducibility needs Elsevier's written approval and is limited to a specific party. Public display outside the published scholarly work is forbidden.

German law (§60d UrhG, implementing DSM Art. 3) lets non-commercial researchers mine lawfully accessed works. It also lets them make the corpus available to a defined research group and to individual third parties *to verify research quality*, but not to the public. Under these constraints, a Scopus/WoS-based study can be reproduced only by people with their own subscription. Open-data rebuilds are the only route to public reproducibility.

### Cited Findings
**Scopus (Elsevier) API academic-research use case** — [Elsevier Developer Portal: Academic Research (Scopus)](https://dev.elsevier.com/academic_research_scopus.html)
- Eligibility: researchers affiliated with a Scopus-subscribing institution.
- TDM rights: "Authorized users from Scopus subscribing institutions will not automatically be granted text and data mining rights on Scopus" unless "the institution is located in one of the Schengen (only EU) and UK countries".
- Scope: "non-commercial, academic purposes only"; "no 3rd party or consultant access"; "limited in scope to a specific discipline – no mining of the entire Scopus dataset".
- Retention: "Retention of original research dataset is limited to archival purposes and reproduction of the research results". "Data use outside of the scope of the original research is not permitted".
- Sharing: "Public sharing of data for purpose of reproducibility with a specific party is permissible upon written request and explicit written approval".
- Display: "Display of Scopus data on a website or in any other public forum outside of the output format of the scholarly published work" is not allowed.
- Fields: a list of 24 permitted field types (DOI, abstract, authors, citation counts, ...); "fields other than those listed are explicitly prohibited".

**Elsevier TDM licence (ScienceDirect content)**
- Outputs may be shared with snippets of up to 200 characters around matched entities or with bibliographic metadata. Systematic redistribution of the dataset is prohibited. Sharing the list of DOIs used is suggested — [Elsevier TDM licence](https://www.elsevier.com/about/policies-and-standards/text-and-data-mining/license), [Elsevier TDM FAQ](https://www.elsevier.com/about/policies-and-standards/text-and-data-mining/faq) (search summary)
- A library licence summary: authorised users "may download a reasonable number of Records from Scopus.com using the Scopus API, and store them as a dataset for use in Text and Data Mining tools/projects" — [UBC Scopus licence](https://licenses.library.ubc.ca/Elsevier_Scopus) (search summary)

**Web of Science (Clarivate)**
- I found no public Clarivate statement of terms for sharing derived data or for TDM by individual subscribers.
- An institutional example (UW-Madison's licensed WoS dataset) restricts use to current UW-Madison researchers based in the US and bars sharing outside Big Ten Academic Alliance institutions — [UW-Madison](https://www.library.wisc.edu/data-services/clarivate-web-of-science-data-set) (search summary)
- A Wageningen University library guide lists the WoS API as allowing text mining, "in general ... for non-commercial research" — [WUR](https://wur.nl/en/show/text-and-data-mining-what-you-need-to-know-about-publisher-policies.htm) (search summary)

**EU DSM Directive (2019/790)**
- Article 3 is a mandatory exception for TDM by research organisations and cultural heritage institutions for scientific research, and it cannot be contracted out. Article 4 allows TDM by anyone, but rightholders may reserve rights ("opt-out"), e.g. with machine-readable means such as robots.txt-type metadata — [Kluwer Copyright Blog (Hugenholtz, 24 Jul 2019)](https://legalblogs.wolterskluwer.com/copyright-blog/the-new-copyright-directive-text-and-data-mining-articles-3-and-4/)
- Critiques: the opt-out creates legal uncertainty for authors and TDM developers ([Harvard JOLT](https://jolt.law.harvard.edu/assets/articlePDFs/v38/6-Bersh.pdf), search summary); "machine-readability" is contested ([Lund thesis](https://lup.lub.lu.se/student-papers/record/9237512/file/9237513.pdf), search summary).

**Germany §60d UrhG** — [gesetze-im-internet.de §60d](https://www.gesetze-im-internet.de/urhg/__60d.html)
- **Who may rely on it:** research organisations (non-commercial, or reinvesting all profits, or with a public-interest mandate; excluded if a company with decisive influence has preferred access to results), libraries, museums, archives, and individual researchers without commercial purpose.
- **What it allows:** reproductions for TDM under §44b(1)–(2) are permitted for scientific research.
- **Sharing:** non-commercial users may make the reproductions available to (1) a defined group of people for their joint scientific research and (2) individual third parties to verify the quality of scientific research. The making available must end when the joint research or the verification ends.
- **Retention:** institutions, but not individual researchers, may keep copies "mit angemessenen Sicherheitsvorkehrungen gegen unbefugte Benutzung" (with appropriate safeguards against unauthorised use) for as long as needed for research or verification.

### Inferences
- **Scopus/WoS-based runs are not publicly reproducible.** The fixed run IDs of the two published studies depend on licensed exports that cannot be published, and Scopus terms even restrict public display of Scopus data. §60d allows giving the corpus to a specific reviewer for verification, but not to the public.
- **The practical fix is the "DOI list plus open rebuild" pattern.** Publish the list of DOIs or EIDs and the code. Then provide an open-data adapter (OpenAlex) that rebuilds a comparable corpus from those IDs, and report how far the open and licensed versions agree.
- **Reference strings:** cited-reference strings from Scopus/WoS exports are database content, and redistributing them is covered by the same restrictions. OpenAlex's CC0 reference lists (with raw strings for unmatched references) avoid this problem.
- **Location matters.** A German university user benefits from automatic Scopus TDM rights (EU/Schengen) and from §60d. A user outside the EU/UK may need Elsevier's explicit permission.

### Gaps
- The EUR-Lex text of Directive 2019/790 could not be fetched (the pages rendered empty). I could not quote Art. 3(2) (storage of copies "including for the verification of research results"), Art. 4(3) or Art. 7(1). My understanding, not verified in this session, is that Art. 7(1) makes contract terms contrary to Arts. 3, 5 and 6 unenforceable. The one secondary snippet I found mentioned only Article 5, so check this against EUR-Lex.
- No primary Clarivate document on WoS API/export TDM terms or on sharing derived data.
- Not established: how the EU AI Act interacts with the TDM exceptions for LLM-based extraction tracks (out of scope here).

## 5. The open research information movement: Barcelona Declaration, institutions leaving WoS/Scopus, Leiden Ranking Open Edition

### Takeaway
Since 2024, momentum toward open research information has become institutional policy:
- The Barcelona Declaration (16 Apr 2024) has about 155 signatories, including national funders, Leiden University, Sorbonne and German institutions such as the Leibniz Association and TIB, and it held its 2026 conference in Berlin.
- CNRS dropped Scopus (end of 2023) and WoS (1 Jan 2026), and Sorbonne dropped WoS.
- CWTS publishes a Leiden Ranking Open Edition based entirely on OpenAlex.

For a tool, this means OpenAlex-based, open-data workflows are becoming the expected standard rather than a compromise.

### Cited Findings
- **Launch:** the Barcelona Declaration was announced on 16 Apr 2024, drafted by Kramer, Neylon and Waltman — [SPARC news, 16 Apr 2024](https://sparcopen.org/news/2024/barcelona-declaration-pushes-for-open-default-to-research-information/) (search summary)
- **Four commitments:** "make openness the default for the research information we use and produce"; "work with services and systems that support and enable open research information"; "support the sustainability of infrastructures for open research information"; "support collective action to accelerate the transition".
- **2026 events:** the 2026 conference in Berlin, a joint survey with COAR on repository metadata (3 Nov 2026), and a "Beyond 2027" task force (10 Dec 2026). — [barcelona-declaration.org](https://barcelona-declaration.org/)
- **Signatory list (counted on 2026-12-10):**
  - About 155 signatories (109 research-performing organisations, 18 funders/governments, 28 others) plus 59 supporters. This is a model tally of the list, so treat it as approximate.
  - Named signatories include FWF, NWO, ANR, Spain's research agency, Wellcome, Gates Foundation, Sorbonne, Leiden, Edinburgh, Utrecht, Zurich, Stanford Libraries, CSIC, CERN, Leibniz Association, TU Hamburg, Göttingen, Münster, Bamberg, TIB, FIZ Karlsruhe and DINI.
  - CNRS and DFG were not found on the page.
  - — [Barcelona Declaration signatories](https://barcelona-declaration.org/signatories/)
- **Other counts and signings:**
  - "More than 140 organisations across more than 30 countries" (May 2026) — [ERA Austria](https://era.gv.at/news-items/the-guild-signs-barcelona-declaration-on-open-research-information/) (search summary)
  - The Guild signed in May 2026 and Maastricht on 12 Jun 2026 — [Maastricht University](https://www.maastrichtuniversity.nl/research/open-science/barcelona-declaration-open-research-information) (search summary)
  - New signatories in 2025 included Wellcome, California Digital Library and la Caixa — [Barcelona Declaration 2025 in review](https://barcelona-declaration.org/news/20260109_barcelona_declaration_2025_in_review/) (search summary)
- **CNRS**
  - Unsubscribed from Scopus on 31 Dec 2023 — [CNRS](https://www.cnrs.fr/en/update/cnrs-has-unsubscribed-scopus-publications-database) (search summary)
  - Announcement of 1 Dec 2025: WoS access (Core Collection and JCR) ends 1 Jan 2026, saving €1.4M/yr for open-science initiatives. CNRS recommends OpenAlex for its wider coverage and better visibility of non-English journals, notes that WoS under-represented the humanities, social sciences, computer science and mathematics, and says it "is actively working to improve OpenAlex" — [CNRS: breaking free from the Web of Science](https://www.cnrs.fr/en/update/cnrs-breaking-free-web-science)
- **Sorbonne**
  - Discontinued WoS and Clarivate bibliometric tools. The date conflicts between sources: end of 2023 per SPARC, 2024 per the university — [Sorbonne](https://sorbonne-universite.fr/en/news/sorbonne-university-unsubscribes-web-science), [SPARC exit interview](https://sparcopen.org/our-work/exit-interviews/sorbonne-university/) (search summary)
  - Moved to OpenAlex — [OurResearch blog](https://blog.ourresearch.org/sorbonne-university-announces-switch-to-openalex/)
- **University of Jyväskylä (Finland):** WoS subscription ends 1 Jan 2026 for cost reasons, with Scopus and Dimensions suggested as alternatives — [JYU](https://www.jyu.fi/en/news/the-subscription-to-the-web-of-science-database-will-end-on-january-1-2026) (search summary)
- **CWTS Leiden Ranking Open Edition**
  - Launched in 2024, fully based on OpenAlex. The 2025 edition (29 Oct 2025) covers 2,831 universities in 120 countries (at least 1,500 OpenAlex publications in 2020–2023) and uses ROR for affiliation linking. The Traditional Edition still uses WoS — [Leiden Madtrics](https://www.leidenmadtrics.nl/articles/the-cwts-leiden-ranking-2025-more-open-more-inclusive-more-informative), [open.leidenranking.com](https://open.leidenranking.com/information/updates) (search summary)
  - The Open Edition applies cleaning steps, e.g. excluding non-English and national-journal works, to offset metadata gaps — [arXiv 2512.16434](https://arxiv.org/html/2512.16434v1)

### Inferences
- A replication of a WoS/Scopus-based method (such as Wilden et al. 2018) run on OpenAlex follows the same route as CWTS's own transition. Reporting the agreement between licensed and open results is itself a methodological contribution in line with the Barcelona commitments.
- The CWTS Open Edition's cleaning rules (core publications, language and national-journal filters) are a citable precedent for "core corpus" filters a tool should offer when it uses OpenAlex.

### Gaps
- The Leiden University news item "CWTS takes next step in open research information transition" (July 2026) could not be fetched (connection reset). Its content, for example whether the Traditional Edition or WoS use ends, is unknown.
- CNRS's Barcelona signatory status is unresolved: I expected CNRS among the signatories, but it was not on the fetched list. I found no exact official signatory count either.

## 6. Full text and citation contexts

### Takeaway
Open full text exists at scale in several sources, but each has redistribution limits on the texts themselves:
- OpenAlex: 60–70M+ OA PDFs with TEI XML, a paid download.
- Semantic Scholar s2orc_v2: 16M parsed papers, ODC-BY.
- PMC OA: on S3, licence-split.
- arXiv: on S3, no redistribution right.
- CORE.

Ready-made citation contexts are available mainly from the Semantic Scholar citations dataset (contexts, intents and influence for 2.4B citations) and from unarXive 2024 (arXiv). GROBID remains the reference PDF parser, but its accuracy on references varies strongly by discipline. Social-science and humanities and footnote-style PDFs are where LLM-based parsing helps.

### Cited Findings
- **OpenAlex**
  - Full-text PDFs and TEI XML for 60M OA works, downloadable through the API or CLI at $10 per 1,000 — [OpenAlex blog](https://blog.openalex.org/category/openalex)
  - More than 70M OA PDFs plus TEI XML via the paid PDF sync add-on (Nov 2026) — [OpenAlex pricing](https://help.openalex.org/access/pricing/)
  - OpenAlex already mines OA full text for CRediT roles and funding acknowledgements (about 15.7M works) — [OpenAlex blog](https://blog.openalex.org/category/uncategorized/)
- **Semantic Scholar**
  - s2orc_v2: 16M full texts with sentence, paragraph and bibliography annotations, ODC-BY.
  - citations: 2.4B records, each with "influence classification, intent classification, and citation context", ODC-BY.
  - — [S2 datasets release 2026-12-01](https://api.semanticscholar.org/datasets/v1/release/latest)
- **unarXive 2024** (LREC 2026): arXiv full texts 1991–2024 with 39.5M resolved citation links (51.2% resolution), resolved through LLM-based BibTeX extraction and OpenAlex matching. Includes dense and sparse retrieval indexes; code and data on GitHub — [unarXive LREC 2026 PDF](https://faerber-lab.github.io/assets/pdf/publications/unarXive_LREC2026.pdf), [ACL Anthology](https://aclanthology.org/2026.lrec-1.556/) (search summary)
- **PMC OA and arXiv:** bulk full text is on S3, licence-split for PMC; arXiv gives no redistribution rights under its default licence (section 3) — [PMC AWS](https://pmc.ncbi.nlm.nih.gov/tools/pmcaws), [arXiv bulk data](https://info.arxiv.org/help/bulk_data.html)
- **PDF parser accuracy**
  - Meuschke et al. (2023) benchmarked 10 open-source tools; GROBID was best for metadata and reference extraction, ahead of CERMINE and Science Parse — [arXiv 2303.09957](https://arxiv.org/abs/2303.09957), [gipplab/pdf-benchmark](https://github.com/gipplab/pdf-benchmark) (search summary)
  - Cioffi & Peroni (2022), 56 articles: GROBID's reference F1 ranged from about 0.28 to 0.85 depending on subject area — [arXiv 2205.14677](https://arxiv.org/pdf/2205.14677) (search summary)
  - GROBID's own documentation reports about 0.87 F1 (PMC set) and 0.90 (bioRxiv set) for reference extraction with its deep-learning citation model. The default CRF models are less accurate (self-reported) — [GROBID Readme](https://raw.githubusercontent.com/grobidOrg/grobid/master/Readme.md) (search summary)
  - Zhu, Colavizza & Romanello (13 Mar 2026): on social-science and humanities benchmarks (CEX, EXCITE, LinkedBooks), "extraction largely saturates beyond a moderate capability threshold"; parsing on noisy layouts remains the bottleneck; LoRA adaptation helps. They propose routing standard PDFs to GROBID and multilingual or footnote-heavy ones to task-adapted LLMs — [arXiv 2603.13651](https://arxiv.org/abs/2603.13651)
- **Legal side of mining full text:** CORE data is for "machine processing only" ([CORE terms](https://www.core.ac.uk/terms), search summary). The Elsevier TDM licence limits shared outputs to 200-character snippets ([Elsevier TDM licence](https://www.elsevier.com/about/policies-and-standards/text-and-data-mining/license), search summary). §60d and DSM Art. 3 cover mining but not public redistribution (section 4).

### Inferences
- **Citation-context or intent features** (e.g., weighting coupling by citation function) are best taken from Semantic Scholar's citations dataset, keyed by DOI or CorpusId. Coverage outside OA full text will be thin because contexts need parsed full text.
- **Full text for business and psychology corpora** is mostly closed. Expect OA full-text coverage well below abstract coverage, so a tool should treat full text as an optional enrichment track, not a core input.
- **A full-text track should store only derived features** (citation contexts as offsets plus short snippets, embeddings, extracted entities), never the redistributable text. That keeps outputs shareable under DSM Art. 3, §60d and publisher TDM terms.

### Gaps
- No 2024–2026 head-to-head F1 table for GROBID against newer parsers (Nougat, Marker, Docling, MinerU); the 2026 SSH paper's numbers were not in its abstract.
- No figure found for the share of OpenAlex works with OA full text available as TEI.
- Not checked: the licence of the unarXive 2024 data release.

## 7. Interoperability: exchange formats and persistent identifiers

### Takeaway
A tool should read and write:
- **For corpora:** RIS, BibTeX/BibLaTeX and CSL-JSON (all export formats of the Zotero Web API v3).
- **For networks:** VOSviewer JSON (one file holding nodes, links and visualisation config since VOSviewer 1.6.17) or the classic map and network file pair, plus GEXF, GraphML and Pajek for Gephi, Pajek and igraph users.
- **As persistent identifiers:** DOI, OpenAlex IDs (CC0), ORCID (CC0 annual file) and ROR (CC0).

### Cited Findings
- **VOSviewer**
  - One VOSviewer JSON file holds items, links and optional visualisation config (colour scheme, VOS algorithm parameters), replacing the map and network file pair; added in version 1.6.17 — [VOSviewer JSON file type](https://app.vosviewer.com/docs/file-types/json-file-type) (search summary)
  - VOSviewer can build networks from the Crossref, Europe PMC and OpenAlex APIs. Version 1.6.18 added Crossref queries by ROR ID — [VOSviewer features](https://www.vosviewer.com/features) (search summary)
  - The OpenAlex import has a 50k-record limit — [OpenAlex help: VOSviewer](https://help.openalex.org/hc/en-us/articles/27218772811543-How-do-I-import-OpenAlex-data-into-VOSviewer) (search summary)
  - The third-party `nx2vos` library writes networkx graphs to VOSviewer JSON but without visualisation config — [nx2vos](https://github.com/rafguns/nx2vos) (search summary)
- **Zotero Web API v3**
  - Export formats include `bibtex`, `biblatex`, `csljson` and `ris`, valid only for item requests. A `limit` is required for export formats; the native JSON default is the most complete (Zotero RDF is also lossy) — [Zotero Web API v3 basics](https://www.zotero.org/support/dev/web_api/v3/basics), [Zotero forums](https://forums.zotero.org/discussion/comment/488126) (search summary)
  - CSL JSON is a JSON format built for reference managers and citeproc-js — [Zotero data formats](https://www.zotero.org/support/dev/data_formats) (search summary)
- **Persistent identifiers**
  - OpenAlex data, including OpenAlex IDs, is CC0 — [OpenAlex authentication docs](https://help.openalex.org/api/authentication/)
  - The Leiden Ranking links universities to affiliations through ROR — [Leiden Madtrics](https://www.leidenmadtrics.nl/articles/the-cwts-leiden-ranking-2025-more-open-more-inclusive-more-informative) (search summary)
  - The ORCID Public Data File and the ROR dump are CC0 (section 3) — [ORCID](https://info.orcid.org/documentation/features/annual-data-files), [Zenodo ROR](https://zenodo.org/records/17178491)
  - OpenCitations Meta aligns its identifiers with OpenAlex IDs — [OpenCitations downloads](https://download.opencitations.net/)

### Inferences
- **The canonical Paper schema should carry a typed identifier map** (doi, openalex, s2 corpusId, pmid, pmcid, arxiv, eid/ut for licensed sources) rather than a single uid, and references should be stored as IDs when resolved and raw strings otherwise. That makes the open/licensed crosswalk and deduplication across sources explicit.
- **Network export:** VOSviewer JSON is the highest-value output because Wilden-style coupling maps are usually drawn in VOSviewer. GEXF and GraphML cover Gephi, the tool used by Wilden et al. That GEXF and GraphML writers come with networkx is my knowledge of the library, not a web-sourced claim.
- **Zotero-based corpus input** (CSL-JSON or native JSON through the API) would let users bring hand-curated corpora without licensed exports.

### Gaps
- I did not fetch the official RIS, BibTeX, GEXF, GraphML or Pajek specifications, or the official Zotero rate limits, in this session.

## 8. Recommendations: sources for (a) reproducible corpora, (b) citation networks, (c) abstracts and full text, (d) embeddings, and pitfalls to guard against

### Takeaway
- **(a) Reproducible corpora:** build on OpenAlex (CC0, snapshot plus API), freezing the retrieved JSON.
- **(b) Citation networks:** OpenAlex `referenced_works` plus the new raw reference lists, cross-checked against OpenCitations and Crossref.
- **(c) Text mining:** OpenAlex inverted-index abstracts filled in from Semantic Scholar abstracts (ODC-BY) and Crossref, with OA full text as an optional track from s2orc_v2, PMC OA or OpenAlex TEI.
- **(d) Embeddings:** SPECTER2, computed locally or taken from the S2 embeddings dataset (Apache 2.0).

Keep Scopus/WoS adapters as optional "licensed validation" inputs. The main pitfalls to design against are duplicates and version splits, references missing from records, document-type and language errors, author splits, abstract gaps from closed publishers, and silent upstream data changes.

### Cited Findings (evidence behind the recommendations)
- **(a)** OpenAlex is CC0 with a free quarterly snapshot ([pricing](https://help.openalex.org/access/pricing/)). It has the largest record count (243M vs 71.2M WoS and 65.6M Scopus; search summary of [arXiv 2601.21908](https://arxiv.org/pdf/2601.21908v1)). Large public bodies are switching to it ([CNRS](https://www.cnrs.fr/en/update/cnrs-breaking-free-web-science), [Leiden Open Edition](https://www.leidenmadtrics.nl/articles/the-cwts-leiden-ranking-2025-more-open-more-inclusive-more-informative)).
- **(b)** OpenAlex links 84% of references to works in OpenAlex after the Nov 2026 matcher, and exposes raw strings for unmatched references ([OpenAlex blog](https://blog.openalex.org/)). Before the matcher, its reference coverage was comparable to WoS and Scopus on shared records ([Culbert et al.](https://arxiv.org/abs/2401.16359)). OpenCitations offers 2.56B open citations as an independent check ([OpenCitations](https://download.opencitations.net/)).
- **(c)** About 40% of OpenAlex records lack abstracts, and publishers have had closed-access abstracts removed ([arXiv 2512.16434](https://arxiv.org/html/2512.16434v1), [Kramer 2024](https://bmkramer.github.io/SesameOpenScience_site/thought/202411_open_abstracts)). S2 has 100M abstracts under ODC-BY, but API data sharing is restricted ([S2 release](https://api.semanticscholar.org/datasets/v1/release/latest), [S2 licence](https://api.semanticscholar.org/license)).
- **(d)** SPECTER2 embeddings exist for 120M papers under Apache 2.0 ([S2 release](https://api.semanticscholar.org/datasets/v1/release/latest)). OpenAlex semantic search is beta and "not recommended for sensitive production workflows" ([OpenAlex blog](https://blog.openalex.org/category/openalex)).
- **Pitfall evidence:**
  - Duplicates: 17.3M merged in Nov 2026, with matcher recall of 92.2%, so residual duplicates remain ([OpenAlex blog](https://blog.openalex.org/)).
  - Version splits: a PubMed record and a Nature record of the same article had 66,550 and 3,729 citations.
  - Document types: more than 300k type errors.
  - Language: English over-estimated.
  - Author splits: e.g. Goldin across 3 profiles.
  - Affiliations: more than 60% of records incomplete.
  - Clandestine references: at least 9% in the sampled journals.
  - — [arXiv 2512.16434](https://arxiv.org/html/2512.16434v1)
  - Upstream changes: 23% of Unpaywall works changed in one migration ([OpenAlex blog](https://blog.openalex.org/major-update-to-unpaywall-database), search summary); +444M citations in one day ([OpenAlex blog](https://blog.openalex.org/)).
  - Breaking API changes: relationship fields removed 7 Dec 2026 ([OpenAlex blog](https://blog.openalex.org/)); rate limits cut from 100/s to 10–50/s on 27 Jun 2026 ([OpenAlex auth docs](https://help.openalex.org/api/authentication/)); Crossref limits tightened 1 Dec 2025 ([Crossref](https://crossref.org/blog/announcing-changes-to-rest-api-rate-limits/)).

### Inferences
**Recommended source roles**
| Need | Primary | Secondary / validation | Avoid relying on |
|---|---|---|---|
| (a) Reproducible corpus | OpenAlex (API with key; quarterly CC0 snapshot as canonical rebuild) | Crossref (DOI metadata, retractions) | Scopus/WoS as the only input (not redistributable) |
| (b) Citation network | OpenAlex `referenced_works` + `/references` raw strings | OpenCitations Index (CC0, DOI-to-DOI); S2 citations | Raw reference strings alone (parsing error) |
| (c) Abstracts | OpenAlex inverted index → local reconstruction | S2 abstracts (ODC-BY, run-time fetch); Crossref abstracts | Publishing reconstructed abstract text |
| (c) Full text | S2 s2orc_v2; PMC OA (S3); OpenAlex TEI (paid); arXiv (S3, link-back) | CORE (machine processing only) | Redistributing texts |
| (c) Citation contexts and intents | S2 citations dataset | unarXive 2024 (arXiv only); GROBID or LLM parsing of OA PDFs | — |
| (d) Embeddings | SPECTER2 computed locally (reproducible, licence-clean) | S2 embeddings-specter_v2 (Apache 2.0) | OpenAlex semantic search (beta, unversioned) |

**Design guardrails for the tool**
1. **Freeze inputs.** Store the raw JSON or JSONL returned by each open-data adapter as the corpus file so it enters the run_id digest. Record the source, release or snapshot date, API version and query, so "the same query" is never assumed to return the same data.
2. **Use an ID-first schema.** Add a typed identifier map and resolved-or-raw reference objects to `Paper`. Deduplicate on DOI, then OpenAlex ID, then a normalised title/year/first-author key, and log merges.
3. **Add core-corpus filters** modelled on the CWTS Open Edition: document type in {article, review}, the exclusion of paratext and xpac (`corpus=all` off by default), and language checks. Report what each filter removes.
4. **Report coverage.** Per run, report the share of papers with an abstract, with references, with resolved references, and with an ORCID or ROR. Wilden-style comparisons are only meaningful when coverage is reported.
5. **Run licensed and open data in parallel.** Keep the Scopus and WoS adapters. For the two existing studies, rebuild each corpus from its DOI list through OpenAlex and report the overlap and the agreement of clusters and topics (e.g., ARI between Leiden partitions). This is the Wilden replication's natural reproducibility appendix.
6. **Handle licences in the tool.** Tag every field with its source licence (CC0, ODC-BY, Apache 2.0, licensed) and refuse to write licensed or non-redistributable fields (Scopus data, reconstructed abstracts, S2 API data, full text) to shareable export bundles.
7. **Watch language and discipline coverage.** OpenAlex gives better non-English and social-science coverage than WoS (per [CNRS](https://www.cnrs.fr/en/update/cnrs-breaking-free-web-science)), but language labels are noisy. Run language detection on abstracts instead of trusting the metadata field.

### Gaps
- None of the comparison studies found specifically covers management or psychology (flow theory) or the citing-paper sets around March (1991) or Csikszentmihalyi (1975). Field-specific coverage and reference completeness for such a corpus must be measured empirically, e.g. by rebuilding the 1,925-paper flow corpus from its DOIs.
- No documented cost or rate limit for OpenAlex's `/references` endpoint, and no stated guarantee that the quarterly snapshots are archived long-term.
