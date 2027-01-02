# Finding the right provision in Indian contract research
## A development study of guided retrieval and dated statutory selection in LexIndia
### Abstract
A legal search system can find a relevant statute while missing a necessary provision or applying a later amendment. We studied these errors separately. On 24 developer-authored questions, a rule-guided search recovered 83.3% of labelled provisions within three results, compared with 52.1% for a single search. The guided method averaged 2.46 searches per question. On seven dated examples concerning section 28 of the Indian Contract Act, a version register selected the expected text in all seven cases. Always selecting the latest version succeeded in three. These results describe a small development set used to refine retrieval. Answer quality and generalization remain open questions.
### 1. Research questions
Retrieval-augmented generation supplies source passages to a language model [1]. In legal research, a reader also needs to see why a passage was selected and whether it applied at the relevant time. We ask whether targeted statutory lookups improve early retrieval and whether a date register reduces unsupported warnings when facts are incomplete.
### 2. Corpus and design
The local catalogs contain 2,802 records across 15 collections, including historical and omitted entries. Four newly indexed snapshots [3] contribute 397 records on property transfers, partnerships, arbitration and wages. The catalog count measures indexed records. It gives no assurance of current legal coverage.
Both retrieval conditions share direct statutory and topic lookups. For general search the recorded configuration combines BM25 and TF-IDF similarity indexed with FAISS. Reciprocal rank fusion [2] adds 1/(60 + rank) across the two lists, starting at rank one.
The guided condition detects up to three issues using ten routing rules. It checks whether the first search supplied complete provisions, looks up missing or partial texts, and retains initial results from the targeted statute if space remains. The trace records each follow-up reason. This experiment isolates retrieval before model generation and answer formatting.

# How much did follow-up search help?
### 3. Paired evaluation
We wrote six questions each for employment, rental, partnership and service agreements. Each question has one or more target section identifiers. Precision divides matched targets by three, counting empty slots as misses. Recall divides matched targets by labelled targets. Reciprocal rank scores the first match within three results and gives zero for no match. All metrics are means over questions.
| Search method | P@3 | Recall@3 | MRR@3 | Calls |
| --- | --- | --- | --- | --- |
| Single search | 0.181 | 0.521 | 0.493 | 1.00 |
| Guided, first pass | 0.278 | 0.750 | 0.688 | 2.46 |
| Guided, revised | 0.306 | 0.833 | 0.715 | 2.46 |
Relative to a single search, revised recall rose on eight questions and tied on sixteen. The additional 1.46 searches per question measure work at the retrieval layer. They do not measure inference latency. Sparse labels may penalize useful alternative provisions.
### 4. Failure analysis
The first pass displaced relevant partnership results when a rule supplied two different sections. Keeping same-statute candidates in spare slots restored two targets. This change used the evaluation questions, so the revised score is optimistic. The first-pass rankings are archived for comparison.
Three questions still missed every target. A delayed paycheck query missed the Code on Wages section 17. An occupier asking about inspection missed Transfer of Property Act section 108. Firm members asking about management missed Partnership Act section 12. These formulations lack familiar routing terms. Independent reviewers should also examine whether each target actually resolves the question, especially which party has inspection rights.
### 5. Version selection
Ten synthetic scenarios exercise the section 28 register [4], including amendment boundaries, guarantees and missing facts. Seven have a known version. In six the expected disposition is review, including some with known dates. These denominators overlap. Selecting the latest text gave 3/7 correct versions and 3/6 unsupported conflict warnings. The dated policy gave 7/7 and 0/6 respectively. These cases test register logic for a single provision.

# From retrieved text to review decisions
### 6. Application safeguards
Contract review identifies one likely profile and searches for expected topics. It compares employee and employer notice separately, converts weeks into days and flags differing monthly amounts or invoice deadlines. Each potential conflict identifies the clauses and values. Exceptions, amendments and different payment periods can explain discrepancies. A missing keyword cannot establish that a term is legally required or absent.
The citation browser suggests 266 links covering 265 historical IPC records. Links come from topic rules or unique normalized headings. Similar headings can hide changes in definitions, defences and penalties. The reviewer must compare both texts and establish the incident date.
The local explanation screen checks numbers, citation headings, selected quotations and age comparisons. A sentence can repeat a correct number while reversing a legal condition. Source matching cannot establish that an answer follows from the evidence. No accuracy estimate for these checks was obtained.
### 7. Validation before submission
Freeze the code and collect independently written questions and redacted agreements. Split by agreement and drafting source. Ask two qualified reviewers to label relevant provisions, applicable versions and conflicts before seeing results. Resolve disagreements and retain the original annotations. Include unanswerable questions and state-specific exceptions.
For the pilot, the optional runner creates 72 responses across standalone Qwen, standard retrieval and guided retrieval. Reviewers should independently score correctness, evidentiary support and citation accuracy as binary outcomes with written reasons. Count timeouts and incomplete responses as failures and report them separately. Keep the answer key hidden until ratings are locked. Report agreement, paired uncertainty intervals, latency and hardware. Live model ratings are pending.
### References and materials
[1] Lewis et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS, 2020. arXiv 2005.11401.
[2] Cormack, Clarke and Buettcher. Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. SIGIR, 2009. DOI 10.1145/1571941.1572114.
[3] GSMS-B. Indian Legal Central Acts Corpus. CC BY 4.0. Pinned sources and transformations appear in docs/STATUTES.md.
[4] Indian Contract Act, 1872, section 28. Local register and synthetic scenarios in data/legal. See research/temporal.csv for decisions and version identifiers.
