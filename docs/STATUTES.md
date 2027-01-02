# Looking up Indian law

Use the law picker or enter a citation in the question box. Try `IPC 302 r/w 34`, `IPC 300 Exception 1`, `IPC 498A`, or `Article 19(1)(a)`. Sections belong to Acts. Article numbers here refer to the Constitution. Specify the Act for overlapping numbers such as Section 73.

The API exposes `GET /api/laws/IPC`, `GET /api/laws/COI` and `GET /api/lookup?q=Article%2019(1)(a)`. Use the catalog for supported labels. Exact lookup reads stored passages without semantic ranking. Check the parent provision for context when a label occurs more than once. A missing label can mean the source lacks machine-readable structure. Consult the linked source before concluding a clause is absent.

## Coverage and limits

- The historical IPC index has 575 identifiers spanning 1–511 plus lettered sections and includes repeal and omission markers. The BNS came into force on 1 July 2024 subject to commencement exceptions and savings. This collection does not resolve applicable dates, state amendments, judicial validity or BNS equivalents. Some IPC wording is from older versions.
- The Constitution index has 506 article entries spanning 1–395 plus lettered articles and includes omitted entries. It follows the May 2024 edition, excluding historical Article 35A, schedules and appendices.
- The catalog supports 532 IPC and 1,643 constitutional pinpoint labels. Unnumbered paragraphs and illustrations may only be accessible through the parent. Text extraction normalizes spacing and removes editorial material. Check the original for formatting, amendment notes and legal reliance.

## Rebuilding the snapshots

Run `python scripts/build_law_catalog.py SNAPSHOT_DIR` from the repository root with lxml installed. The generator expects these local files. Upstream editions can change, so review the resulting diff.

- [Indian Kanoon IPC](https://indiankanoon.org/doc/1569253/) as `ipc` (HTML).
- [civictech-India IPC](https://raw.githubusercontent.com/civictech-India/Indian-Law-Penal-Code-Json/master/ipc.json) as `ipc6`. Cross-checks numbers and supplies missing entries including 333, which the HTML misnumbers as a second 334.
- [Indian Kanoon Constitution](https://indiankanoon.org/doc/237570/) as `doc237570` (HTML) for structural hints.
- [Government of India Constitution](https://cdnbbsr.s3waas.gov.in/s380537a945c7aaa788ccfcdf1b99b5d8f/uploads/2024/07/20240716890312078.pdf) converted with `pdftotext -layout constitution.pdf cot`.

Run `python -m pytest tests/test_statutes.py` with the project installed. This checks number coverage, retrieval of every stored identifier and indexed label, selected known passages and error handling. It cannot independently certify every transcription or detect every missing subclause.

## Expanded central Acts

The picker lists 2,376 entries across ten instruments. The counts include lettered provisions and repeal markers. They do not measure the number of enforceable sections.

| Input prefix | Act | Entries | Example |
|---|---|---:|---|
| MVA | Motor Vehicles Act 1988 | 257 | MVA 4(1) |
| BNS | Bharatiya Nyaya Sanhita 2023 | 358 | BNS 303(2) |
| ITA | Information Technology Act 2000 | 125 | IT Act 66C |
| CPA | Consumer Protection Act 2019 | 107 | CPA 2(5)(ii) |
| HMA | Hindu Marriage Act 1955 | 37 | HMA 5(iii) |
| POCSO | Protection of Children from Sexual Offences Act 2012 | 47 | POCSO 2(1)(d) |
| REG | Registration Act 1908 | 96 | REG 17(1)(b) |
| ICA | Indian Contract Act 1872 | 268 | ICA 11 |

Use an explicit Act for numbered questions. A bare section number still uses the original IPC and Contract Act lookup. For criminal matters, specify the incident date and the Act. Some undated theft scenarios retain the historical IPC demonstration. Use BNS explicitly for a BNS lookup. Check commencement, territorial amendments, exceptions and court decisions. The local collection does not include every rule or schedule. Source extraction can split words, retain footnotes or misidentify nested labels. Use the full section and confirm against [India Code](https://www.indiacode.nic.in/) before relying on a passage.

### Sources and reuse

The additional catalogs adapt [Indian Legal: Central Acts Corpus](https://huggingface.co/datasets/GSMS-B/indian-legal-central-acts-corpus/tree/b0c93d5853ab11d4370a57a66d4697388a2d4475/data/acts) by Ganasyam Mani Sankar Bugatha (GSMS-B), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [dataset card](https://huggingface.co/datasets/GSMS-B/indian-legal-central-acts-corpus) for underlying India Code and other source credits. The snapshots retain section numbers, titles and bodies, normalize spacing, and add omission flags. To rebuild, download the eight original JSON files listed in scripts/import_acts.py to one folder and run `python scripts/import_acts.py FOLDER`. The existing 98 ICA records retain their original sources and IDs. The app infers clause offsets at load time.

### Try it locally

Select **Try a sample question** and **Start Analysis**. [Examples and expected provisions](../frontend/src/examples.json) are tested through the API by tests/test_extended_acts.py. The age examples distinguish meeting a minimum age from holding a licence. The private-car rule does not decide transport eligibility.

Topic rules identify selected everyday scenarios. Agentic mode looks up related provisions separately. Local checks match quoted text and URLs to stored records. They do not validate legal conclusions. Explanations for the selected topics are written in advance. With provider opt-in, the model can select an additional excerpt for those topics. Only verbatim selections pass. Other provider questions can follow the existing generation pipeline. Exact references and topic rules precede general search. MiniLM is optional for open-ended retrieval. No external API key is required for the menu examples.

## Fundamental rights overview

Try “Explain the fundamental rights guaranteed under the Indian Constitution with relevant articles and real-life examples.” The [sample PDF](rights-example.pdf) was generated locally. Broad questions use a curated six-category overview, 19 linked provisions and one example per category. A query naming a specific article retains the existing citation route.

With the provider enabled, the overview requests six short hypothetical examples grounded in the selected article texts. The app checks each returned quotation against the article and checks the group assignment and response structure. Missing groups, a reported token cutoff, a provider failure or a failed check retain the local examples. The status records which path supplied the answer. Neither a quote match nor the count of 19 local extracts establishes legal correctness of a summary or example. This count and the general answer generator's claim verification score measure different things.

For general generated answers, set `LLM__MAX_TOKENS=4096` in the local .env file and restart to change the output budget. Provider limits still apply. When the provider signals a length cutoff, the question pipeline withholds the partial general answer. Try a narrower question or a larger supported budget. Generation metadata depends on what the provider reports.

### Child and Adolescent Labour (Prohibition and Regulation) Act, 1986

The CAL catalog contains 29 section records from [GSMS-B's central acts corpus](https://huggingface.co/datasets/GSMS-B/indian-legal-central-acts-corpus/blob/b0c93d5853ab11d4370a57a66d4697388a2d4475/data/acts/1986-61_child_and_adolescent_labour_prohibition_and_regulation_act.json) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Whitespace is normalized and section labels and lookup offsets are added. Rebuild with `python scripts/import_acts.py PATH_TO_ACTS CAL`. Check the current Schedule, rules and amendments separately. Try `CAL 3(2)(a)` and `CAL 3A`.

### Contract research snapshots

The Transfer of Property Act (TPA, 148 records), Indian Partnership Act (IPA, 74), Arbitration and Conciliation Act (ACA, 106) and Code on Wages (COW, 69) come from [GSMS-B, Indian Legal Central Acts Corpus](https://huggingface.co/datasets/GSMS-B/indian-legal-central-acts-corpus/tree/b0c93d5853ab11d4370a57a66d4697388a2d4475/data/acts) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The importer normalizes whitespace and section identifiers including 43-I, extracts headings and adds lookup metadata. Each source URL is stored in its catalog. With the pinned files in one folder, run `python scripts/import_acts.py PATH_TO_ACTS TPA IPA ACA COW`. These snapshots supply research leads. Check commencement, amendments, state legislation and transaction dates independently.
