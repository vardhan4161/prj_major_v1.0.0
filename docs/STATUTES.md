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
