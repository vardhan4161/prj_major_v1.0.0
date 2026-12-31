# LexIndia AI contract review

[Statute coverage, sample questions and source editions](STATUTES.md)

## Run from the repository root

Use Python 3.12 and Node 24. The local route needs no provider account or private index.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn api.main:app --host 127.0.0.1 --port 8001
```

In a second terminal run `cd frontend && npm ci && npm run dev`. Open http://localhost:5173. Vite forwards /api to port 8001. For a different development server use VITE_API_BASE including /api.

The local search engine combines BM25 with FAISS over TF-IDF vectors using reciprocal rank fusion. To enable semantic search, download [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and set LEXINDIA_ENCODER to its local directory before starting the server. Example after installing the requirements:

```sh
hf download sentence-transformers/all-MiniLM-L6-v2 --local-dir .venv/minilm --include '*.json' 'vocab.txt' 'model.safetensors'
export LEXINDIA_ENCODER="$PWD/.venv/minilm"
```

The encoder loads local files only. Neither model weights nor a provider key are committed. The dashboard defaults to local Qwen3 through Ollama. Retrieval only skips inference. Selecting Configured cloud provider sends the question or individual clauses and retrieved passages to the provider configured in config/app.yaml. Verify current billing and data terms first. For contracts the provider can suggest verbatim research excerpts. The system accepts only source IDs and exact excerpts from the supplied set. Provider errors and empty results do not establish compliance.

Use synthetic files in this single-user development app. The API has no user authentication. Analysis state remains in process memory, and reports persist under outputs/legal_reports. Keep it bound to localhost. Text PDF, UTF-8 TXT, and DOCX paragraphs and tables are supported. Install Tesseract with English language data for image-only PDF pages. Review OCR, especially numbers, before analysis. Mixed image and text pages, headers, footnotes, nested tables, cross-references and unconventional numbering may require manual corrections. PDF page numbers come from extracted page separators. TXT and DOCX offsets are character positions in extracted text. File limit 8 MB, 150 PDF pages, 250,000 characters, 500 clause headings. Oversized inputs fail explicitly.

## Demonstration

1. Select contract review and the sample agreement. The form automatically suggests parties, agreement type, governing jurisdiction and labelled dates from pasted text, extracted uploads or the sample. Review the suggestions and correct or supply missing details before confirming. All 11 main clauses enter the report. Subclauses and exceptions stay with their headings.
2. Choose the expiry and payment example. Review the suggested parties, select India and ordinary agreement, and confirm 7 January 1997 as the agreement date. Run again with 8 January 1997. The old text and the new paragraph (b) lead to different review prompts.
3. Clear the agreement date. The result asks for clarification. Record invoice receipt on 1 January 2025 and payment on 16 February 2025. The 45-day example gives a 15 February deadline using calendar days after receipt. A late date alone cannot establish breach.
4. Open a candidate provision or follow the cited source. Check the full wording and exceptions before drawing any conclusion. Compare the PDF and TXT reports. The TXT is the authoritative export for characters unsupported by standard PDF fonts.

## Slide coverage and limits

| PRC-3 | Implementation |
|---|---|
| 4–16 | Clause-level legal research with a dated Section 28 register. The Korean bar exam paper motivates iterative search. Its accuracy figures do not describe this application. |
| 18–22 | api/main.py and review.py support extraction, editable facts, obligations, timing, possible conflicts and referrals. A reviewer must verify jurisdiction, confirm dates and assess exceptions. Party and obligation extraction use patterns. One receipt/payment pair applies to one invoice. |
| 23–26 | library.py builds a local index on demand. The local agent uses rule-based follow-up searches. The optional provider QA path uses the existing orchestrator or standard retrieval. Existing external indexes take precedence in LegalTools when installed. Contract review uses the bundled collection. |
| 28–31 | scripts/evaluate_temporal.py runs paired cases and writes CSV. Further work requires independent legal labels, a holdout set and expanded coverage. |

The included register only covers Indian Contract Act section 28. The historical passages are excerpts. They do not encode every territorial, transitional or statutory exception. The last period has an open end in this snapshot. Check for later changes. Other topics such as damages, trade restrictions, performance, indemnity and consent return questions and candidate passages. The software cannot certify compliance or replace counsel. It does not include complete labour legislation, state amendments, all judgments, or an independently validated model for legal entailment.

## Reproduce checks

```sh
PYTHONPATH=src:. python -m pytest tests -q
python scripts/evaluate_temporal.py --output outputs/temporal.csv
cd frontend && npm run build && npm run lint
```

Compare data/legal/pilot.csv with your rerun. The ten inputs in data/legal/evaluation.json are developer-labeled synthetic fixtures. The baseline selects the newest version. The dated variant checks an inclusive start and exclusive end. All other review rules are shared.

| Developer fixture measure | Latest only | Dated |
|---|---:|---:|
| Correct version among known dates | 3/7 | 7/7 |
| Source text, version and status match among citations | 3/10 | 7/7 |
| Flags where review was expected | 3/6 | 0/6 |
| Withheld flags among expected flags | 1/4 | 0/4 |

The source match checks text against the local snapshot and labels. These are functional checks, not independent assessments of legal correctness. Missing dates and complex exceptions require review. The dated method omits three citations when dates are missing. Compare denominators before interpreting ratios. For a new evaluation, supply --cases with a JSON array in the fixture format. Use one target restriction per case. Obtain adjudicated labels independently and separate test contracts from development examples.

## Source and dependency register

The statutory snapshots contain selected public legislative text from [the Indian Contract Act](https://indiankanoon.org/doc/171398/) and [the Constitution](https://indiankanoon.org/doc/237570/), with per-provision links and whitespace normalization. Check the official Gazette and [India Code](https://www.indiacode.nic.in/) before legal use. The consolidated section 28 text supplies the amended passage. Earlier wording and amendment chronology come from Union of India v. IndusInd Bank Ltd., [2016] 11 SCR 700, especially the comparison of texts and the concluding discussion of the bank guarantee exception.

The judgment comes from the [Indian Supreme Court Judgments project](https://github.com/vanga/indian-supreme-court-judgments), maintained by Vanga and contributors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [English PDF](https://indian-supreme-court-judgments.s3.ap-south-1.amazonaws.com/data/pdf/year=2016/english/2016_11_700_722_EN.pdf). PDF text extraction, line break normalization and indexing may retain OCR errors. Consult the PDF for quotations.

| Role | Upstream packages and licenses |
|---|---|
| Extraction | [pypdf](https://github.com/py-pdf/pypdf) BSD-3-Clause, [python-docx](https://github.com/python-openxml/python-docx) MIT, [pypdfium2](https://github.com/pypdfium2-team/pypdfium2) BSD/Apache with PDFium notices, [Tesseract](https://github.com/tesseract-ocr/tesseract) Apache-2.0 |
| Date parsing | [dateutil](https://github.com/dateutil/dateutil) BSD-3-Clause in the tested distribution. The agreement selection, period checks and payment logic are project code. |
| Retrieval | [rank_bm25](https://github.com/dorianbrown/rank_bm25) Apache-2.0, [FAISS](https://github.com/facebookresearch/faiss) MIT, [Sentence Transformers](https://github.com/huggingface/sentence-transformers) Apache-2.0, [scikit-learn](https://github.com/scikit-learn/scikit-learn) BSD-3-Clause |
| API, UI and reports | [FastAPI](https://github.com/fastapi/fastapi) MIT, [React](https://github.com/facebook/react) MIT, [ReportLab](https://github.com/MrBitBucket/reportlab-mirror) BSD |
| Evaluation | [pytest](https://github.com/pytest-dev/pytest) MIT. The paired evaluator and benchmark are project code. |

These are library integrations and data sources. The project does not vendor third-party application code. The test updates remove a global mock that masked real search, refresh obsolete model allowlist examples, activate previously skipped retrieval cases and use provision IDs present in the bundled text.

## Windows restart

From the checked-out project root with requirements already installed in .venv, stop the existing Vite and API processes with Ctrl+C. Run `run-local.cmd` in Command Prompt. It starts the API in UTF-8 mode and waits for its health endpoint before opening Vite. Use `run-local.cmd semantic` to download MiniLM from Hugging Face and enable local embeddings. The first general search builds the index in memory and can take several minutes on CPU. The sample topics and exact citations work without that model.
