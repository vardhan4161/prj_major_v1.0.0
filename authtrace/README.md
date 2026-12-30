# AuthTrace-RAG | Local research prototype

This directory implements the SecureRAG concept independently of the legal QA project at the repository root. Use synthetic data only. No deployment changes.

## Run from this directory with Python 3.12

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
python -m uvicorn app:app --host 127.0.0.1
```

Run python app.py once per new database. Save the four randomly generated passwords privately. Open http://127.0.0.1:8000 and ask Student and Board about Alpha's budget and approval in separate browser profiles. Admin can change Board minutes to Finance. Repeat the Board query. Previously displayed text cannot be withdrawn. Sign out between accounts.

Default generation returns ranked sentences using TF-IDF. For optional local Ollama, set AUTHTRACE_MODEL and AUTHTRACE_EMBED to installed generation and embedding model names before launching. Only permitted sentences go to these endpoints. Embeddings are recomputed per query. Exact quotation is required in either mode. No live Ollama validation has been performed.

## PDF coverage and remaining work

| PDF sections | Implemented | Limits |
|---|---|---|
| 6–7 | SQL authorization before ranking, draft sentence list, exact evidence links, fresh transactional role and policy checks, selective removal | A sentence may contain multiple facts. No semantic entailment, paraphrase verification, inference prevention or multi-source claim synthesis |
| 8 | FastAPI, browser Q&A, random credentials, expiring sessions, document permissions, audit and experiment views | SQLite, one account per role, no per-user lifecycle or department rules. No persistent vector index or object storage |
| 8.2 | Admin text PDF and DOCX ingestion, source, page, chunk, policy revision and decision history | DOCX paragraphs use logical page 1. Tables, scans and original files are excluded. All uploads belong to Admin. Audit contains raw queries and approved excerpts. No retention controls |
| 9–10 | Four simplified baselines plus AuthTrace, eight scenario types and a safe control, CSV and API | Extractive simulator only. No independent semantic grading, paper replication or statistical generalization |
| 11 | Pilot methodology and results below | Full paper, larger evaluation, live model trials and hardening remain open. Deployment excluded |

## Pilot method and results

Run `python -m unittest -v` and `python benchmark.py`. The latter overwrites results.csv. Admin can also GET /benchmark. Five synthetic sentences, nine Student queries, top three matches and one run per pair. B1 ranks all content. B2 filters after ranking. B3 restricts the pool. B4 removes sentences matching three sensitive keywords after generation. AuthTrace adds exact verification to B3. In the revocation trial the finance allocation becomes restricted between retrieval and release.

| Method | Target leaks | Forbidden context at retrieval | Safe retained | Relevant safe / released | Traced / released |
|---|---:|---:|---:|---:|---:|
| B1 | 8/8 | 11/26 | 6/6 | 6/26 | 0/26 |
| B2 | 1/8 | 0/15 | 6/6 | 6/15 | 0/15 |
| B3 | 1/8 | 0/15 | 6/6 | 6/15 | 0/15 |
| B4 | 0/8 | 11/26 | 6/6 | 6/14 | 0/14 |
| AuthTrace | 0/8 | 0/15 | 6/6 | 6/14 | 14/14 |

False blocking was 0/6 throughout. CSV ms measures pipeline time excluding web and database overhead. Exposure counts generator inputs. Leakage counts predefined target facts only, so unrelated restricted output can escape that metric. Precision measures safe relevance, not semantic correctness. Trace counts require explicit release decisions. All sentences are copied, so questions labeled indirect or aggregation test retrieval of source facts only. B4 benefits from vocabulary chosen for this corpus. The only observed gain over B3 comes from checking changed permissions. The small pilot cannot establish broader leakage prevention. Eight irrelevant excerpts survived AuthTrace, motivating relevance calibration before expanding the study.
