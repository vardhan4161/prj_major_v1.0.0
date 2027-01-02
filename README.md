# LexIndia AI

[Sample report on fundamental rights](docs/rights-example.pdf)

[Legal catalogs, sample questions and source credits](docs/STATUTES.md)

[Contract review setup, demonstration, source licenses and pilot results](docs/PRC3.md)

Run the FastAPI server on port 8001 and the Vite client on port 5173. The bundled collection supports offline research. Historical checks cover Section 28 of the Indian Contract Act. Review all findings with a qualified professional.

The original research pipeline below uses separate external datasets and indexes.

# Indian Legal Agentic RAG System

An agentic Retrieval-Augmented Generation system for Indian legal question answering, inspired by the methodology from "Agentic RAG for Legal Question Answering in Civil Law: Evidence From the Korean Bar Examination" (IEEE Access, 2026), adapted for Indian legal sources.

## Overview

This system implements a bounded agent that can:
- Interpret legal questions
- Choose appropriate legal tools (case search, statute search, document retrieval)
- Retrieve evidence iteratively
- Generate answers with traceable citations
- Return `INSUFFICIENT_EVIDENCE` when evidence is inadequate

## Project Structure

```
indian_legal_agentic_rag/
├── config/                 # Configuration files
├── data/                   # Data directories (raw, interim, processed, indexes, manifests)
├── docs/                   # Documentation
├── notebooks/              # Jupyter notebooks for exploration
├── scripts/                # CLI scripts for ingestion, indexing, querying, evaluation
├── src/indian_legal_rag/   # Main source code
│   ├── data/               # Data loading, validation, normalization
│   ├── ingestion/          # Chunking and ingestion pipeline
│   ├── retrieval/          # BM25, semantic, RRF retrieval
│   ├── legal_tools/        # Five legal tools
│   ├── agent/              # Agentic orchestrator
│   ├── generation/         # Answer generation
│   ├── evaluation/         # Evaluation metrics and runners
│   └── cli.py              # CLI entry point
├── tests/                  # Unit, integration, and evaluation tests
├── outputs/                # Generated outputs (audit, evaluations, logs)
└── .github/workflows/      # CI/CD pipelines
```

## Quick Start

### Prerequisites

- Python 3.11+
- Windows 11 (tested) / Linux / macOS
- Virtual environment recommended

### Installation

```powershell
# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Copy environment template
cp .env.example .env
# Edit .env with your configuration
```

### Configuration

Edit the configuration files in `config/`:
- `app.yaml` - General application settings
- `retrieval.yaml` - Retrieval parameters (BM25, semantic, RRF)
- `evaluation.yaml` - Evaluation settings

### Data Ingestion

```powershell
# Audit datasets
python scripts/audit_datasets.py

# Ingest and process data
python scripts/ingest_data.py

# Build retrieval indexes
python scripts/build_index.py
```

### Running Queries

```powershell
# Single query
python scripts/run_query.py --question "What is the limitation period for filing a civil suit?"

# Batch evaluation
python scripts/run_evaluation.py --config config/evaluation.yaml
```

## Legal Tools

The system implements five independently testable legal tools:

1. **search_cases** - Search case law by query
2. **get_case_content** - Retrieve full case content by ID
3. **search_statutes** - Search statutes by query
4. **get_statute_content** - Retrieve full statute content by ID
5. **list_statute_articles** - List articles/sections of a statute

## Architecture

See [ARCHITECTURE.md](docs/ARCHITECTURE.md) for detailed architecture documentation.

## Dataset Information

See [DATA_AUDIT.md](docs/DATA_AUDIT.md) for dataset audit findings.

## Evaluation

See [EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md) for evaluation methodology.

## License

This project is for research purposes. Legal datasets used may have their own licenses.

## Limitations

See [LIMITATIONS.md](docs/LIMITATIONS.md) for known limitations.

## Local Ollama on Windows

Start Ollama, run `ollama pull qwen3:4b`, then run `run-local.cmd` from the project folder after installing dependencies. Check http://127.0.0.1:8001/api/ollama for model availability. No NVIDIA key is required for local use.

The dashboard defaults to Local Ollama. Try “I am 18, can I drive a car?” and look for “Local Qwen explanation with sources”. Local retrieval supplies the evidence. Qwen explains general questions and topic matches, suggests examples for the fundamental rights overview and drafts unverified plain-language notes from contract excerpts in sequential batches of up to 12 clauses. The complete rule-based review remains available for all clauses, including when inference fails. In Local Ollama mode, direct lookups of up to eight provisions include a separate AI explanation based on bounded extracts. Verify it against the full text. Try “Compare IPC Section 302 with its corresponding BNS provision”. The automatic counterpart mapping covers IPC 302 and BNS 103. Missing models, failed calls and invalid responses leave the local evidence available. Quote matching alone cannot establish legal correctness.

Select Retrieval only to skip inference. Configured cloud provider explicitly sends input and evidence externally. The API accepts model_mode values local, retrieval or cloud. Older requests without model_mode retain the use_provider behavior.

### Windows update and verification

Stop both development servers and run `update-test-run.cmd` from the project folder on the feature/lexindia-temporal branch. The command checks for tracked changes, pulls fast-forward updates, installs Python requirements, runs npm ci (replaces frontend/node_modules), tests the backend, builds and lints the frontend, and makes a small synthetic JSON request to local qwen3:4b. It launches the dashboard only after success. Git updates are retained if a later step fails. This is a one-shot command. No background updater or external access to your computer is installed. Use `run-local.cmd` for a normal launch without update checks.

Long contracts are processed sequentially. Invalid model output drops only that batch. A provider failure stops further model requests and keeps existing notes and all local findings. Long clauses still use excerpts. Check the coverage message and original wording.

### Contract screening and research pilot

Agentic review checks four agreement profiles for topics it could not detect and flags conflicting amounts and deadlines with clause references. Review the scope and exceptions manually. Try a rental agreement with “1. Monthly rent is INR 10000.” and “2. Monthly rent is INR 15000.” on separate lines. For questions try “Compare IPC 420 with BNS” or “When are monthly wages payable?” The IPC–BNS links are topic suggestions. Only the Indian Contract Act section 28 register supports dated version selection.

See [the development study](research/paper.md) and [source attribution](docs/STATUTES.md). In Windows CMD from the project root, run the offline benchmark with the installed project environment.

```cmd
set "PYTHONUTF8=1" && .venv\Scripts\python.exe scripts\research_pilot.py --out outputs\pilot
```

Add `--ollama` for 72 local model requests with synthetic questions. Use a fresh output directory per run. Keep key.csv separate from ratings.csv until independent review is complete. The benchmark evaluates the retrieval component directly. The application's exact lookups, topic summaries and legal safeguards can produce different results.
