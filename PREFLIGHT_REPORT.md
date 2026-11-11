# Preflight Report - Real-LLM Pilot Evaluation

**Date**: 2026-10-29  
**Version**: 1.0  
**Purpose**: Documentation and cost estimation for real-LLM evaluation on test/dev splits

---

## 1. Dataset Splits (From Final Reliability Milestone)

| Split | Count | Purpose | File |
|-------|-------|---------|------|
| **Train** | 438 | Future fine-tuning | `data/splits/train.parquet` |
| **Dev** | 94 | Hyperparameter tuning, development | `data/splits/dev.parquet` |
| **Test** | 95 | **Final evaluation (held out)** | `data/splits/test.parquet` |
| **Total** | 627 | From `dev_queries.parquet` | Seed=42 |

**Leakage Verification**: ✅ PASSED
- No overlap between splits (verified with assertions)
- Gold label coverage: 100% (2339/2339 statute IDs found in corpus)
- Stratified by jurisdiction
- No supervised training on eval data

---

## 2. Corpus Boundaries

| Corpus | Documents | Chunks | Source |
|--------|-----------|--------|--------|
| **Statutes** | 936 provisions | 2,034 | Indian Kanoon / Government gazettes |
| **Case Law** | 627 cases | 5,184 | dev_queries dataset (Supreme/High Court) |

**Total Indexable Chunks**: ~27,220 (including case law full documents)

---

## 3. Current Configuration (config/app.yaml)

```yaml
agent:
  max_tool_calls: 10
  max_iterations: 5
  evidence_threshold: 0.7
  enable_case_tools: true
  enable_statute_tools: true
  enable_full_document_lookup: true
  default_backend: RRF

retrieval:
  default_top_k: 10
  rrf_k: 60
  bm25_params:
    k1: 1.5
    b: 0.75
  faiss:
    index_type: IndexFlatIP
    embedding_model: sentence-transformers/all-MiniLM-L6-v2
    dimension: 384

llm:
  provider: "mock"  # TO BE CHANGED FOR REAL LLM
  model: "gpt-4o-mini"
  temperature: 0.0
  max_tokens: 2048
  timeout: 60
  max_retries: 3

evidence_policy:
  verification_backend: "hybrid"  # Best for production (CrossEncoder + NLI)
  min_support_threshold: 0.6
  enable_legal_boosters: true
```

**Verification Backend**: Hybrid (CrossEncoder + NLI) - Best negation detection, replaces Jaccard

---

## 4. Baseline Configurations for Evaluation

| Baseline ID | Description | Retrieval | Tools Enabled |
|-------------|-------------|-----------|---------------|
| `closed_book` | LLM only, no retrieval | - | None |
| `standard_rag_bm25` | Fixed BM25 → generate | BM25 (statutes+cases) | Search only |
| `standard_rag_faiss` | Fixed FAISS → generate | FAISS (statutes+cases) | Search only |
| `standard_rag_rrf` | Fixed RRF → generate | RRF (statutes+cases) | Search only |
| `agentic_rag` | Iterative tool selection | Per-tool (BM25/FAISS/RRF) | **All 5 tools** |
| `agentic_rag_no_case` | Agentic, statutes only | Statutes only | 3 statute tools |
| `agentic_rag_no_statute` | Agentic, cases only | Cases only | 2 case tools |
| `agentic_rag_no_full_doc` | Agentic, search only | Search only | 4 search tools |

---

## 5. Expected API Call Counts per Case

| Baseline | Retrieval Calls | Generation Calls | Tool Calls (Agentic) | **Total API Calls** |
|----------|-----------------|------------------|----------------------|---------------------|
| `closed_book` | 0 | 1 | 0 | **1** |
| `standard_rag_*` | 1 | 1 | 0 | **2** |
| `agentic_rag` | ~3 (per tool) | 2 | **5** (avg from mock) | **~10** |
| `agentic_rag_no_case` | ~2 | 2 | **4** | **~8** |
| `agentic_rag_no_statute` | ~1 | 2 | **1** | **~4** |
| `agentic_rag_no_full_doc` | ~2 | 2 | **4** | **~8** |

**Total per case (all 7 baselines)**: ~33 API calls

---

## 6. Cost Estimation

### Token Estimates (per API call)
- **Input tokens**: ~3,000 (context + question + retrieved docs)
- **Output tokens**: ~500 (answer + citations)

### Pricing (2026 rates)

| Model | Input Cost/1M | Output Cost/1M |
|-------|---------------|----------------|
| **gpt-4o-mini** | $0.15 | $0.60 |
| **claude-3-5-haiku-20241022** | $0.25 | $1.25 |

### Cost Per Case (All 7 Baselines)

| Model | Input Cost | Output Cost | **Total/Case** |
|-------|------------|-------------|----------------|
| **gpt-4o-mini** | 33 × 3,000 × $0.15/1M = $0.015 | 33 × 500 × $0.60/1M = $0.010 | **~$0.025** |
| **claude-3-5-haiku** | 33 × 3,000 × $0.25/1M = $0.025 | 33 × 500 × $1.25/1M = $0.021 | **~$0.046** |

### Total Budget Scenarios

| Scenario | Cases | gpt-4o-mini | claude-3-5-haiku |
|----------|-------|-------------|------------------|
| **Test Split Only** | 95 | **$2.38** | **$4.37** |
| **Dev + Test** | 189 | **$4.73** | **$8.69** |
| **Full Dev_Queries** | 627 | **$15.68** | **$28.84** |

**Recommended Budget**: **$50 max** (covers full dev_queries with buffer for retries)

---

## 7. Evaluation Metrics for Real-LLM Pilot

### Primary Metrics
1. **Citation Precision/Recall/F1** - Per baseline, per case
2. **Unsupported Claim Rate** - Fraction of claims without verified citations
3. **Evidence Strength** - STRONG/MODERATE/WEAK/INSUFFICIENT distribution
4. **Verification Rate** - Fraction of citations with VERIFIED status

### Secondary Metrics
5. **Latency (ms)** - End-to-end response time
6. **Tool Calls** - Number of legal tool invocations (agentic only)
7. **Iterations** - Number of agentic loop iterations
8. **Answer Status** - ANSWERED / INSUFFICIENT_EVIDENCE / ERROR

### Qualitative Review
- Manual review of 10% sample (10 cases) for answer quality
- Check for hallucination, citation accuracy, legal reasoning

---

## 8. Expected Outputs

| Output | Description | Location |
|--------|-------------|----------|
| `real_provider_test_<timestamp>.json` | Test split (95 cases) full results | `outputs/evaluations/` |
| `real_provider_dev_<timestamp>.json` | Dev split (94 cases) full results | `outputs/evaluations/` |
| `real_provider_summary.csv` | Aggregate comparison table | `outputs/evaluations/` |
| `real_provider_analysis.md` | Statistical analysis + qualitative examples | `outputs/evaluations/` |

---

## 9. Risk Assessment

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| API rate limits | Medium | Delays | Built-in retry logic (max_retries=3), exponential backoff |
| Budget overrun | Low | Cost | Hard limit $50, monitor with token counting |
| Verification model download | Low | First-run delay | Models cached after first run (~200MB total) |
| Case law evaluation gaps | Medium | Incomplete | Precedent labels not available, statutes only |

---

## 10. Go/No-Go Checklist

- [x] Dataset splits created and verified (no leakage, 100% gold coverage)
- [x] Citation verification fixed (Hybrid backend detects negation)
- [x] Provenance manifests documented (SHA256 lineage)
- [x] Full test suite passing (unit, integration, regression, audits)
- [x] Configuration validated (config/app.yaml)
- [x] Corpus boundaries documented
- [x] Cost estimation completed ($50 budget covers all scenarios)
- [ ] **USER APPROVAL REQUIRED**: Explicit approval of max spend ($50)

---

**Status**: READY FOR PILOT - Awaiting user approval of $50 max spend