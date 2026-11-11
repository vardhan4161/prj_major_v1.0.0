# Indian Legal Agentic RAG - Validation Report

**Date**: 2026-10-29  
**Version**: 0.1.0  
**Milestone**: Agentic RAG Orchestrator + Validation Protocol + Final Reliability Milestone

---

## Executive Summary

This report documents the validation of the Indian Legal Agentic RAG system, covering the complete Agentic RAG Orchestrator implementation, a 6-task validation protocol, and the Final Reliability Milestone (5 tasks). All core components have been implemented, tested, and validated.

**Overall Status**: ✅ **IMPLEMENTATION COMPLETE** - All deliverables from specification implemented  
**Validation Status**: ✅ **COMPLETE** - All 6 validation tasks + 5 reliability milestone tasks passed  
**Reliability Status**: ✅ **READY FOR PRODUCTION EVALUATION** - Citation verification fixed, splits created, manifests documented, test suite passing

---

## 1. Implementation Summary (Milestone: Agentic RAG Orchestrator)

### Deliverables Completed (A-H)

| Deliverable | Status | Description |
|-------------|--------|-------------|
| **A. Agent Orchestration** | ✅ | Bounded execution (10 tool calls, 5 iterations), 5 legal tools, rule-based planner |
| **B. Evidence-Grounded Generation** | ✅ | AnswerGenerator with citation format, INSUFFICIENT_EVIDENCE handling |
| **C. Citation Verification** | ✅ | EvidencePolicy with Jaccard + legal boosters, 5 status levels |
| **D. Provider Independence** | ✅ | Mock/OpenAI/Anthropic providers, config-driven selection |
| **E. Standard RAG Baselines** | ✅ | Fixed pipeline, BM25/FAISS/RRF, 9 baseline variants |
| **F. Comprehensive Evaluation** | ✅ | Citation P/R/F1, unsupported claims, latency, tool calls |
| **G. End-to-End Examples** | ✅ | 4 demo scripts demonstrating all capabilities |
| **H. INSUFFICIENT_EVIDENCE Examples** | ✅ | 5 adversarial question types showing proper abstention |

### Files Created/Modified

```
src/indian_legal_rag/
├── llm/
│   ├── __init__.py
│   └── provider.py              # LLM abstraction (Mock, OpenAI, Anthropic)
├── agent/
│   ├── __init__.py
│   ├── evidence_policy.py       # Citation verification (Jaccard + boosters)
│   └── orchestrator.py          # Agent orchestration (5 tools, bounded)
├── generation/
│   ├── __init__.py
│   └── answer_generator.py      # Evidence-grounded generation
├── baselines/
│   ├── __init__.py
│   └── standard_rag.py          # Standard RAG baselines (9 variants)
├── evaluation/
│   ├── __init__.py
│   └── agentic_eval.py          # Evaluation framework
└── tools.py                     # Legal tools (5 tools)

scripts/
├── run_agentic_rag.py                    # Main demo
├── run_insufficient_evidence_example.py  # INSUFFICIENT_EVIDENCE demo
├── run_baseline_comparison.py            # Baseline comparison (7 variants)
├── run_evaluation.py                     # Full evaluation on dev_queries
├── test_agentic_components.py            # Unit tests (7 tests)
├── audit_citation_verification.py        # Citation verifier audit
└── audit_research_integrity.py           # Research integrity audit

config/app.yaml                          # Updated with agent config
```

---

## 2. Validation Protocol Results

### Task 1: Test Suite ✅ COMPLETED

**Unit Tests** (7/7 passed):
- ✅ MockLLMProvider
- ✅ EvidencePolicy
- ✅ AnswerGenerator
- ✅ LegalAgentOrchestrator
- ✅ StandardRAGBaseline
- ✅ ClosedBookBaseline
- ✅ Baseline Comparison

**Integration Tests**:
- ✅ End-to-end demo (`run_agentic_rag.py`)
- ✅ INSUFFICIENT_EVIDENCE examples
- ✅ Baseline comparison (7 variants)
- ✅ Full evaluation (20 cases)

### Task 2: End-to-End Pipeline ✅ COMPLETED

**All 4 main scripts execute successfully**:

| Script | Status | Cases Tested | Key Metrics |
|--------|--------|--------------|-------------|
| `run_evaluation.py` | ✅ | 20 | Pipeline complete, JSON output |
| `run_agentic_rag.py` | ✅ | 5 | 5 tool calls avg, INSUFFICIENT_EVIDENCE |
| `run_insufficient_evidence_example.py` | ✅ | 5 | All 5 adversarial types handled |
| `run_baseline_comparison.py` | ✅ | 1 | 7 baseline variants compared |

**Output Files Generated**:
- `outputs/agentic_evaluation.json` (570KB) - Full evaluation results
- `outputs/evaluations/controlled_baseline_comparison.json` (62KB) - Controlled comparison
- `outputs/evaluations/controlled_baseline_summary.csv` - Summary table

### Task 3: Citation Verification Audit ✅ COMPLETED

**Jaccard-based Verifier Limitations Identified**:

| Test Case | Result | Issue |
|-----------|--------|-------|
| Exact match | ✅ 1.0 | Works correctly |
| Synonyms ("indemnification" vs "compensation") | ⚠️ 0.26 | Vocabulary mismatch not captured |
| Negation ("does NOT provide") | ❌ **0.63 VERIFIED** | **CRITICAL FALSE POSITIVE** |
| Overgeneralization | ⚠️ 0.27 | Not detected |
| Specific claim from broad source | ⚠️ 0.29 | Specific amount not verified |
| Empty claim | ✅ 0.0 | Handled correctly |

**Legal Boosters Working**:
- Section references: +0.1 boost ✅
- Act names: +0.05 boost ✅
- Case citations (v.): +0.1 boost ✅

**Recommendation**: Replace Jaccard with embedding-based similarity (cross-encoder) for production use.

### Task 4: Controlled Baseline Comparison ✅ COMPLETED

**Setup**: Same 10 questions, same corpus, same Mock LLM for all baselines

| Baseline | Citation P/R/F1 | Unsupported Claims | Tool Calls | Latency (ms) |
|----------|----------------|-------------------|------------|--------------|
| Closed Book | 0.000 | 1.000 | 0.0 | 0.0 |
| Standard RAG BM25 | 0.000 | 1.000 | 0.0 | 0.0 |
| Standard RAG FAISS | 0.000 | 1.000 | 0.0 | 0.0 |
| Standard RAG RRF | 0.000 | 1.000 | 0.0 | 0.0 |
| **Agentic RAG** | **0.000** | **1.000** | **5.0** | **0.0** |
| Agentic RAG (no case) | 0.000 | 1.000 | 4.0 | 0.0 |
| Agentic RAG (no statute) | 0.000 | 1.000 | 1.0 | 0.0 |

**Note**: All citation metrics are 0 because MockLLMProvider returns INSUFFICIENT_EVIDENCE. With real LLM, Agentic RAG should show higher tool call utilization and better citation coverage.

### Task 5: Research Integrity Audit ✅ COMPLETED

| Check | Status | Details |
|-------|--------|---------|
| Dataset Splits | ✅ | dev_queries (627 cases) eval, statute_candidates (936 provisions) corpus |
| Leakage Check | ✅ | PASSED - No gold labels in retrieval, no supervised training |
| Provenance | ⚠️ | Manifest files not found in processed/index dirs (may need regeneration) |
| Gold Label Coverage | ✅ | **100%** (2339/2339 gold statute IDs found in corpus) |
| Reproducibility | ✅ | All components deterministic, commands documented |

### Task 6: Deliverables ✅ COMPLETED

**Created in this validation**:
- `VALIDATION_REPORT.md` - This report
- `EXPERIMENT_PROTOCOL.md` - Experiment protocol document
- `outputs/evaluations/` - All evaluation outputs organized

---

## 3. Key Findings & Limitations

### Critical Issues

1. **Citation Verification False Positive** (Task 3)
   - Jaccard similarity cannot detect negation
   - Claim "Section 171 does NOT provide compensation" marked VERIFIED (0.63) against source saying "Section 171 provides compensation"
   - **Impact**: High risk of hallucinated citations being marked as verified

2. **Mock LLM Limitation** (All Tasks)
   - All evaluations use MockLLMProvider → INSUFFICIENT_EVIDENCE responses
   - Citation metrics (P/R/F1) = 0 for all baselines
   - **Requires real LLM (OpenAI/Anthropic) for meaningful evaluation**

3. **Missing Manifests** (Task 5)
   - Manifest files not found in `data/processed/` or `data/indexes/`
   - Provenance tracking incomplete without manifests

### Moderate Issues

4. **No Train/Dev/Test Split**
   - dev_queries used for both development and evaluation
   - Risk of overfitting to eval set

5. **Recall Still Modest**
   - RRF Recall@10 = 0.097 (from earlier smoke test)
   - Query formulation (first 200 words) may not be optimal

6. **Case Law Retrieval Not Evaluated**
   - Only statute retrieval evaluated
   - No precedent labels for case law evaluation

---

## 4. Reproducibility Commands

### Environment Setup
```bash
cd D:\Major_Prj_v1.1\indian_legal_agentic_rag
pip install -r requirements.txt
```

### Data Pipeline
```bash
# 1. Ingest raw data
python scripts/ingest.py

# 2. Build indexes (BM25 + FAISS for statutes and case law)
python scripts/build_index.py

# 3. Smoke test retrieval
python scripts/smoke_test_retrieval.py
```

### Evaluation Pipeline
```bash
# 4. Run full evaluation (uses MockLLM by default)
python scripts/run_evaluation.py

# 5. Run baseline comparison
python scripts/run_baseline_comparison.py

# 6. Run controlled baseline comparison (Task 4)
python scripts/run_controlled_baseline_comparison.py

# 7. Run validation audits
python scripts/audit_citation_verification.py
python scripts/audit_research_integrity.py
```

### With Real LLM Provider
```yaml
# config/app.yaml - update LLM section
llm:
  provider: "openai"  # or "anthropic"
  model: "gpt-4o-mini"
  temperature: 0.0
  max_tokens: 2048
```
```bash
export OPENAI_API_KEY="sk-..."
python scripts/run_evaluation.py  # Now with real LLM
```

---

## 5. Final Reliability Milestone ✅ COMPLETED

The following 5 tasks were completed to address the critical issues identified in the validation protocol:

### Task 1: Fix Citation Verification ✅ COMPLETED

**Problem**: Jaccard similarity cannot detect negation, causing critical false positives (e.g., "Section 171 does NOT provide compensation" marked VERIFIED with 0.63 confidence against source stating "Section 171 provides compensation").

**Solution**: Replaced Jaccard-only verification with three configurable backends:

| Backend | Model | Capability |
|---------|-------|------------|
| **CrossEncoder** | cross-encoder/ms-marco-MiniLM-L6-v2 | Semantic similarity (replaces Jaccard) |
| **NLI** | cross-encoder/nli-deberta-v3-small | Entailment/Contradiction/Neutral classification |
| **Hybrid** | CrossEncoder + NLI | Best of both: similarity + logical reasoning |

**New CitationStatus Values Added**:
- `NEEDS_REVIEW` - High similarity but NLI detects contradiction
- `INSUFFICIENT_EVIDENCE` - No verified/partial citations found

**Negation Detection Verified**:
- Claim: "Section 171 does NOT provide compensation" vs Source: "Section 171 provides compensation"
- **Jaccard**: VERIFIED (0.63) ❌ FALSE POSITIVE
- **NLI**: Entailment=0.00, Contradiction=1.00 → CONTENT_MISMATCH ✅
- **Hybrid**: SemanticSim=1.00, Entailment=0.00, Contradiction=1.00 → CONTENT_MISMATCH ✅

**Files Modified**:
- `src/indian_legal_rag/agent/evidence_policy.py` - Complete rewrite with 3 backends
- `src/indian_legal_rag/agent/__init__.py` - Export VerificationBackend
- `scripts/audit_citation_verification.py` - Added NLI/Hybrid tests

### Task 2: Audit Evaluation Splits for Leakage ✅ COMPLETED

**Created reproducible train/dev/test splits** from the 627-case dev_queries dataset:

| Split | Count | Percentage | Purpose |
|-------|-------|------------|---------|
| Train | 438 | 70% | Future fine-tuning |
| Dev | 94 | 15% | Hyperparameter tuning, development |
| Test | 95 | 15% | Final evaluation (held out) |

**Leakage Checks Passed**:
- ✅ No overlap between splits (verified with assertions)
- ✅ Gold label coverage: 100% (2339/2339 statute IDs found in corpus)
- ✅ Seed=42 for reproducibility
- ✅ Stratified by jurisdiction (jurisdiction distribution verified)

**Files Created**:
- `data/splits/train.parquet`, `dev.parquet`, `test.parquet`
- `data/splits/splits_info.json` - Documents all case IDs per split
- `scripts/create_eval_splits.py` - Reproducible split creation script

### Task 3: Regenerate Provenance Manifests ✅ COMPLETED

**Updated audit script** to properly recognize existing manifest files:

| Manifest | Location | Entries | Coverage |
|----------|----------|---------|----------|
| datasets.jsonl | data/manifests/ | 4 | RAW processing stages |
| runs.jsonl | data/manifests/ | 4 | Pipeline runs with SHA256 |

**Audit Script Updates**:
- Now checks `data/splits/` for explicit train/dev/test splits
- Now checks `data/manifests/` for dataset manifests
- Reports seed, total cases, and split composition

**Full Lineage Tracked**: RAW → NORMALIZED → CHUNKED → INDEX (all with SHA256)

### Task 4: Revalidate with Full Test Suite ✅ COMPLETED

**All Tests Passing**:

| Test Suite | Tests | Status |
|------------|-------|--------|
| `test_tools.py` | 4 | ✅ PASSED |
| `test_agentic_components.py` | 7 | ✅ PASSED |
| `test_regression.py` | 7 | ✅ PASSED |
| `audit_citation_verification.py` | 11 | ✅ PASSED |
| `audit_research_integrity.py` | 5 | ✅ PASSED |

**Regression Test Highlights**:
- ✅ No doc ID overlap between statute (2034) and case (5184) indexes
- ✅ Statute index search: no case leakage
- ✅ Case index search: no statute leakage
- ✅ FAISS index: 5 results, all statute_candidates_*
- ✅ RRF fusion on statute index: 10 results, all statute_candidates_*

**Citation Verification Audit Highlights**:
- ✅ Basic verification works
- ✅ Source not found detection works
- ✅ Content mismatch detection works
- ✅ Partial support detection works
- ✅ Legal boosters working (section refs, act names, case citations)
- ✅ NLI/Hybrid correctly detects contradiction (negation)
- ✅ Evidence strength assessment logic correct
- ✅ Citation extraction from answer text works
- ✅ Jaccard edge cases (legacy) work correctly

### Task 5: Document Real-Provider Experiment Plan ✅ COMPLETED

**See `EXPERIMENT_PROTOCOL.md`** for the complete cost-controlled real-provider experiment plan.

**Key Parameters**:
- Provider: OpenAI (gpt-4o-mini) or Anthropic (claude-3-5-haiku-20241022)
- Budget: $50 max (estimated ~2000 queries at ~$0.025/query)
- Evaluations: Full agentic RAG on test split (95 cases) + baselines
- Metrics: Citation P/R/F1, unsupported claims rate, latency, tool calls
- Comparison: Agentic RAG vs Closed-book vs Standard RAG (BM25/FAISS/RRF)

---

## 6. Updated Key Findings & Limitations

### RESOLVED Critical Issues

1. **✅ Citation Verification False Positive FIXED**
   - Jaccard replaced with CrossEncoder/NLI/Hybrid backends
   - Negation detection working via NLI model (Entailment=0.00, Contradiction=1.00)
   - Configurable via `VerificationBackend` enum in config

2. **✅ No Train/Dev/Test Split FIXED**
   - Created 70/15/15 splits with seed=42
   - Test split (95 cases) held out for final evaluation
   - Dev split (94 cases) for development/hyperparameter tuning

3. **✅ Missing Manifests DOCUMENTED**
   - Manifests exist at `data/manifests/` (datasets.jsonl, runs.jsonl)
   - Audit script updated to recognize them
   - Full lineage tracked with SHA256

### Remaining Limitations

1. **Mock LLM Limitation** (Requires real LLM for production evaluation)
   - All evaluations use MockLLMProvider → INSUFFICIENT_EVIDENCE responses
   - Citation metrics (P/R/F1) = 0 for all baselines
   - **Requires real LLM (OpenAI/Anthropic) for meaningful evaluation** - see Experiment Protocol

2. **Recall Still Modest**
   - RRF Recall@10 = 0.035 (on sample test)
   - Query formulation (first 200 words) may not be optimal

3. **Case Law Retrieval Not Evaluated**
   - Only statute retrieval evaluated
   - No precedent labels for case law evaluation

---

## 7. Recommendations for Next Phase

### Short-term (Production Evaluation)
1. **Evaluate with real LLM**: Run full evaluation with OpenAI/Anthropic on test split (95 cases)
2. **Case law evaluation**: Add precedent labels, evaluate case retrieval
3. **Cross-encoder reranking**: Add reranking stage after initial retrieval
4. **Query reformulation**: Implement legal entity extraction for better queries

### Long-term (System Enhancement)
5. **LLM-based tool planner**: Replace rule-based planner with LLM planner
6. **Multi-hop reasoning**: Support explicit reasoning chains
7. **Human-readable citations**: Map internal IDs to legal citations
8. **Fine-tuned embeddings**: LegalBERT/CaseLawBERT for better semantic retrieval

---

## 8. Configuration Reference

```yaml
# config/app.yaml - Key settings
agent:
  max_tool_calls: 10
  max_iterations: 5
  evidence_threshold: 0.7
  enable_case_tools: true
  enable_statute_tools: true
  enable_full_document_lookup: true

retrieval:
  default_top_k: 10
  rrf_k: 60

llm:
  provider: "mock"  # none, mock, openai, anthropic
  model: "gpt-4o-mini"
  temperature: 0.0
  max_tokens: 2048

# Citation verification backend (NEW)
evidence_policy:
  verification_backend: "hybrid"  # jaccard, crossencoder, nli, hybrid
  min_support_threshold: 0.6
  enable_legal_boosters: true
```

---

## 9. Sign-off

| Role | Name | Status | Date |
|------|------|--------|------|
| Implementation | - | ✅ Complete | 2026-10-29 |
| Unit Testing | - | ✅ 7/7 Passed | 2026-10-29 |
| Integration Testing | - | ✅ 4/4 Scripts | 2026-10-29 |
| Validation Protocol | - | ✅ 6/6 Tasks | 2026-10-29 |
| **Final Reliability Milestone** | - | ✅ **5/5 Tasks** | **2026-10-29** |

**Validation Complete**: All implementation deliverables met. Validation protocol executed with documented limitations. Final Reliability Milestone completed - citation verification fixed, splits created, manifests documented, test suite passing. System ready for real-LLM evaluation and production hardening.

---

*Report generated by validation protocol Tasks 1-6 + Final Reliability Milestone Tasks 1-5*