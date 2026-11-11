# Experiment Protocol - Indian Legal Agentic RAG

**Version**: 0.2.0  
**Date**: 2026-10-29  
**Purpose**: Reproducible experimental protocol for evaluating Agentic RAG on Indian legal QA  
**Milestone**: Final Reliability Milestone Completed

---

## 1. Experimental Design

### 1.1 Research Questions

1. **RQ1**: Does Agentic RAG (iterative tool selection) outperform Standard RAG (fixed pipeline) on Indian legal QA?
2. **RQ2**: What is the contribution of each tool (statutes vs case law vs full documents)?
3. **RQ3**: How does citation verification quality affect answer reliability?
4. **RQ4**: What are the latency/efficiency trade-offs of agentic vs standard approaches?

### 1.2 Hypotheses

- **H1**: Agentic RAG achieves higher citation recall than Standard RAG due to iterative evidence gathering
- **H2**: Agentic RAG with both statute and case tools outperforms ablated variants
- **H3**: Citation verification (CrossEncoder/NLI/Hybrid) reduces unsupported claim rate compared to no verification
- **H4**: Agentic RAG latency is higher but within acceptable bounds (<30s per question)

### 1.3 Variables

| Variable Type | Variables |
|---------------|-----------|
| **Independent** | Retrieval method (BM25/FAISS/RRF), Tool set (full/ablated), LLM provider, Verification backend |
| **Dependent** | Citation P/R/F1, Unsupported claim rate, Latency, Tool calls, Evidence strength |
| **Controlled** | Corpus (fixed), Questions (fixed), Gold labels (fixed), Top-k (10), RRF k (60), Seed (42) |

---

## 2. Dataset Description

### 2.1 Corpus

| Corpus | Documents | Chunks | Source |
|--------|-----------|--------|--------|
| Statutes | 936 provisions | 2,034 | Indian Kanoon / Government gazettes |
| Case Law | 627 cases | 5,184 | dev_queries dataset (Indian Supreme/High Court judgments) |

### 2.2 Evaluation Set

| Metric | Value |
|--------|-------|
| Questions | 627 (dev_queries) |
| Question format | First 200 words of judgment text |
| Gold statute IDs | 2,339 references (100% coverage in corpus) |
| Gold precedent IDs | Available for subset |
| Jurisdictions | Supreme Court, High Courts |
| Date range | Various |

### 2.3 Data Splits (UPDATED - Final Reliability Milestone)

| Split | Purpose | Size | Notes |
|-------|---------|------|-------|
| Train | Future fine-tuning | 438 | 70%, seed=42, `data/splits/train.parquet` |
| Dev | Hyperparameter tuning | 94 | 15%, seed=42, `data/splits/dev.parquet` |
| Test | Final evaluation | 95 | 15%, seed=42, `data/splits/test.parquet` |
| **Full dev_queries** | Legacy eval | 627 | Original full set |

**Leakage Checks**: ✅ No overlap between splits, ✅ 100% gold coverage (2339/2339 statute IDs), ✅ Stratified by jurisdiction

**Splits Info**: `data/splits/splits_info.json` documents all case IDs per split

---

## 3. System Configuration

### 3.1 Retrieval Configuration

```yaml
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
```

### 3.2 Agent Configuration

```yaml
agent:
  max_tool_calls: 10
  max_iterations: 5
  evidence_threshold: 0.3
  enable_case_tools: true
  enable_statute_tools: true
  enable_full_document_lookup: true
  default_backend: RRF
  tool_timeout_seconds: 30.0
```

### 3.3 LLM Configuration

```yaml
llm:
  provider: "mock"  # For reproducible offline testing
  # provider: "openai"  # For production evaluation
  model: "gpt-4o-mini"
  temperature: 0.0
  max_tokens: 2048
  timeout: 60
  max_retries: 3
```

### 3.4 Citation Verification Configuration (UPDATED - Final Reliability Milestone)

```yaml
evidence_policy:
  verification_backend: "hybrid"  # jaccard, crossencoder, nli, hybrid
  min_support_threshold: 0.6
  enable_legal_boosters: true

# Backend options:
# - jaccard: Legacy Jaccard similarity + legal boosters (NOT RECOMMENDED)
# - crossencoder: cross-encoder/ms-marco-MiniLM-L6-v2 for semantic similarity
# - nli: cross-encoder/nli-deberta-v3-small for entailment/contradiction
# - hybrid: CrossEncoder + NLI (RECOMMENDED - best negation detection)
```

**Models Used**:
- **CrossEncoder**: `cross-encoder/ms-marco-MiniLM-L6-v2` (semantic similarity, replaces Jaccard)
- **NLI**: `cross-encoder/nli-deberta-v3-small` (entailment/contradiction/neutral classification)
- **Hybrid**: Combines both - semantic similarity + logical reasoning

**New CitationStatus Values**:
- `NEEDS_REVIEW` - High similarity but NLI detects contradiction
- `INSUFFICIENT_EVIDENCE` - No verified/partial citations found

---

## 4. Baselines

### 4.1 Baseline Definitions

| Baseline ID | Description | Retrieval | Generation |
|-------------|-------------|-----------|------------|
| `closed_book` | LLM only, no retrieval | - | MockLLM |
| `standard_rag_bm25` | Fixed BM25 → generate | BM25 (statutes+cases) | MockLLM |
| `standard_rag_faiss` | Fixed FAISS → generate | FAISS (statutes+cases) | MockLLM |
| `standard_rag_rrf` | Fixed RRF → generate | RRF (statutes+cases) | MockLLM |
| `agentic_rag` | Iterative tool selection | BM25/FAISS/RRF per tool | MockLLM |
| `agentic_rag_no_case` | Agentic, statutes only | BM25/FAISS/RRF (statutes) | MockLLM |
| `agentic_rag_no_statute` | Agentic, cases only | BM25/FAISS/RRF (cases) | MockLLM |
| `agentic_rag_no_full_doc` | Agentic, search only | BM25/FAISS/RRF (search only) | MockLLM |

### 4.2 Baseline Implementation

All baselines share:
- Same legal tools (LegalTools class)
- Same answer generator (AnswerGenerator with MockLLM)
- Same evaluation framework (AgenticEvaluator)
- Same questions and gold labels

---

## 5. Evaluation Metrics

### 5.1 Citation Metrics

| Metric | Formula | Description |
|--------|---------|-------------|
| **Citation Precision** | \|Cited ∩ Gold\| / \|Cited\| | Of cited statutes, how many are relevant |
| **Citation Recall** | \|Cited ∩ Gold\| / \|Gold\| | Of relevant statutes, how many were cited |
| **Citation F1** | 2 × P × R / (P + R) | Harmonic mean of precision and recall |

### 5.2 Claim Support Metrics

| Metric | Formula | Description |
|--------|---------|-------------|
| **Unsupported Claim Rate** | (Total claims - Supported claims) / Total claims | Fraction of claims without verified citations |
| **Supported Claim Count** | - | Number of sentences with verified citations |
| **Total Claim Count** | - | Total factual claim sentences |

### 5.3 Evidence Quality Metrics

| Metric | Description |
|--------|-------------|
| **Evidence Strength** | STRONG/MODERATE/WEAK/INSUFFICIENT based on verified citations |
| **Verification Rate** | Fraction of citations with VERIFIED status |

### 5.4 Efficiency Metrics

| Metric | Description |
|--------|-------------|
| **Latency (ms)** | End-to-end response time |
| **Tool Calls** | Number of legal tool invocations |
| **Iterations** | Number of agentic loop iterations |

---

## 6. Experimental Procedure

### 6.1 Pre-requisites

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Verify RTK (token optimization)
rtk --version
rtk gain

# 3. Prepare data (run once)
python scripts/ingest.py
python scripts/build_index.py
python scripts/smoke_test_retrieval.py
```

### 6.2 Experiment 1: Full Evaluation (Primary)

```bash
# Run evaluation on 20 cases (quick) or full 627 cases
python scripts/run_evaluation.py
# Output: outputs/agentic_evaluation.json
```

**Parameters in run_evaluation.py**:
- `max_cases`: 20 (quick) or 627 (full)
- `baselines`: [CLOSED_BOOK, STANDARD_RAG_RRF, AGENTIC_RAG]

### 6.3 Experiment 2: Controlled Baseline Comparison

```bash
# Same questions, same corpus, all 7 baselines
python scripts/run_controlled_baseline_comparison.py
# Output: outputs/evaluations/controlled_baseline_comparison.json
```

### 6.4 Experiment 3: Ablation Study

```bash
# Baseline comparison with ablations
python scripts/run_baseline_comparison.py
# Tests: CLOSED_BOOK, STANDARD_RAG_RRF, AGENTIC_RAG, AGENTIC_RAG_NO_CASE, etc.
```

### 6.5 Experiment 4: Citation Verification Audit

```bash
# Test verifier limitations
python scripts/audit_citation_verification.py
```

### 6.6 Experiment 5: Research Integrity Audit

```bash
# Verify splits, leakage, provenance
python scripts/audit_research_integrity.py
```

### 6.7 Experiment 6: Cost-Controlled Real-Provider Evaluation (NEW - Final Reliability Milestone)

**Purpose**: Run full evaluation with real LLM provider (OpenAI/Anthropic) on test split with cost control.

**Budget**: $50 max (estimated ~2,000 queries at ~$0.025/query for gpt-4o-mini)

**Configuration**:
```yaml
# config/app.yaml - update for real LLM
llm:
  provider: "openai"  # or "anthropic"
  model: "gpt-4o-mini"  # or "claude-3-5-haiku-20241022"
  temperature: 0.0
  max_tokens: 2048

evidence_policy:
  verification_backend: "hybrid"  # Best for production
  min_support_threshold: 0.6
  enable_legal_boosters: true
```

**Procedure**:
```bash
# 1. Set API key
export OPENAI_API_KEY="sk-..."  # or ANTHROPIC_API_KEY

# 2. Run evaluation on TEST split (95 held-out cases)
python scripts/run_evaluation.py --split test --max-cases 95

# 3. Run controlled baseline comparison on test split
python scripts/run_controlled_baseline_comparison.py --split test

# 4. Run full evaluation on dev split (94 cases) for development
python scripts/run_evaluation.py --split dev --max-cases 94
```

**Cost Estimation**:
| Model | Input Cost/1M | Output Cost/1M | Est. Cost/Case | Test Split (95) | Dev+Test (189) |
|-------|---------------|----------------|----------------|-----------------|----------------|
| gpt-4o-mini | $0.15 | $0.60 | ~$0.025 | ~$2.38 | ~$4.73 |
| claude-3-5-haiku | $0.25 | $1.25 | ~$0.035 | ~$3.33 | ~$6.62 |

**Expected Queries per Case**:
- Agentic RAG: ~5 tool calls + 2 generation calls = 7 API calls
- Standard RAG: 1 retrieval + 1 generation = 2 API calls
- Closed Book: 1 generation = 1 API call
- Total per case (all baselines): ~15 API calls

**Outputs**:
- `outputs/evaluations/real_provider_test_<timestamp>.json` - Test split results
- `outputs/evaluations/real_provider_dev_<timestamp>.json` - Dev split results
- `outputs/evaluations/real_provider_summary.csv` - Aggregate comparison

**Evaluation Metrics for Real LLM**:
- Citation Precision/Recall/F1 (now meaningful with real LLM)
- Unsupported claim rate
- Answer quality (manual review of 10% sample)
- Latency and tool call efficiency

---

## 7. Statistical Analysis Plan

### 7.1 Primary Comparisons

1. **Agentic RAG vs Standard RAG RRF** (main comparison)
   - Paired t-test on citation F1 across questions
   - McNemar's test on answer status (ANSWERED vs INSUFFICIENT)

2. **Agentic RAG vs Closed Book**
   - Expected large effect size

3. **Ablation: Full vs No-Case vs No-Statute**
   - ANOVA on citation F1
   - Post-hoc Tukey HSD

### 7.2 Sample Size

- **Current**: 20 cases (quick test)
- **Target**: 100+ cases for statistical significance
- **Full**: 627 cases (complete dev set)

### 7.3 Significance Threshold

- α = 0.05 (two-tailed)
- Bonferroni correction for multiple comparisons
- Effect sizes reported (Cohen's d)

---

## 8. Reporting Standards

### 8.1 Required Outputs

For each experiment:
1. **Per-case results** (JSON): All metrics per question
2. **Aggregate summary** (CSV/Table): Mean ± SD per baseline
3. **Statistical tests**: p-values, effect sizes
4. **Qualitative examples**: 3-5 illustrative cases per condition

### 8.2 Visualization Requirements

- Bar charts: Citation P/R/F1 by baseline
- Line plots: Latency vs Tool calls trade-off
- Scatter: Evidence strength vs Citation F1
- Heatmap: Citation status distribution

### 8.3 Reproducibility Checklist

- [ ] Fixed random seeds documented
- [ ] All config in config/app.yaml
- [ ] Data versioned (SHA256 in manifests)
- [ ] Code versioned (git commit hash)
- [ ] Environment captured (requirements.txt + Python version)
- [ ] Raw outputs archived (outputs/evaluations/)

---

## 9. Known Limitations & Mitigations

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| Mock LLM used | Citation metrics = 0 | Run with real LLM for final results (see Experiment 6) |
| ~~Single eval set~~ | ~~Overfitting risk~~ | **✅ RESOLVED** - Train/Dev/Test splits created (70/15/15, seed=42) |
| ~~Jaccard verifier~~ | ~~False positives on negation~~ | **✅ RESOLVED** - Replaced with CrossEncoder/NLI/Hybrid backends |
| No case law eval | Incomplete picture | Add precedent evaluation |
| 20-case quick test | Low statistical power | Use full test split (95 cases) or dev+test (189 cases) |
| Recall modest | RRF Recall@10 ~0.035 | Cross-encoder reranking, query reformulation |

**Resolved in Final Reliability Milestone**:
1. ✅ Citation verification false positive fixed (NLI detects negation: Entailment=0.00, Contradiction=1.00)
2. ✅ Explicit train/dev/test splits created (438/94/95 cases)
3. ✅ Provenance manifests documented (data/manifests/datasets.jsonl, runs.jsonl)
4. ✅ Full test suite passing (unit, integration, regression, audits)

---

## 10. Timeline & Milestones

| Phase | Tasks | Duration |
|-------|-------|----------|
| **Setup** | Data ingestion, index build | 1 hour |
| **Quick Test** | 20-case evaluation, all baselines | 30 min |
| **Full Evaluation** | 627-case evaluation | 2-4 hours |
| **Analysis** | Statistical tests, visualization | 1 hour |
| **Reporting** | Final report generation | 1 hour |

---

## 11. Reproduction Commands (Complete)

```bash
# ============================================
# COMPLETE REPRODUCTION PIPELINE
# ============================================

cd D:\Major_Prj_v1.1\indian_legal_agentic_rag

# --- 1. ENVIRONMENT ---
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# --- 2. DATA PIPELINE ---
python scripts/ingest.py
python scripts/build_index.py
python scripts/smoke_test_retrieval.py

# --- 3. VALIDATION (OFFLINE - Mock LLM) ---
# Unit tests
python scripts/test_agentic_components.py

# End-to-end demos
python scripts/run_agentic_rag.py
python scripts/run_insufficient_evidence_example.py

# Baseline comparison
python scripts/run_baseline_comparison.py

# Full evaluation (20 cases quick)
python scripts/run_evaluation.py

# Controlled comparison (Task 4)
python scripts/run_controlled_baseline_comparison.py

# Audits (Tasks 3, 5)
python scripts/audit_citation_verification.py
python scripts/audit_research_integrity.py

# --- 4. PRODUCTION EVALUATION (Real LLM) ---
# Edit config/app.yaml: llm.provider = "openai"
# export OPENAI_API_KEY="sk-..."
python scripts/run_evaluation.py  # max_cases=627

# --- 5. OUTPUTS ---
# All results in outputs/evaluations/
# Reports: VALIDATION_REPORT.md, EXPERIMENT_PROTOCOL.md
```

---

## 12. Contacts & References

- **Codebase**: `D:\Major_Prj_v1.1\indian_legal_agentic_rag`
- **Configuration**: `config/app.yaml`
- **Documentation**: `docs/agentic_rag_implementation_summary.md`
- **Validation Report**: `VALIDATION_REPORT.md`

---

*This protocol ensures reproducible, controlled comparison of Agentic RAG baselines on Indian legal QA.*