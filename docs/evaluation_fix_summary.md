# Evaluation Leakage Fix and Trustworthy Retrieval Benchmark

## Summary

Fixed critical evaluation leakage where `dev_queries` (used as evaluation queries with gold relevance labels) were also indexed as searchable documents in the retrieval corpus. Established separate indexes for statutes and case law, enabling trustworthy retrieval evaluation.

---

## The Leakage Problem

**Before Fix:**
- Single combined index containing both `statute_candidates_chunked` (2,034 chunks) and `dev_queries_chunked` (5,184 chunks) = 7,218 total documents
- Evaluation used dev_queries text as queries, with gold labels from `relevant_statute_ids`
- Same dev_queries judgments were ALSO in the index as searchable documents
- When searching, query text matched the same document in corpus → false high recall
- BM25 top-10 was dominated by dev_queries (case law) documents, filtering for statutes yielded empty results
- Previous results: BM25 Recall@10 ≈ 0.0013, FAISS Recall@10 ≈ 0.0067, RRF Recall@10 ≈ 0.0028

**After Fix:**
- **Separate indexes**: 
  - Statute index: `bm25_statute_candidates.pkl` / `faiss_statute_candidates` (2,034 docs)
  - Case law index: `bm25_dev_queries.pkl` / `faiss_dev_queries` (5,184 docs)
- Statute retrieval evaluation searches ONLY the statute index
- No leakage possible since evaluation queries (dev_queries) are not in the statute corpus
- New results: BM25 Recall@10 = 0.0853, FAISS Recall@10 = 0.0912, RRF Recall@10 = 0.0970

---

## Train/Dev/Test Split Documentation

| Split | Dataset | Purpose | Size | In Corpus? |
|-------|---------|---------|------|------------|
| **Train** | `indiclegalqa_original` (10,002) | Q&A for potential future fine-tuning | 10,002 | NO |
| **Train** | `indiclegalqa_revised` (10,000) | Q&A for potential future fine-tuning | 10,000 | NO |
| **Dev** | `dev_queries` (627) | **Evaluation queries** with gold statute labels | 627 | NO (separate case index only) |
| **Knowledge** | `statute_candidates` (936 provisions → 2,034 chunks) | Statute corpus for retrieval | 936/2,034 | YES (statute index) |
| **Knowledge** | `dev_queries` (627 cases → 5,184 chunks) | Case law corpus for retrieval | 627/5,184 | YES (case index only) |
| **Held-out Test** | None defined yet | Future: hold out subset of dev_queries | - | - |

**Critical**: The `dev_queries` dataset serves DUAL PURPOSE:
1. As **evaluation queries** (with gold `relevant_statute_ids`) for statute retrieval benchmarking
2. As **case law documents** in the case law retrieval corpus

**Leakage Prevention**: When evaluating statute retrieval, we use the statute-only index. The dev_queries text is never in the statute index.

---

## Files Changed

### 1. `scripts/build_index.py`
- Split `load_knowledge_documents()` into:
  - `load_statute_documents()` - loads only statute_candidates_chunked
  - `load_case_law_documents()` - loads only dev_queries_chunked
- Added `build_and_save_index()` and `verify_index_load()` helper functions
- Modified `main()` to build and save separate indexes for statutes and case law
- Added `run_smoke_test_separate()` for testing both indexes independently
- New index files created:
  - `bm25_statute_candidates.pkl` / `faiss_statute_candidates*`
  - `bm25_dev_queries.pkl` / `faiss_dev_queries*`
  - `index_metadata_statute_candidates.json`
  - `index_metadata_dev_queries.json`

### 2. `scripts/evaluate_retrieval.py`
- Updated `load_data()` to load statute-only indexes (`bm25_statute_candidates.pkl`, `faiss_statute_candidates`)
- Rewrote `evaluate_statute_retrieval()` to compute Recall@1, Recall@5, Recall@10, and MRR
- Updated `print_summary()` to report all metrics separately for BM25, FAISS, RRF
- Search uses statute index directly (no filtering needed)

### 3. `src/indian_legal_rag/tools.py`
- Updated to load separate indexes:
  - `_load_bm25_statute()` / `_load_bm25_case()`
  - `_load_faiss_statute()` / `_load_faiss_case()`
- Updated `_search_statutes()` and `_search_cases()` to use appropriate index directly
- No more filtering needed - indexes are already separated

### 4. `scripts/test_regression.py` (NEW)
Regression tests proving statute-only retrieval cannot be crowded out:
- `test_statute_index_contains_only_statutes` - all doc IDs are statute_candidates_*
- `test_case_index_contains_only_cases` - all doc IDs are dev_queries_*
- `test_no_duplicate_doc_ids_across_indexes` - zero overlap
- `test_statute_search_not_crowded_by_cases` - statute queries return only statutes
- `test_faiss_statute_index_works` - FAISS statute index loads and searches
- `test_rrf_fusion_on_statute_index` - RRF works on statute index
- `test_statute_recall_improved_over_mixed_index` - recall > 0.01 (was ~0.001)

---

## Final Evaluation Results (Statute Retrieval on Statute-Only Index)

| Metric | BM25 | FAISS | RRF (Hybrid) |
|--------|------|-------|--------------|
| **Recall@1** | 0.0279 ± 0.1247 | 0.0186 ± 0.0914 | 0.0247 ± 0.1069 |
| **Recall@5** | 0.0595 ± 0.1733 | 0.0601 ± 0.1832 | 0.0695 ± 0.1872 |
| **Recall@10** | 0.0853 ± 0.2115 | 0.0912 ± 0.2189 | 0.0970 ± 0.2252 |
| **MRR** | 0.1084 ± 0.2717 | 0.0960 ± 0.2439 | 0.1182 ± 0.2745 |

**Interpretation:**
- RRF (hybrid) performs best overall
- FAISS slightly better at Recall@5 and Recall@10
- BM25 better at Recall@1 and MRR
- All metrics are now meaningful (not near-zero)
- Standard deviations are high because many cases have zero relevant statutes in top-K

---

## Regression Test Results

All tests pass:
```
✓ Statute BM25 index: 2034 documents, all statute_candidates_*
✓ Case law BM25 index: 5184 documents, all dev_queries_*
✓ No doc ID overlap between statute (2034) and case (5184) indexes
✓ Statute index search: 10 statute results (no case leakage)
✓ Case index search: 10 case results (no statute leakage)
✓ FAISS statute index: 5 results, all statute_candidates_*
✓ RRF fusion on statute index: 10 results, all statute_candidates_*
✓ Average Recall@10 on sample: 0.0348 (significantly > 0.01 threshold)
```

---

## Tools Verification

All 4 legal tools work correctly with separate indexes:
1. **get_case_content** - Retrieves full case text + metadata from case law corpus
2. **search_statutes** - Searches statute index with BM25/FAISS/RRF
3. **get_statute_content** - Gets full statute provision by ID
4. **list_statute_articles** - Lists sections of a statute or searches for provisions

---

## Limitations & Caveats

1. **Recall is still modest** (RRF Recall@10 = 0.097) - the query formulation (first 200 words of judgment) may not be optimal for statute retrieval
2. **No held-out test set** - dev_queries used for both development and evaluation; a true test split should be created
3. **Gold labels incomplete** - some cases may cite statutes not in our 936-provision corpus
4. **Embedding model** - all-MiniLM-L6-v2 is general-purpose; legal-domain embeddings may improve results
5. **No legal correctness claim** - retrieval scores ≠ legal correctness; always verify citations

---

## Next Steps

1. Create explicit train/dev/test split from dev_queries (e.g., 500 dev / 127 test)
2. Tune RRF parameter `k` and top-k values on dev set
3. Evaluate case law retrieval separately
4. Implement agent orchestrator with bounded tool calls, evidence-grounded answers, citation verification
5. Add cross-encoder reranking for improved precision