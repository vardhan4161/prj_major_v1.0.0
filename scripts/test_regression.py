#!/usr/bin/env python
"""
Regression tests for statute retrieval.

These tests prove that statute-only retrieval cannot be crowded out
by case law documents, and that the separate indexes work correctly.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from build_index import BM25Index, FAISSIndex, load_statute_documents, load_case_law_documents
from indian_legal_rag.logging_config import configure_logging, get_logger

logger = get_logger(__name__)


def test_statute_index_contains_only_statutes():
    """Test that statute index contains only statute documents."""
    bm25 = BM25Index.load(Path('data/indexes/bm25_statute_candidates.pkl'))

    # All document IDs should start with statute_candidates_
    for doc_id in bm25.document_ids:
        assert doc_id.startswith('statute_candidates_'), f"Found non-statute doc: {doc_id}"

    print(f"✓ Statute BM25 index: {len(bm25.document_ids)} documents, all statute_candidates_*")


def test_case_index_contains_only_cases():
    """Test that case law index contains only case documents."""
    bm25 = BM25Index.load(Path('data/indexes/bm25_dev_queries.pkl'))

    # All document IDs should start with dev_queries_
    for doc_id in bm25.document_ids:
        assert doc_id.startswith('dev_queries_'), f"Found non-case doc: {doc_id}"

    print(f"✓ Case law BM25 index: {len(bm25.document_ids)} documents, all dev_queries_*")


def test_statute_search_not_crowded_by_cases():
    """Test that searching statute index returns statutes, not cases."""
    bm25_statute = BM25Index.load(Path('data/indexes/bm25_statute_candidates.pkl'))
    bm25_case = BM25Index.load(Path('data/indexes/bm25_dev_queries.pkl'))

    # Search for a statute-specific query
    query = "Section 171 Motor Vehicles Act compensation interest"

    # Search statute index
    statute_results = bm25_statute.search(query, top_k=10)
    assert len(statute_results) > 0, "Statute index should return results"
    for r in statute_results:
        assert r['doc_id'].startswith('statute_candidates_'), f"Statute index returned case: {r['doc_id']}"

    # Search case index with same query
    case_results = bm25_case.search(query, top_k=10)
    # Case index may or may not return results, but if it does, they should be cases
    for r in case_results:
        assert r['doc_id'].startswith('dev_queries_'), f"Case index returned statute: {r['doc_id']}"

    print(f"✓ Statute index search: {len(statute_results)} statute results (no case leakage)")
    print(f"✓ Case index search: {len(case_results)} case results (no statute leakage)")


def test_statute_recall_improved_over_mixed_index():
    """Test that statute recall is meaningful (not near-zero as with mixed index)."""
    import pandas as pd
    import numpy as np

    bm25 = BM25Index.load(Path('data/indexes/bm25_statute_candidates.pkl'))

    # Load dev_queries with gold labels
    dev = pd.read_parquet('data/raw/dev_queries.parquet')
    stat_chunked = pd.read_parquet('data/processed/statute_candidates_chunked.parquet')
    row_to_statute_id = {}
    for idx, row in stat_chunked.iterrows():
        row_to_statute_id[row['source_row_id']] = str(row['id'])

    # Test a few cases
    mask = dev['relevant_statute_ids'].apply(lambda x: isinstance(x, np.ndarray) and len(x) > 0)
    cases_with_gold = dev[mask]

    total_recall = 0
    tested = 0
    for idx, case in cases_with_gold.head(20).iterrows():
        gold_ids = set(str(sid) for sid in case['relevant_statute_ids'])

        # Create query from case text
        text_arr = case['text']
        if isinstance(text_arr, np.ndarray):
            text_arr = text_arr.tolist()
        combined = []
        word_count = 0
        for para in text_arr:
            words = para.split()
            if word_count + len(words) > 200:
                break
            combined.append(para)
            word_count += len(words)
        query = ' '.join(combined)

        # Search statute index
        results = bm25.search(query, top_k=10)
        retrieved = []
        for r in results:
            if r['doc_id'].startswith('statute_candidates_'):
                parts = r['doc_id'].split('_')
                if len(parts) >= 4:
                    source_row_id = int(parts[2])
                    if source_row_id in row_to_statute_id:
                        retrieved.append(row_to_statute_id[source_row_id])

        recall = len(set(retrieved[:10]) & gold_ids) / len(gold_ids) if gold_ids else 0
        total_recall += recall
        tested += 1

    avg_recall = total_recall / tested if tested > 0 else 0
    print(f"✓ Average Recall@10 on sample: {avg_recall:.4f}")

    # This should be significantly better than the old mixed index (~0.001)
    # We expect at least some cases to have non-zero recall
    assert avg_recall > 0.01, f"Recall too low: {avg_recall} - statute index not working properly"


def test_faiss_statute_index_works():
    """Test that FAISS statute index loads and searches correctly."""
    faiss = FAISSIndex.load(Path('data/indexes/faiss_statute_candidates'))

    query = "Section 302 IPC murder punishment"
    results = faiss.search(query, top_k=5)

    assert len(results) > 0, "FAISS statute index should return results"
    for r in results:
        assert r['doc_id'].startswith('statute_candidates_'), f"FAISS returned non-statute: {r['doc_id']}"

    print(f"✓ FAISS statute index: {len(results)} results, all statute_candidates_*")


def test_rrf_fusion_on_statute_index():
    """Test RRF fusion works on statute-only index."""
    from build_index import reciprocal_rank_fusion

    bm25 = BM25Index.load(Path('data/indexes/bm25_statute_candidates.pkl'))
    faiss = FAISSIndex.load(Path('data/indexes/faiss_statute_candidates'))

    query = "Motor Vehicles Act compensation claim"
    bm25_results = bm25.search(query, top_k=10)
    faiss_results = faiss.search(query, top_k=10)
    rrf_results = reciprocal_rank_fusion(bm25_results, faiss_results, k=60, top_k=10)

    assert len(rrf_results) > 0, "RRF should return results"
    for r in rrf_results:
        assert r['doc_id'].startswith('statute_candidates_'), f"RRF returned non-statute: {r['doc_id']}"
        assert 'rrf_score' in r, "RRF results should have rrf_score"

    print(f"✓ RRF fusion on statute index: {len(rrf_results)} results, all statute_candidates_*")


def test_no_duplicate_doc_ids_across_indexes():
    """Test that statute and case indexes have no overlapping doc IDs."""
    bm25_statute = BM25Index.load(Path('data/indexes/bm25_statute_candidates.pkl'))
    bm25_case = BM25Index.load(Path('data/indexes/bm25_dev_queries.pkl'))

    statute_ids = set(bm25_statute.document_ids)
    case_ids = set(bm25_case.document_ids)

    overlap = statute_ids & case_ids
    assert len(overlap) == 0, f"Found overlapping doc IDs: {overlap}"

    print(f"✓ No doc ID overlap between statute ({len(statute_ids)}) and case ({len(case_ids)}) indexes")


def main():
    configure_logging(log_level="INFO", log_format="console")

    print("=" * 70)
    print("REGRESSION TESTS: Statute-Only Retrieval")
    print("=" * 70)

    test_statute_index_contains_only_statutes()
    test_case_index_contains_only_cases()
    test_no_duplicate_doc_ids_across_indexes()
    test_statute_search_not_crowded_by_cases()
    test_faiss_statute_index_works()
    test_rrf_fusion_on_statute_index()
    test_statute_recall_improved_over_mixed_index()

    print("\n" + "=" * 70)
    print("ALL REGRESSION TESTS PASSED")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())