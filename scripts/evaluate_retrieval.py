#!/usr/bin/env python
"""
Retrieval evaluation using gold relevance labels from dev_queries.

Uses the STATUTE-ONLY BM25 and FAISS indexes to evaluate statute retrieval
against the ground truth relevance labels in dev_queries.
This ensures no leakage from case law documents.
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict

# Add src and scripts to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from indian_legal_rag.config import get_settings
from indian_legal_rag.logging_config import configure_logging, get_logger
from build_index import BM25Index, FAISSIndex

logger = get_logger(__name__)


def load_data():
    """Load all necessary data for evaluation."""
    # Load raw dev_queries with relevance labels
    dev = pd.read_parquet('data/raw/dev_queries.parquet')

    # Load chunked statute_candidates to map source_row_id -> statute id
    stat_chunked = pd.read_parquet('data/processed/statute_candidates_chunked.parquet')
    row_to_statute_id = {}
    for idx, row in stat_chunked.iterrows():
        row_to_statute_id[row['source_row_id']] = str(row['id'])

    # Load STATUTE-ONLY indexes (no case law leakage)
    bm25 = BM25Index.load(Path('data/indexes/bm25_statute_candidates.pkl'))
    faiss = FAISSIndex.load(Path('data/indexes/faiss_statute_candidates'))

    return dev, row_to_statute_id, bm25, faiss


def extract_query_from_case(case_row, max_words=200):
    """Extract a query from a case - use first few paragraphs of judgment text."""
    text_arr = case_row['text']
    if isinstance(text_arr, np.ndarray):
        text_arr = text_arr.tolist()
    if not isinstance(text_arr, list):
        text_arr = [str(text_arr)]

    # Combine first few paragraphs up to max_words
    combined = []
    word_count = 0
    for para in text_arr:
        words = para.split()
        if word_count + len(words) > max_words:
            break
        combined.append(para)
        word_count += len(words)

    return ' '.join(combined)


def evaluate_statute_retrieval(dev, row_to_statute_id, bm25, faiss, top_k=10, rrf_k=60):
    """Evaluate statute retrieval using gold labels on statute-only index."""

    # We'll evaluate at multiple k values
    eval_ks = [1, 5, 10]
    max_k = max(eval_ks)

    # Prepare results storage
    results = {
        'bm25': {f'recall@{k}': [] for k in eval_ks},
        'faiss': {f'recall@{k}': [] for k in eval_ks},
        'rrf': {f'recall@{k}': [] for k in eval_ks},
        'per_case': []
    }
    for sys in ['bm25', 'faiss', 'rrf']:
        results[sys]['mrr'] = []

    # Filter cases that have relevant statutes
    cases_with_statutes = dev[dev['relevant_statute_ids'].apply(lambda x: isinstance(x, np.ndarray) and len(x) > 0)]
    logger.info("evaluating_cases", count=len(cases_with_statutes))

    for idx, case in cases_with_statutes.iterrows():
        case_id = str(case['id'])
        case_title = case['case_title']

        # Get gold relevant statute IDs
        gold_ids = set(str(sid) for sid in case['relevant_statute_ids'] if isinstance(case['relevant_statute_ids'], np.ndarray))
        if not gold_ids:
            continue

        # Create query from case text
        query = extract_query_from_case(case, max_words=200)

        # Search BM25 on statute index
        bm25_results = bm25.search(query, top_k=max_k)

        # Search FAISS on statute index
        faiss_results = faiss.search(query, top_k=max_k)

        # RRF fusion
        def reciprocal_rank_fusion(bm25_res, faiss_res, k=rrf_k, top_k=max_k):
            doc_scores = {}
            for r in bm25_res:
                doc_id = r['doc_id']
                if doc_id not in doc_scores:
                    doc_scores[doc_id] = {'rrf_score': 0.0, 'bm25_rank': None, 'faiss_rank': None, 'result': r}
                doc_scores[doc_id]['rrf_score'] += 1.0 / (k + r['rank'])
                doc_scores[doc_id]['bm25_rank'] = r['rank']
                doc_scores[doc_id]['result'] = r
            for r in faiss_res:
                doc_id = r['doc_id']
                if doc_id not in doc_scores:
                    doc_scores[doc_id] = {'rrf_score': 0.0, 'bm25_rank': None, 'faiss_rank': None, 'result': r}
                doc_scores[doc_id]['rrf_score'] += 1.0 / (k + r['rank'])
                doc_scores[doc_id]['faiss_rank'] = r['rank']
                if doc_scores[doc_id]['bm25_rank'] is None:
                    doc_scores[doc_id]['result'] = r
            sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1]['rrf_score'], reverse=True)
            res = []
            for rank, (doc_id, data) in enumerate(sorted_docs[:top_k]):
                r = data['result'].copy()
                r['rank'] = rank + 1
                r['rrf_score'] = data['rrf_score']
                r['bm25_rank'] = data['bm25_rank']
                r['faiss_rank'] = data['faiss_rank']
                res.append(r)
            return res

        rrf_results = reciprocal_rank_fusion(bm25_results, faiss_results)

        # Helper to extract statute IDs from results
        def get_retrieved_statute_ids(search_results):
            retrieved = []
            for r in search_results:
                doc_id = r['doc_id']
                if doc_id.startswith('statute_candidates_'):
                    parts = doc_id.split('_')
                    if len(parts) >= 4:
                        source_row_id = int(parts[2])
                        if source_row_id in row_to_statute_id:
                            retrieved.append(row_to_statute_id[source_row_id])
            return retrieved

        # Get retrieved statute IDs for each system
        bm25_retrieved = get_retrieved_statute_ids(bm25_results)
        faiss_retrieved = get_retrieved_statute_ids(faiss_results)
        rrf_retrieved = get_retrieved_statute_ids(rrf_results)

        # Calculate Recall@K for each k
        for k in eval_ks:
            bm25_recall_k = len(set(bm25_retrieved[:k]) & gold_ids) / len(gold_ids) if gold_ids else 0
            faiss_recall_k = len(set(faiss_retrieved[:k]) & gold_ids) / len(gold_ids) if gold_ids else 0
            rrf_recall_k = len(set(rrf_retrieved[:k]) & gold_ids) / len(gold_ids) if gold_ids else 0

            results['bm25'][f'recall@{k}'].append(bm25_recall_k)
            results['faiss'][f'recall@{k}'].append(faiss_recall_k)
            results['rrf'][f'recall@{k}'].append(rrf_recall_k)

        # Calculate MRR
        def calc_mrr(retrieved, gold):
            for rank, doc_id in enumerate(retrieved):
                if doc_id in gold:
                    return 1.0 / (rank + 1)
            return 0.0

        bm25_mrr = calc_mrr(bm25_retrieved, gold_ids)
        faiss_mrr = calc_mrr(faiss_retrieved, gold_ids)
        rrf_mrr = calc_mrr(rrf_retrieved, gold_ids)

        results['bm25']['mrr'].append(bm25_mrr)
        results['faiss']['mrr'].append(faiss_mrr)
        results['rrf']['mrr'].append(rrf_mrr)

        results['per_case'].append({
            'case_id': case_id,
            'case_title': case_title,
            'gold_statutes': list(gold_ids),
            'bm25_retrieved': bm25_retrieved,
            'faiss_retrieved': faiss_retrieved,
            'rrf_retrieved': rrf_retrieved,
            'bm25_recall@1': len(set(bm25_retrieved[:1]) & gold_ids) / len(gold_ids) if gold_ids else 0,
            'bm25_recall@5': len(set(bm25_retrieved[:5]) & gold_ids) / len(gold_ids) if gold_ids else 0,
            'bm25_recall@10': len(set(bm25_retrieved[:10]) & gold_ids) / len(gold_ids) if gold_ids else 0,
            'faiss_recall@1': len(set(faiss_retrieved[:1]) & gold_ids) / len(gold_ids) if gold_ids else 0,
            'faiss_recall@5': len(set(faiss_retrieved[:5]) & gold_ids) / len(gold_ids) if gold_ids else 0,
            'faiss_recall@10': len(set(faiss_retrieved[:10]) & gold_ids) / len(gold_ids) if gold_ids else 0,
            'rrf_recall@1': len(set(rrf_retrieved[:1]) & gold_ids) / len(gold_ids) if gold_ids else 0,
            'rrf_recall@5': len(set(rrf_retrieved[:5]) & gold_ids) / len(gold_ids) if gold_ids else 0,
            'rrf_recall@10': len(set(rrf_retrieved[:10]) & gold_ids) / len(gold_ids) if gold_ids else 0,
            'bm25_mrr': bm25_mrr,
            'faiss_mrr': faiss_mrr,
            'rrf_mrr': rrf_mrr,
        })

    return results


def print_summary(results):
    """Print evaluation summary with Recall@1,5,10 and MRR."""
    print("\n" + "=" * 70)
    print("RETRIEVAL EVALUATION RESULTS (Statute Retrieval - Statute-Only Index)")
    print("=" * 70)
    print(f"Evaluated cases: {len(results['per_case'])}")

    for system in ['bm25', 'faiss', 'rrf']:
        print(f"\n{system.upper()}:")
        for k in [1, 5, 10]:
            recall_vals = results[system][f'recall@{k}']
            recall_mean = np.mean(recall_vals)
            recall_std = np.std(recall_vals)
            print(f"  Recall@{k}: {recall_mean:.4f} ± {recall_std:.4f}")
        mrr_mean = np.mean(results[system]['mrr'])
        mrr_std = np.std(results[system]['mrr'])
        print(f"  MRR: {mrr_mean:.4f} ± {mrr_std:.4f}")

    # Detailed per-case for inspection
    print("\n" + "-" * 70)
    print("PER-CASE DETAILS (first 10):")
    for case in results['per_case'][:10]:
        print(f"\nCase: {case['case_title']} (ID: {case['case_id']})")
        print(f"  Gold statutes ({len(case['gold_statutes'])}): {case['gold_statutes'][:5]}{'...' if len(case['gold_statutes']) > 5 else ''}")
        print(f"  BM25 retrieved: {case['bm25_retrieved'][:5]}{'...' if len(case['bm25_retrieved']) > 5 else ''} -> R@1: {case['bm25_recall@1']:.2f}, R@5: {case['bm25_recall@5']:.2f}, R@10: {case['bm25_recall@10']:.2f}, MRR: {case['bm25_mrr']:.2f}")
        print(f"  FAISS retrieved: {case['faiss_retrieved'][:5]}{'...' if len(case['faiss_retrieved']) > 5 else ''} -> R@1: {case['faiss_recall@1']:.2f}, R@5: {case['faiss_recall@5']:.2f}, R@10: {case['faiss_recall@10']:.2f}, MRR: {case['faiss_mrr']:.2f}")
        print(f"  RRF retrieved: {case['rrf_retrieved'][:5]}{'...' if len(case['rrf_retrieved']) > 5 else ''} -> R@1: {case['rrf_recall@1']:.2f}, R@5: {case['rrf_recall@5']:.2f}, R@10: {case['rrf_recall@10']:.2f}, MRR: {case['rrf_mrr']:.2f}")


def main():
    configure_logging(log_level="INFO", log_format="console")

    logger.info("loading_data")
    dev, row_to_statute_id, bm25, faiss = load_data()

    logger.info("running_evaluation")
    results = evaluate_statute_retrieval(dev, row_to_statute_id, bm25, faiss, top_k=10, rrf_k=60)

    print_summary(results)

    # Save detailed results
    output_path = Path('outputs/retrieval_evaluation.json')
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert numpy types for JSON
    def convert(obj):
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(v) for v in obj]
        return obj

    with open(output_path, 'w') as f:
        json.dump(convert(results), f, indent=2)

    logger.info("evaluation_saved", path=str(output_path))

    return 0


if __name__ == "__main__":
    sys.exit(main())