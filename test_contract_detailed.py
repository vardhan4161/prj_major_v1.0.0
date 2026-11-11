import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "scripts"))

from pathlib import Path
from src.indian_legal_rag.tools import (
    LegalTools,
    RetrievalBackend,
    detect_statute_from_query,
    build_metadata_filter,
    expand_query_with_legal_terms,
)

# Test queries from the requirements
test_queries = [
    "Analyze this contract clause for legal compliance under Indian law",
    "What are the essential elements of a valid contract?",
    "What is free consent under the Indian Contract Act?",
    "What constitutes coercion, undue influence, fraud?",
    "Remedies for breach of contract under Indian law",
    "Section 73 damages for breach",
]

print("=" * 80)
print("TESTING SEARCH STATUTES - Detailed Results")
print("=" * 80)

try:
    tools = LegalTools(
        index_dir=Path("data/indexes"),
        processed_dir=Path("data/processed"),
        default_backend=RetrievalBackend.RRF,
        default_top_k=10,
    )

    for query in test_queries:
        print(f"\n{'='*80}")
        print(f"Query: {query}")
        print(f"{'='*80}")

        # Get the internal search results to see more details
        # Call _search_statutes directly to see raw results
        results = tools._search_statutes(query, top_k=15, backend=RetrievalBackend.RRF)

        print(f"Total results: {len(results)}")
        contract_act_count = 0
        for i, r in enumerate(results):
            exact = " [EXACT]" if r.get("exact_match") else ""
            boosted = " [BOOSTED]" if r.get("metadata_boosted") else ""
            is_contract = "Indian Contract Act" in r.get('provision_name', '')
            if is_contract:
                contract_act_count += 1
                marker = " *** CONTRACT ACT ***"
            else:
                marker = ""
            print(f"  {i+1}. {r.get('provision_name', 'N/A')} (score: {r.get('rrf_score', r.get('score', 0)):.6f}){exact}{boosted}{marker}")
            if r.get("text_snippet"):
                print(f"     Snippet: {r['text_snippet'][:200]}...")

        print(f"\n  Contract Act provisions in top 15: {contract_act_count}")

except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()