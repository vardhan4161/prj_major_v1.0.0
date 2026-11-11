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
    STATUTE_DETECTION_PATTERNS,
)

# Test queries from the requirements
test_queries = [
    "Analyze this contract clause for legal compliance under Indian law",
    "What are the essential elements of a valid contract?",
    "What is free consent under the Indian Contract Act?",
    "What constitutes coercion, undue influence, fraud?",
    "Remedies for breach of contract under Indian law",
    "Section 73 damages for breach",
    "What is consideration in contract law?",
    "Void vs voidable agreement",
    "Offer and acceptance in contract formation",
]

print("=" * 80)
print("TESTING STATUTE DETECTION FOR CONTRACT LAW QUERIES")
print("=" * 80)

for query in test_queries:
    detected = detect_statute_from_query(query)
    filter_result = build_metadata_filter(query)
    expanded = expand_query_with_legal_terms(query)
    print(f"\nQuery: {query}")
    print(f"  Detected statute: {detected}")
    print(f"  Metadata filter: {filter_result}")
    print(f"  Expanded query (first 100 chars): {expanded[:100]}...")

print("\n" + "=" * 80)
print("TESTING SEARCH STATUTES (requires index)")
print("=" * 80)

# Try to initialize LegalTools and test search
try:
    tools = LegalTools(
        index_dir=Path("data/indexes"),
        processed_dir=Path("data/processed"),
        default_backend=RetrievalBackend.RRF,
        default_top_k=10,
    )

    for query in test_queries[:3]:  # Test first 3 queries
        print(f"\n{'='*80}")
        print(f"Query: {query}")
        print(f"{'='*80}")
        result = tools.search_statutes(query, top_k=5, backend=RetrievalBackend.RRF)
        if result.success and result.data["results"]:
            for i, r in enumerate(result.data["results"]):
                exact = " [EXACT]" if r.get("exact_match") else ""
                boosted = " [BOOSTED]" if r.get("metadata_boosted") else ""
                print(f"  {i+1}. {r['provision_name']} (score: {r.get('rrf_score', r.get('score', 0)):.4f}){exact}{boosted}")
                if r.get("text_snippet"):
                    print(f"     Snippet: {r['text_snippet'][:150]}...")
        else:
            print("  No results found")

except Exception as e:
    print(f"Error initializing LegalTools: {e}")
    import traceback
    traceback.print_exc()