import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "scripts"))

from pathlib import Path
from src.indian_legal_rag.tools import (
    LegalTools,
    RetrievalBackend,
)

# Test one query and inspect raw BM25 results
tools = LegalTools(
    index_dir=Path("data/indexes"),
    processed_dir=Path("data/processed"),
    default_backend=RetrievalBackend.RRF,
    default_top_k=10,
)

query = "What are the essential elements of a valid contract?"
bm25 = tools._load_bm25_statute()
faiss = tools._load_faiss_statute()

search_query = f"{query} Indian Contract Act consideration lawful object fraud damages breach quasi contract Section 2 Section 23 Section 25 Section 73"

bm25_results = bm25.search(search_query, top_k=30)
faiss_results = faiss.search(search_query, top_k=30)

print("BM25 top 10:")
for i, r in enumerate(bm25_results[:10]):
    meta = r.get('metadata', {})
    prov = meta.get('provision_name', 'N/A')
    print(f"  {i+1}. doc_id: {r.get('doc_id')}, prov: {prov}, score: {r.get('score'):.6f}")

print("\nFAISS top 10:")
for i, r in enumerate(faiss_results[:10]):
    meta = r.get('metadata', {})
    prov = meta.get('provision_name', 'N/A')
    print(f"  {i+1}. doc_id: {r.get('doc_id')}, prov: {prov}, score: {r.get('score'):.6f}")