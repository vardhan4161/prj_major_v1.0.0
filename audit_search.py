import pickle
import json
import numpy as np
from rank_bm25 import BM25Okapi
import faiss
from sentence_transformers import SentenceTransformer

# Load BM25 index
print("Loading BM25 index...")
with open('data/indexes/bm25_index.pkl', 'rb') as f:
    bm25_data = pickle.load(f)

bm25_index = bm25_data['bm25']
bm25_doc_ids = bm25_data['document_ids']
bm25_documents = bm25_data['documents']

print(f"BM25 docs: {len(bm25_documents)}")

# Load FAISS index
print("Loading FAISS index...")
faiss_index = faiss.read_index('data/indexes/faiss_index.faiss')
with open('data/indexes/faiss_index.meta.json', 'r') as f:
    faiss_meta = json.load(f)

faiss_documents = faiss_meta['documents']
faiss_doc_ids = faiss_meta['document_ids']

print(f"FAISS docs: {len(faiss_documents)}")

# Load embedding model
print("Loading embedding model...")
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')

# Search function for BM25
def bm25_search(query, top_k=10):
    tokenized_query = query.lower().split()
    scores = bm25_index.get_scores(tokenized_query)
    top_indices = np.argsort(scores)[::-1][:top_k]
    results = []
    for idx in top_indices:
        if scores[idx] > 0:
            doc = bm25_documents[idx]
            results.append({
                'doc_id': bm25_doc_ids[idx],
                'score': float(scores[idx]),
                'provision_name': doc.get('provision_name', ''),
                'text': doc.get('text', '')[:300]
            })
    return results

# Search function for FAISS
def faiss_search(query, top_k=10):
    query_embedding = model.encode([query], normalize_embeddings=True).astype(np.float32)
    scores, indices = faiss_index.search(query_embedding, top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx != -1:
            doc = faiss_documents[idx]
            results.append({
                'doc_id': faiss_doc_ids[idx],
                'score': float(score),
                'provision_name': doc.get('provision_name', ''),
                'text': doc.get('text', '')[:300]
            })
    return results

# Test "fundamental rights" query
print("\n" + "="*80)
print("SEARCH: 'fundamental rights'")
print("="*80)

print("\n--- BM25 Results ---")
bm25_results = bm25_search('fundamental rights', top_k=15)
for i, r in enumerate(bm25_results):
    print(f"  {i+1}. [{r['score']:.4f}] {r['doc_id']}")
    print(f"     Provision: {r['provision_name']}")
    print(f"     Text: {r['text'][:200]}...")
    print()

print("\n--- FAISS Results ---")
faiss_results = faiss_search('fundamental rights', top_k=15)
for i, r in enumerate(faiss_results):
    print(f"  {i+1}. [{r['score']:.4f}] {r['doc_id']}")
    print(f"     Provision: {r['provision_name']}")
    print(f"     Text: {r['text'][:200]}...")
    print()

# Now check each target article
target_articles = [
    ('Article 12', 'Right to Equality - Definition of State'),
    ('Article 13', 'Right to Equality - Laws inconsistent with fundamental rights'),
    ('Article 14', 'Right to Equality - Equality before law'),
    ('Article 15', 'Right to Equality - Prohibition of discrimination'),
    ('Article 16', 'Right to Equality - Equality of opportunity in public employment'),
    ('Article 17', 'Right to Equality - Abolition of Untouchability'),
    ('Article 18', 'Right to Equality - Abolition of Titles'),
    ('Article 19', 'Right to Freedom - Protection of certain rights'),
    ('Article 20', 'Right to Freedom - Protection in respect of conviction'),
    ('Article 21', 'Right to Freedom - Protection of life and personal liberty'),
    ('Article 21A', 'Right to Education'),
    ('Article 22', 'Right to Freedom - Protection against arrest and detention'),
    ('Article 23', 'Right against Exploitation - Prohibition of traffic in human beings'),
    ('Article 24', 'Right against Exploitation - Prohibition of employment of children'),
    ('Article 25', 'Right to Freedom of Religion - Freedom of conscience'),
    ('Article 26', 'Right to Freedom of Religion - Freedom to manage religious affairs'),
    ('Article 27', 'Right to Freedom of Religion - Freedom from payment of taxes for religion'),
    ('Article 28', 'Right to Freedom of Religion - Freedom as to attendance at religious instruction'),
    ('Article 29', 'Cultural and Educational Rights - Protection of interests of minorities'),
    ('Article 30', 'Cultural and Educational Rights - Right of minorities to establish educational institutions'),
    ('Article 32', 'Right to Constitutional Remedies'),
]

print("\n" + "="*80)
print("AUDIT OF FUNDAMENTAL RIGHTS ARTICLES")
print("="*80)

# Load raw data for comparison
import pandas as pd
raw_df = pd.read_parquet('data/raw/statute_candidates.parquet')
processed_df = pd.read_parquet('data/processed/statute_candidates_chunked.parquet')

for article, description in target_articles:
    print(f"\n--- {article}: {description} ---")

    # 1. Check raw source data
    raw_match = raw_df[raw_df['provision_name'].str.contains(article, case=False, na=False)]
    if len(raw_match) > 0:
        row = raw_match.iloc[0]
        print(f"  1. RAW SOURCE: FOUND (id={row['id']})")
        print(f"     Provision: {row['provision_name']}")
        print(f"     Text preview: {row['text'][:200]}...")
    else:
        print(f"  1. RAW SOURCE: NOT FOUND")

    # 2. Check processed data
    proc_match = processed_df[processed_df['provision_name'].str.contains(article, case=False, na=False)]
    if len(proc_match) > 0:
        print(f"  2. PROCESSED: FOUND in {len(proc_match)} chunks")
        for _, row in proc_match.iterrows():
            print(f"     Chunk ID: {row['id']}_{row['chunk_index']}, words: {row['word_count']}")
    else:
        print(f"  2. PROCESSED: NOT FOUND")

    # 3. Check BM25 index
    bm25_matches = []
    for i, doc in enumerate(bm25_documents):
        if article in doc.get('provision_name', ''):
            bm25_matches.append((bm25_doc_ids[i], doc.get('text', '')[:100]))
    if bm25_matches:
        print(f"  3. BM25 INDEX: FOUND in {len(bm25_matches)} chunks")
        for doc_id, text in bm25_matches:
            print(f"     {doc_id}: {text}...")
    else:
        print(f"  3. BM25 INDEX: NOT FOUND")

    # 4. Check FAISS index
    faiss_matches = []
    for i, doc in enumerate(faiss_documents):
        if article in doc.get('provision_name', ''):
            faiss_matches.append((faiss_doc_ids[i], doc.get('text', '')[:100]))
    if faiss_matches:
        print(f"  4. FAISS INDEX: FOUND in {len(faiss_matches)} chunks")
        for doc_id, text in faiss_matches:
            print(f"     {doc_id}: {text}...")
    else:
        print(f"  4. FAISS INDEX: NOT FOUND")

    # 5. Check metadata correctness
    # For the actual article (not false positives), check if provision_name matches exactly
    raw_exact = raw_df[raw_df['provision_name'] == f'{article} of The Constitution Of India, 1949']
    if len(raw_exact) > 0:
        row = raw_exact.iloc[0]
        print(f"  5. METADATA: Provision name correct")
        print(f"     statute_id (id): {row['id']}")
        print(f"     provision_name: {row['provision_name']}")
        # Extract article number
        import re
        art_match = re.search(r'Article (\d+[A-Z]?)', row['provision_name'])
        if art_match:
            print(f"     article_number: {art_match.group(1)}")
    else:
        # Check if there's any match
        raw_any = raw_df[raw_df['provision_name'].str.contains(article, case=False, na=False)]
        if len(raw_any) > 0:
            print(f"  5. METADATA: Partial match but not exact provision name")
            for _, row in raw_any.iterrows():
                print(f"     Found: {row['provision_name']}")
        else:
            print(f"  5. METADATA: NOT FOUND in raw data")

    # 6. Check retrieval - search for the article specifically
    print(f"  6. RETRIEVAL TEST:")
    bm25_test = bm25_search(article, top_k=5)
    faiss_test = faiss_search(article, top_k=5)

    # Check if the top result is the correct article
    bm25_correct = False
    for r in bm25_test:
        if article in r['provision_name'] and 'Constitution' in r['provision_name']:
            bm25_correct = True
            break

    faiss_correct = False
    for r in faiss_test:
        if article in r['provision_name'] and 'Constitution' in r['provision_name']:
            faiss_correct = True
            break

    print(f"     BM25 can retrieve correct article: {bm25_correct}")
    print(f"     FAISS can retrieve correct article: {faiss_correct}")
    if bm25_test:
        print(f"     Top BM25: {bm25_test[0]['provision_name']}")
    if faiss_test:
        print(f"     Top FAISS: {faiss_test[0]['provision_name']}")

print("\n" + "="*80)
print("AUDIT COMPLETE")
print("="*80)