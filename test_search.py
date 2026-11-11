import sys
sys.path.insert(0, 'src')
from indian_legal_rag.retrieval.index_manager import IndexManager
from pathlib import Path

index_manager = IndexManager()
success = index_manager.load_indexes()
print('Indexes loaded:', success)

if success:
    results = index_manager.search('fundamental rights', top_k=10, method='fused')
    print('Results for fundamental rights:')
    for i, r in enumerate(results):
        print('  {}. [{}] {} (score: {:.4f})'.format(i+1, r.retrieval_method, r.doc_id, r.score))
        print('     Provision: {}'.format(r.metadata.get('provision_name', 'N/A')))
        print('     Text: {}...'.format(r.text[:200]))
        print()