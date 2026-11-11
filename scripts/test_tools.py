#!/usr/bin/env python
"""
Test script for the 4 legal tools.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from indian_legal_rag.tools import create_legal_tools, RetrievalBackend
from indian_legal_rag.logging_config import configure_logging, get_logger

logger = get_logger(__name__)


def test_get_case_content(tools):
    """Test get_case_content tool."""
    print("\n" + "=" * 70)
    print("TEST 1: get_case_content")
    print("=" * 70)

    # Get a valid case ID from the data
    import pandas as pd
    dev = pd.read_parquet('data/raw/dev_queries.parquet')
    case_id = dev.iloc[0]['id']
    print(f"Testing with case_id: {case_id}")

    result = tools.get_case_content(case_id, include_metadata=True)
    if result.success:
        print(f"✓ Success!")
        print(f"  Case ID: {result.data['case_id']}")
        print(f"  Full text length: {len(result.data['full_text'])} chars")
        print(f"  Chunks: {len(result.data['chunks'])}")
        print(f"  Metadata: {result.metadata}")
        print(f"  Text preview: {result.data['full_text'][:200]}...")
    else:
        print(f"✗ Failed: {result.error}")


def test_search_statutes(tools):
    """Test search_statutes tool."""
    print("\n" + "=" * 70)
    print("TEST 2: search_statutes")
    print("=" * 70)

    queries = [
        "Section 171 Motor Vehicles Act",
        "murder IPC 302",
        "compensation interest motor accident",
    ]

    for query in queries:
        print(f"\nQuery: '{query}'")
        result = tools.search_statutes(query, top_k=5, backend=RetrievalBackend.RRF)
        if result.success:
            print(f"  ✓ Found {result.data['count']} results")
            for r in result.data['results'][:3]:
                print(f"    [{r['rank']}] {r['statute_id']} - {r['provision_name'][:80]}")
                if 'text_snippet' in r:
                    print(f"         {r['text_snippet'][:100]}...")
        else:
            print(f"  ✗ Failed: {result.error}")


def test_get_statute_content(tools):
    """Test get_statute_content tool."""
    print("\n" + "=" * 70)
    print("TEST 3: get_statute_content")
    print("=" * 70)

    # Get a valid statute ID
    import pandas as pd
    stat = pd.read_parquet('data/processed/statute_candidates_normalized.parquet')
    statute_id = stat.iloc[0]['id']
    print(f"Testing with statute_id: {statute_id}")

    result = tools.get_statute_content(statute_id, include_chunks=True)
    if result.success:
        print(f"✓ Success!")
        print(f"  Statute ID: {result.data['statute_id']}")
        print(f"  Provision: {result.data['provision_name']}")
        print(f"  Full text length: {len(result.data['full_text'])} chars")
        print(f"  Chunks: {len(result.data.get('chunks', []))}")
        print(f"  Metadata: {result.metadata}")
        print(f"  Text preview: {result.data['full_text'][:300]}...")
    else:
        print(f"✗ Failed: {result.error}")


def test_list_statute_articles(tools):
    """Test list_statute_articles tool."""
    print("\n" + "=" * 70)
    print("TEST 4: list_statute_articles")
    print("=" * 70)

    # Test 1: List articles by statute_id
    import pandas as pd
    stat = pd.read_parquet('data/processed/statute_candidates_normalized.parquet')
    statute_id = stat.iloc[0]['id']
    print(f"\nMode 1: List articles for statute_id={statute_id}")

    result = tools.list_statute_articles(statute_id=statute_id)
    if result.success:
        print(f"  ✓ Success!")
        print(f"  Provision: {result.data['provision_name']}")
        print(f"  Articles/sections: {result.data['count']}")
        for art in result.data['articles'][:3]:
            print(f"    [{art['chunk_index']}] {art['text'][:100]}...")
    else:
        print(f"  ✗ Failed: {result.error}")

    # Test 2: Search for provisions
    print(f"\nMode 2: Search for 'Section 171 Motor Vehicles Act'")
    result = tools.list_statute_articles(search_query="Section 171 Motor Vehicles Act", top_k=10)
    if result.success:
        print(f"  ✓ Found {result.data['count']} provisions")
        for prov in result.data['provisions'][:5]:
            print(f"    {prov['statute_id']} - {prov['provision_name'][:80]} (chunks: {prov['chunk_indices']})")
    else:
        print(f"  ✗ Failed: {result.error}")


def main():
    configure_logging(log_level="INFO", log_format="console")

    print("=" * 70)
    print("TESTING LEGAL TOOLS")
    print("=" * 70)

    # Create tools instance
    tools = create_legal_tools(
        index_dir="data/indexes",
        processed_dir="data/processed",
        default_backend=RetrievalBackend.RRF,
        default_top_k=10,
    )

    # Run tests
    test_get_case_content(tools)
    test_search_statutes(tools)
    test_get_statute_content(tools)
    test_list_statute_articles(tools)

    print("\n" + "=" * 70)
    print("ALL TESTS COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()