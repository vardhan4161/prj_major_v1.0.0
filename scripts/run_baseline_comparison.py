#!/usr/bin/env python
"""
Run baseline comparison: Agentic RAG vs Standard RAG vs Closed Book.

Compares different retrieval and generation approaches.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from indian_legal_rag.config import get_settings
from indian_legal_rag.logging_config import configure_logging, get_logger
from indian_legal_rag.tools import create_legal_tools, RetrievalBackend
from indian_legal_rag.agent import create_orchestrator
from indian_legal_rag.generation import create_answer_generator
from indian_legal_rag.baselines import (
    StandardRAGBaseline,
    ClosedBookBaseline,
    BaselineType,
    run_baseline_comparison,
    print_baseline_comparison,
)

logger = get_logger(__name__)


def main():
    configure_logging(log_level="INFO", log_format="console")

    settings = get_settings()

    # Create shared components
    legal_tools = create_legal_tools(
        index_dir=settings.paths.index_dir,
        processed_dir=settings.paths.processed_data_dir,
    )

    answer_generator = create_answer_generator(legal_tools=legal_tools)
    orchestrator = create_orchestrator(
        legal_tools=legal_tools,
        answer_generator=answer_generator,
    )

    # Test questions
    questions = [
        "What is the compensation provision under Section 171 of the Motor Vehicles Act?",
        "What is the punishment for murder under Section 302 IPC?",
        "What are the Supreme Court guidelines for motor accident compensation?",
        "What is the limitation period for filing a motor accident claim?",
    ]

    print("\n" + "=" * 80)
    print("BASELINE COMPARISON: Agentic RAG vs Standard RAG vs Closed Book")
    print("=" * 80)

    # Run baselines
    baselines = [
        BaselineType.CLOSED_BOOK,
        BaselineType.STANDARD_RAG_RRF,
        BaselineType.STANDARD_RAG_BM25,
        BaselineType.STANDARD_RAG_FAISS,
        BaselineType.AGENTIC_RAG,
        BaselineType.AGENTIC_RAG_NO_CASE,
        BaselineType.AGENTIC_RAG_NO_STATUTE,
        BaselineType.AGENTIC_RAG_NO_FULL_DOC,
    ]

    results = run_baseline_comparison(
        questions=questions,
        baselines=baselines,
        legal_tools=legal_tools,
        answer_generator=answer_generator,
    )

    # Print comparison
    print_baseline_comparison(results)

    # Detailed output for each question
    print("\n" + "=" * 80)
    print("DETAILED ANSWERS")
    print("=" * 80)

    by_question = {}
    for r in results:
        if r.question not in by_question:
            by_question[r.question] = []
        by_question[r.question].append(r)

    for question, q_results in by_question.items():
        print(f"\n{'='*80}")
        print(f"QUESTION: {question}")
        print(f"{'='*80}")

        for r in q_results:
            print(f"\n--- {r.baseline_type.value} ---")
            print(f"Status: {r.answer.status.value if r.answer else 'ERROR'}")
            print(f"Time: {r.total_time_ms:.1f}ms")
            print(f"Retrieved: {r.num_retrieved}")
            print(f"Answer: {r.answer.answer[:300] if r.answer else 'ERROR'}...")

    print("\n" + "=" * 80)
    print("BASELINE COMPARISON COMPLETE")
    print("=" * 80)

    return 0


if __name__ == "__main__":
    sys.exit(main())