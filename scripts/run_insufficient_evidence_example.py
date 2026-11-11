#!/usr/bin/env python
"""
Run Agentic RAG example showing INSUFFICIENT_EVIDENCE handling.

Demonstrates how the system handles questions with insufficient evidence.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from indian_legal_rag.config import get_settings
from indian_legal_rag.logging_config import configure_logging, get_logger
from indian_legal_rag.tools import create_legal_tools
from indian_legal_rag.agent import create_orchestrator
from indian_legal_rag.generation import create_answer_generator

logger = get_logger(__name__)


def main():
    configure_logging(log_level="INFO", log_format="console")

    settings = get_settings()

    legal_tools = create_legal_tools(
        index_dir=settings.paths.index_dir,
        processed_dir=settings.paths.processed_data_dir,
    )

    answer_generator = create_answer_generator(legal_tools=legal_tools)
    orchestrator = create_orchestrator(
        legal_tools=legal_tools,
        answer_generator=answer_generator,
    )

    # Questions designed to trigger INSUFFICIENT_EVIDENCE
    questions = [
        "What is the legal procedure for registering a trademark in Mars colony?",  # Out of scope
        "What does Section 99999 of the Indian Penal Code say about time travel?",  # Non-existent section
        "What is the Supreme Court judgment in the case of XYZ vs ABC (2030) on quantum computing patents?",  # Future case
        "Explain the provisions of the Non-Existent Act 2025 regarding AI personhood.",  # Non-existent act
        "What are the procedural requirements for filing a case in the Galactic Court of Justice?",  # Out of jurisdiction
    ]

    print("\n" + "=" * 80)
    print("INSUFFICIENT_EVIDENCE EXAMPLES")
    print("=" * 80)

    for i, question in enumerate(questions, 1):
        print(f"\n{'='*80}")
        print(f"QUESTION {i}: {question}")
        print(f"{'='*80}")

        answer = orchestrator.answer_question(question)

        print(f"\nSTATUS: {answer.status.value}")
        print(f"EVIDENCE STRENGTH: {answer.evidence_strength.value}")
        print(f"TOOL CALLS: {len(answer.tool_trace)}")

        print(f"\n--- ANSWER ---")
        print(answer.answer)

        print(f"\n--- TOOL TRACE ---")
        for tc in answer.tool_trace:
            print(f"  [{tc['iteration']}] {tc['tool_name']}({tc['arguments']}) -> {tc['status']}")
            if tc['result_summary']:
                print(f"      Result: {tc['result_summary']}")

    print("\n" + "=" * 80)
    print("INSUFFICIENT_EVIDENCE EXAMPLES COMPLETE")
    print("=" * 80)

    return 0


if __name__ == "__main__":
    sys.exit(main())