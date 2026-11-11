#!/usr/bin/env python
"""
Run Agentic RAG on a legal question.

End-to-end example demonstrating the complete agentic RAG pipeline.
"""

import sys
from pathlib import Path

# Load .env into os.environ
from dotenv import load_dotenv
load_dotenv()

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

    # Get settings
    settings = get_settings()

    # Create legal tools
    logger.info("creating_legal_tools")
    legal_tools = create_legal_tools(
        index_dir=settings.paths.index_dir,
        processed_dir=settings.paths.processed_data_dir,
    )

    # Create answer generator
    logger.info("creating_answer_generator")
    answer_generator = create_answer_generator(legal_tools=legal_tools)

    # Create orchestrator
    logger.info("creating_orchestrator")
    orchestrator = create_orchestrator(
        legal_tools=legal_tools,
        answer_generator=answer_generator,
    )

    # Example questions
    questions = [
        "What is the provision for compensation under Section 171 of the Motor Vehicles Act?",
        "What are the Supreme Court guidelines for granting compensation in motor accident cases?",
        "Section 302 IPC punishment for murder - what is the maximum penalty?",
        "What is the limitation period for filing a motor accident claim?",
        "Can a claimant claim interest on motor accident compensation?",
    ]

    print("\n" + "=" * 80)
    print("AGENTIC RAG DEMONSTRATION")
    print("=" * 80)

    for i, question in enumerate(questions, 1):
        print(f"\n{'='*80}")
        print(f"QUESTION {i}: {question}")
        print(f"{'='*80}")

        # Run agentic RAG
        answer = orchestrator.answer_question(question)

        # Print results
        print(f"\nSTATUS: {answer.status.value}")
        print(f"EVIDENCE STRENGTH: {answer.evidence_strength.value}")
        print(f"TOOL CALLS: {len(answer.tool_trace)}")
        print(f"CITATIONS: {len(answer.citations)}")

        if answer.verification:
            print(f"VERIFICATION RATE: {answer.verification.verification_rate:.1%}")
            print(f"VERIFIED CITATIONS: {answer.verification.verified_count}/{answer.verification.total_count}")

        print(f"\n--- ANSWER ---")
        print(answer.answer)

        print(f"\n--- TOOL TRACE ---")
        for tc in answer.tool_trace:
            print(f"  [{tc['iteration']}] {tc['tool_name']}({tc['arguments']}) -> {tc['status']} ({tc['execution_time_ms']:.1f}ms)")
            if tc['result_summary']:
                print(f"      Result: {tc['result_summary']}")

        print(f"\n--- CITATIONS ---")
        for cite in answer.citations:
            print(f"  [{cite['source_id']}] {cite.get('claim', '')[:80]}...")

    print("\n" + "=" * 80)
    print("DEMONSTRATION COMPLETE")
    print("=" * 80)

    return 0


if __name__ == "__main__":
    sys.exit(main())