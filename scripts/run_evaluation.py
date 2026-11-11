#!/usr/bin/env python
"""
Run full evaluation of Agentic RAG system.

Evaluates on dev_queries dataset with gold labels.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from indian_legal_rag.config import get_settings
from indian_legal_rag.logging_config import configure_logging, get_logger
from indian_legal_rag.tools import create_legal_tools
from indian_legal_rag.evaluation import (
    run_full_evaluation,
    print_evaluation_summary,
)
from indian_legal_rag.baselines import BaselineType

logger = get_logger(__name__)


def main():
    configure_logging(log_level="INFO", log_format="console")

    settings = get_settings()

    # Create legal tools
    legal_tools = create_legal_tools(
        index_dir=settings.paths.index_dir,
        processed_dir=settings.paths.processed_data_dir,
    )

    # Define baselines to run
    baselines = [
        BaselineType.CLOSED_BOOK,
        BaselineType.STANDARD_RAG_RRF,
        BaselineType.AGENTIC_RAG,
    ]

    print("\n" + "=" * 80)
    print("FULL AGENTIC RAG EVALUATION")
    print("=" * 80)

    # Run evaluation (limit to 20 cases for quick test)
    report = run_full_evaluation(
        dev_queries_path="data/raw/dev_queries.parquet",
        legal_tools=legal_tools,
        output_path="outputs/agentic_evaluation.json",
        max_cases=20,  # Limit for quick test
        baselines=baselines,
    )

    # Print summary
    print_evaluation_summary(report)

    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE")
    print("=" * 80)
    print(f"Report saved to: outputs/agentic_evaluation.json")

    return 0


if __name__ == "__main__":
    sys.exit(main())