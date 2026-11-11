#!/usr/bin/env python
"""
Run free-tier LLM evaluation for the Indian Legal Agentic RAG system.

This script evaluates three methods using the same held-out questions:
1. Closed-Book QA
2. Standard RAG
3. Agentic RAG

REQUIRES EXPLICIT CONFIRMATION: Use --confirm flag to proceed.
"""

import sys
import argparse
import yaml
import json
from pathlib import Path
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from indian_legal_rag.config import get_settings
from indian_legal_rag.logging_config import configure_logging, get_logger
from indian_legal_rag.tools import create_legal_tools
from indian_legal_rag.agent import create_orchestrator
from indian_legal_rag.generation import create_answer_generator
from indian_legal_rag.baselines import (
    StandardRAGBaseline,
    ClosedBookBaseline,
    BaselineType,
    run_baseline_comparison,
)
from indian_legal_rag.evaluation import (
    AgenticEvaluator,
    run_full_evaluation,
    print_evaluation_summary,
)

logger = get_logger(__name__)


def load_eval_config(config_path: str) -> dict:
    """Load evaluation configuration from YAML."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def print_eval_config(config: dict):
    """Print evaluation configuration for user approval."""
    ft = config['evaluation']['free_tier']

    print("\n" + "=" * 70)
    print("FREE-TIER EVALUATION CONFIGURATION")
    print("=" * 70)
    print(f"Provider:           {ft['provider']}")
    print(f"Model:              {ft['model']}")
    print(f"Free-tier only:     {ft['free_tier_only']}")
    print(f"Max cases:          {ft['max_cases']}")
    print(f"Questions file:     {ft['questions_file']}")

    print(f"\nMethods to evaluate:")
    for method in config['evaluation']['methods']:
        print(f"  - {method['name']} ({method['type']})")

    print(f"\nMetrics:")
    for metric in config['evaluation']['metrics']:
        print(f"  - {metric}")

    print(f"\nOutput directory:   {config['evaluation']['output']['dir']}")
    print(f"Separate mock:      {config['evaluation']['output']['separate_mock_results']}")
    print("=" * 70)


def validate_config(config: dict) -> bool:
    """Validate evaluation configuration."""
    ft = config['evaluation']['free_tier']

    if not ft.get('provider'):
        print("❌ Error: provider not set in evaluation config")
        return False

    if not ft.get('model'):
        print("❌ Error: model not set in evaluation config")
        return False

    if not ft.get('free_tier_only', True):
        print("❌ Error: free_tier_only must be true for this evaluation")
        return False

    # Validate provider is in free-tier allowlist
    from indian_legal_rag.llm import FREE_TIER_MODELS
    provider = ft['provider'].lower()
    model = ft['model']

    if provider not in FREE_TIER_MODELS:
        print(f"❌ Error: Provider '{provider}' not in free-tier allowlist")
        return False

    if model not in FREE_TIER_MODELS[provider]:
        print(f"❌ Error: Model '{model}' not in free-tier allowlist for {provider}")
        print(f"   Allowed: {FREE_TIER_MODELS[provider]}")
        return False

    return True


def run_evaluation(config: dict, confirm: bool = False):
    """Run the evaluation with the given configuration."""
    ft = config['evaluation']['free_tier']

    if not confirm:
        print("\n" + "=" * 70)
        print("⚠️  CONFIRMATION REQUIRED")
        print("=" * 70)
        print("This will make REAL API calls to the provider for each question.")
        print(f"Max cases: {ft['max_cases']}")
        print(f"Methods: 3 (closed_book, standard_rag, agentic_rag)")
        print(f"Estimated API calls: ~{ft['max_cases'] * 3 * 5} (varies by method)")
        print("Re-run with --confirm to proceed.")
        print("=" * 70)
        return None

    # Final confirmation
    print("\n" + "=" * 70)
    print("FINAL CONFIRMATION")
    print("=" * 70)
    print("This will execute the full evaluation with REAL API calls.")
    print("Each question will be processed by all three methods.")
    print("Press Ctrl+C to cancel, or Enter to continue...")
    input()

    # Configure settings for the evaluation
    from indian_legal_rag.config import get_settings
    settings = get_settings()

    # Override settings with evaluation config
    settings.llm.provider = ft['provider']
    settings.llm.model = ft['model']
    settings.llm.free_tier_only = True
    settings.llm.explicit_provider = ft['provider']
    settings.llm.explicit_model = ft['model']

    # Create legal tools
    legal_tools = create_legal_tools(
        index_dir=settings.paths.index_dir,
        processed_dir=settings.paths.processed_data_dir,
    )

    # Create answer generator
    answer_generator = create_answer_generator(legal_tools=legal_tools)

    # Run baselines
    baselines = [
        BaselineType.CLOSED_BOOK,
        BaselineType.STANDARD_RAG_RRF,
        BaselineType.AGENTIC_RAG,
    ]

    print("\n🚀 Running evaluation...")

    # Run evaluation
    report = run_full_evaluation(
        dev_queries_path=ft['questions_file'],
        legal_tools=legal_tools,
        output_path=f"{config['evaluation']['output']['dir']}/evaluation_{ft['provider']}_{ft['model']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
        max_cases=ft['max_cases'],
        baselines=baselines,
    )

    # Print summary
    print_evaluation_summary(report)

    return report


def main():
    parser = argparse.ArgumentParser(description="Run free-tier LLM evaluation")
    parser.add_argument("--config", default="config/evaluation_free_tier.yaml", help="Evaluation config file")
    parser.add_argument("--confirm", action="store_true", help="Confirm and execute the evaluation")
    parser.add_argument("--list-only", action="store_true", help="Only print configuration")

    args = parser.parse_args()

    # Load config
    config = load_eval_config(args.config)

    # Print config
    print_eval_config(config)

    if args.list_only:
        return 0

    # Validate config
    if not validate_config(config):
        return 1

    # Run evaluation
    report = run_evaluation(config, confirm=args.confirm)

    if report is None:
        return 0

    print("\n✅ Evaluation completed successfully!")
    return 0


if __name__ == "__main__":
    sys.exit(main())