#!/usr/bin/env python
"""
Controlled Baseline Comparison - Task 4 of Validation Protocol.

Compares Closed-book, Standard RAG, and Agentic RAG on the same questions
using the same corpus, with proper evaluation metrics.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np

from indian_legal_rag.config import get_settings
from indian_legal_rag.logging_config import configure_logging, get_logger
from indian_legal_rag.tools import create_legal_tools
from indian_legal_rag.agent import create_orchestrator, OrchestratorConfig
from indian_legal_rag.generation import create_answer_generator
from indian_legal_rag.baselines import (
    StandardRAGBaseline,
    ClosedBookBaseline,
    BaselineType,
    run_baseline_comparison,
)
from indian_legal_rag.llm import MockLLMProvider
from indian_legal_rag.evaluation import AgenticEvaluator

logger = get_logger(__name__)


def load_test_questions(dev_queries_path: str, max_questions: int = 10) -> list[dict]:
    """Load test questions from dev_queries with gold labels."""
    df = pd.read_parquet(dev_queries_path)
    questions = []

    for idx, row in df.head(max_questions).iterrows():
        # The question is the first 200 words of the judgment text
        text = str(row.get('text', ''))
        question = ' '.join(text.split()[:200])

        # Extract gold statute IDs
        gold_statute_ids = []
        if 'relevant_statute_ids' in row and isinstance(row['relevant_statute_ids'], np.ndarray):
            gold_statute_ids = [str(x) for x in row['relevant_statute_ids']]
        elif 'relevant_statutes' in row and isinstance(row['relevant_statutes'], np.ndarray):
            gold_statute_ids = [str(x) for x in row['relevant_statutes']]

        questions.append({
            'case_id': str(row.get('id', f'case_{idx}')),
            'question': question,
            'gold_statute_ids': gold_statute_ids,
            'gold_precedent_ids': [],  # Not available in current data
        })

    return questions


def evaluate_baseline_on_questions(
    baseline,
    questions: list[dict],
    evaluator: AgenticEvaluator,
    baseline_name: str,
) -> list[dict]:
    """Evaluate a single baseline on all questions."""
    results = []

    for q in questions:
        print(f"  Evaluating {baseline_name} on case {q['case_id']}...")

        # Run baseline
        result = baseline.answer_question(q['question'])

        # Convert BaselineResult to GeneratedAnswer for evaluation
        # The baseline returns a BaselineResult with an 'answer' field that's a GeneratedAnswer
        if hasattr(result, 'answer') and hasattr(result.answer, 'status'):
            # Standard RAG baseline returns BaselineResult with GeneratedAnswer inside
            generated_answer = result.answer
        else:
            # Agentic orchestrator returns GeneratedAnswer directly
            generated_answer = result

        # Evaluate
        metrics = evaluator.evaluate_answer(
            answer=generated_answer,
            gold_statute_ids=q['gold_statute_ids'],
            gold_precedent_ids=q['gold_precedent_ids'],
        )

        results.append({
            'case_id': q['case_id'],
            'baseline': baseline_name,
            'question': q['question'][:100],
            'answer': generated_answer.answer[:500] if generated_answer.answer else '',
            'status': generated_answer.status.value if hasattr(generated_answer, 'status') else 'unknown',
            'citation_precision': metrics.citation_precision,
            'citation_recall': metrics.citation_recall,
            'citation_f1': metrics.citation_f1,
            'unsupported_claim_rate': metrics.unsupported_claim_rate,
            'latency_ms': metrics.latency_ms,
            'tool_calls': metrics.tool_calls,
            'gold_statute_count': len(q['gold_statute_ids']),
        })

    return results


def run_controlled_comparison():
    """Run controlled baseline comparison."""
    configure_logging(log_level="INFO", log_format="console")

    settings = get_settings()

    # Create shared legal tools
    legal_tools = create_legal_tools(
        index_dir=settings.paths.index_dir,
        processed_dir=settings.paths.processed_data_dir,
    )

    # Create mock LLM for consistent testing
    mock_llm = MockLLMProvider()

    # Create answer generator
    answer_generator = create_answer_generator(
        legal_tools=legal_tools,
        llm_provider=mock_llm,
    )

    # Load test questions (same for all baselines)
    questions = load_test_questions(
        "data/raw/dev_queries.parquet",
        max_questions=10,
    )

    print(f"\nLoaded {len(questions)} test questions with gold labels")
    for q in questions:
        print(f"  Case {q['case_id']}: {len(q['gold_statute_ids'])} gold statutes")

    # Create evaluator
    evaluator = AgenticEvaluator(legal_tools=legal_tools)

    # Create baselines
    print("\n" + "="*80)
    print("CREATING BASELINES")
    print("="*80)

    from indian_legal_rag.tools import RetrievalBackend

    baselines = {
        'closed_book': ClosedBookBaseline(),
        'standard_rag_bm25': StandardRAGBaseline(
            legal_tools=legal_tools,
            answer_generator=answer_generator,
            default_backend=RetrievalBackend.BM25,
        ),
        'standard_rag_faiss': StandardRAGBaseline(
            legal_tools=legal_tools,
            answer_generator=answer_generator,
            default_backend=RetrievalBackend.FAISS,
        ),
        'standard_rag_rrf': StandardRAGBaseline(
            legal_tools=legal_tools,
            answer_generator=answer_generator,
            default_backend=RetrievalBackend.RRF,
        ),
        'agentic_rag': create_orchestrator(
            legal_tools=legal_tools,
            answer_generator=answer_generator,
        ),
        'agentic_rag_no_case': create_orchestrator(
            legal_tools=legal_tools,
            answer_generator=answer_generator,
            enable_case_tools=False,
        ),
        'agentic_rag_no_statute': create_orchestrator(
            legal_tools=legal_tools,
            answer_generator=answer_generator,
            enable_statute_tools=False,
        ),
    }

    # Evaluate each baseline
    all_results = []

    for name, baseline in baselines.items():
        print(f"\n{'='*80}")
        print(f"EVALUATING: {name.upper()}")
        print(f"{'='*80}")

        results = evaluate_baseline_on_questions(
            baseline, questions, evaluator, name
        )
        all_results.extend(results)

    # Aggregate results
    print("\n" + "="*80)
    print("AGGREGATE RESULTS")
    print("="*80)

    df = pd.DataFrame(all_results)

    for baseline_name in df['baseline'].unique():
        subset = df[df['baseline'] == baseline_name]
        print(f"\n--- {baseline_name} ---")
        print(f"  Cases: {len(subset)}")
        print(f"  Citation Precision: {subset['citation_precision'].mean():.4f}")
        print(f"  Citation Recall: {subset['citation_recall'].mean():.4f}")
        print(f"  Citation F1: {subset['citation_f1'].mean():.4f}")
        print(f"  Unsupported Claim Rate: {subset['unsupported_claim_rate'].mean():.4f}")
        print(f"  Latency (ms): {subset['latency_ms'].mean():.1f}")
        print(f"  Tool Calls: {subset['tool_calls'].mean():.1f}")

    # Save detailed results
    output_path = Path("outputs/evaluations/controlled_baseline_comparison.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert numpy types for JSON
    def convert(obj):
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(v) for v in obj]
        return obj

    import json
    with open(output_path, 'w') as f:
        json.dump(convert(all_results), f, indent=2, ensure_ascii=False)

    print(f"\nDetailed results saved to: {output_path}")

    # Create summary table
    summary = []
    for baseline_name in df['baseline'].unique():
        subset = df[df['baseline'] == baseline_name]
        summary.append({
            'baseline': baseline_name,
            'citation_precision_mean': subset['citation_precision'].mean(),
            'citation_recall_mean': subset['citation_recall'].mean(),
            'citation_f1_mean': subset['citation_f1'].mean(),
            'unsupported_claim_rate_mean': subset['unsupported_claim_rate'].mean(),
            'latency_ms_mean': subset['latency_ms'].mean(),
            'tool_calls_mean': subset['tool_calls'].mean(),
        })

    summary_df = pd.DataFrame(summary)
    summary_path = Path("outputs/evaluations/controlled_baseline_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"Summary saved to: {summary_path}")

    print("\n" + "="*80)
    print("CONTROLLED BASELINE COMPARISON COMPLETE")
    print("="*80)

    return all_results


def main():
    print("="*80)
    print("CONTROLLED BASELINE COMPARISON")
    print("Task 4: Same questions, same corpus, multiple baselines")
    print("="*80)

    try:
        run_controlled_comparison()
        return 0
    except Exception as e:
        logger.error("comparison_failed", error=str(e))
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())