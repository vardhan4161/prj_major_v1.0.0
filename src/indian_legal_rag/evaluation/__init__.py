"""
Evaluation module for Indian Legal Agentic RAG.
"""

from .agentic_eval import (
    AgenticEvaluator,
    EvaluationMetrics,
    CaseEvaluation,
    EvaluationReport,
    run_full_evaluation,
    print_evaluation_summary,
)

__all__ = [
    "AgenticEvaluator",
    "EvaluationMetrics",
    "CaseEvaluation",
    "EvaluationReport",
    "run_full_evaluation",
    "print_evaluation_summary",
]