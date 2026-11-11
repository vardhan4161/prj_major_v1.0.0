"""
Baselines module for Indian Legal Agentic RAG.
"""

from .standard_rag import (
    StandardRAGBaseline,
    ClosedBookBaseline,
    BaselineType,
    BaselineResult,
    run_baseline_comparison,
    print_baseline_comparison,
    quick_baseline,
)

__all__ = [
    "StandardRAGBaseline",
    "ClosedBookBaseline",
    "BaselineType",
    "BaselineResult",
    "run_baseline_comparison",
    "print_baseline_comparison",
    "quick_baseline",
]