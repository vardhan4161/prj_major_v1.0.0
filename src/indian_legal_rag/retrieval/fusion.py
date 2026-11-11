"""
Rank fusion for Indian Legal Agentic RAG.

Implements Reciprocal Rank Fusion (RRF) and other fusion methods.
"""

from typing import Any
from dataclasses import dataclass
from collections import defaultdict

from ..logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class FusionResult:
    """Result from rank fusion."""
    doc_id: str
    score: float
    text: str
    metadata: dict[str, Any]
    source_type: str
    source_scores: dict[str, float]  # Scores from each retriever


def reciprocal_rank_fusion(
    results_lists: list[list[Any]],
    k: int = 60,
    weights: list[float] | None = None,
) -> list[FusionResult]:
    """
    Combine multiple ranked result lists using Reciprocal Rank Fusion.

    Args:
        results_lists: List of result lists from different retrievers
        k: RRF constant (default 60)
        weights: Optional weights for each retriever

    Returns:
        Fused and ranked results
    """
    if not results_lists:
        return []

    num_retrievers = len(results_lists)
    weights = weights or [1.0] * num_retrievers

    # Accumulate RRF scores per document
    doc_scores: dict[str, float] = defaultdict(float)
    doc_data: dict[str, dict] = {}

    for retriever_idx, results in enumerate(results_lists):
        weight = weights[retriever_idx]
        for rank, result in enumerate(results):
            doc_id = result.doc_id
            # RRF score: weight / (k + rank + 1)
            rrf_score = weight / (k + rank + 1)
            doc_scores[doc_id] += rrf_score

            # Store document data (use first occurrence)
            if doc_id not in doc_data:
                doc_data[doc_id] = {
                    "text": result.text,
                    "metadata": result.metadata,
                    "source_type": result.source_type,
                    "source_scores": {},
                }
            doc_data[doc_id]["source_scores"][f"retriever_{retriever_idx}"] = getattr(result, 'score', 0.0)

    # Sort by fused score
    sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)

    # Build fused results
    fused_results = []
    for doc_id, score in sorted_docs:
        data = doc_data[doc_id]
        fused_results.append(FusionResult(
            doc_id=doc_id,
            score=score,
            text=data["text"],
            metadata=data["metadata"],
            source_type=data["source_type"],
            source_scores=data["source_scores"],
        ))

    logger.info("rrf_fusion_complete", input_lists=num_retrievers, output_results=len(fused_results))
    return fused_results


def linear_fusion(
    results_lists: list[list[Any]],
    weights: list[float] | None = None,
    normalize: bool = True,
) -> list[FusionResult]:
    """
    Combine results using linear score combination.

    Args:
        results_lists: List of result lists from different retrievers
        weights: Weights for each retriever
        normalize: Whether to normalize scores per retriever

    Returns:
        Fused and ranked results
    """
    if not results_lists:
        return []

    num_retrievers = len(results_lists)
    weights = weights or [1.0] * num_retrievers

    # Collect all scores per retriever for normalization
    retriever_scores = []
    for results in results_lists:
        scores = [getattr(r, 'score', 0.0) for r in results]
        retriever_scores.append(scores)

    # Normalize scores per retriever if requested
    if normalize:
        normalized_scores = []
        for scores in retriever_scores:
            if scores:
                min_s, max_s = min(scores), max(scores)
                if max_s > min_s:
                    normalized_scores.append([(s - min_s) / (max_s - min_s) for s in scores])
                else:
                    normalized_scores.append([1.0] * len(scores))
            else:
                normalized_scores.append([])
        retriever_scores = normalized_scores

    # Accumulate weighted scores
    doc_scores: dict[str, float] = defaultdict(float)
    doc_data: dict[str, dict] = {}

    for retriever_idx, results in enumerate(results_lists):
        weight = weights[retriever_idx]
        scores = retriever_scores[retriever_idx]
        for rank, result in enumerate(results):
            doc_id = result.doc_id
            doc_scores[doc_id] += weight * scores[rank]

            if doc_id not in doc_data:
                doc_data[doc_id] = {
                    "text": result.text,
                    "metadata": result.metadata,
                    "source_type": result.source_type,
                    "source_scores": {},
                }
            doc_data[doc_id]["source_scores"][f"retriever_{retriever_idx}"] = scores[rank]

    sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)

    fused_results = []
    for doc_id, score in sorted_docs:
        data = doc_data[doc_id]
        fused_results.append(FusionResult(
            doc_id=doc_id,
            score=score,
            text=data["text"],
            metadata=data["metadata"],
            source_type=data["source_type"],
            source_scores=data["source_scores"],
        ))

    return fused_results


def max_fusion(
    results_lists: list[list[Any]],
) -> list[FusionResult]:
    """
    Combine results by taking maximum score across retrievers.

    Args:
        results_lists: List of result lists from different retrievers

    Returns:
        Fused and ranked results
    """
    if not results_lists:
        return []

    doc_scores: dict[str, float] = defaultdict(float)
    doc_data: dict[str, dict] = {}

    for retriever_idx, results in enumerate(results_lists):
        for result in results:
            doc_id = result.doc_id
            score = getattr(result, 'score', 0.0)
            doc_scores[doc_id] = max(doc_scores[doc_id], score)

            if doc_id not in doc_data:
                doc_data[doc_id] = {
                    "text": result.text,
                    "metadata": result.metadata,
                    "source_type": result.source_type,
                    "source_scores": {},
                }
            doc_data[doc_id]["source_scores"][f"retriever_{retriever_idx}"] = score

    sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)

    fused_results = []
    for doc_id, score in sorted_docs:
        data = doc_data[doc_id]
        fused_results.append(FusionResult(
            doc_id=doc_id,
            score=score,
            text=data["text"],
            metadata=data["metadata"],
            source_type=data["source_type"],
            source_scores=data["source_scores"],
        ))

    return fused_results


class RankFuser:
    """Configurable rank fusion."""

    def __init__(
        self,
        method: str = "rrf",  # rrf, linear, max
        rrf_k: int = 60,
        weights: list[float] | None = None,
    ):
        self.method = method
        self.rrf_k = rrf_k
        self.weights = weights

    def fuse(self, results_lists: list[list[Any]]) -> list[FusionResult]:
        """Fuse multiple result lists."""
        if self.method == "rrf":
            return reciprocal_rank_fusion(results_lists, k=self.rrf_k, weights=self.weights)
        elif self.method == "linear":
            return linear_fusion(results_lists, weights=self.weights)
        elif self.method == "max":
            return max_fusion(results_lists)
        else:
            raise ValueError(f"Unknown fusion method: {self.method}")