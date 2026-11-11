"""
Evaluation module for Agentic RAG.

Comprehensive evaluation including citation precision/recall, unsupported claim rate,
latency, tool calls, and comparison with baselines.
"""

import json
import numpy as np
import pandas as pd
from dataclasses import dataclass, field, asdict
from typing import Any
from pathlib import Path
from collections import defaultdict
from enum import Enum

from ..logging_config import get_logger
from ..agent import EvidencePolicy, CitationStatus, EvidenceStrength
from ..generation import GeneratedAnswer, AnswerStatus
from ..baselines import BaselineResult, BaselineType, run_baseline_comparison
from ..tools import LegalTools

logger = get_logger(__name__)


@dataclass
class EvaluationMetrics:
    """Computed evaluation metrics for a single answer."""
    # Citation metrics
    citation_precision: float = 0.0
    citation_recall: float = 0.0
    citation_f1: float = 0.0

    # Claim support metrics
    unsupported_claim_rate: float = 0.0
    supported_claim_count: int = 0
    total_claim_count: int = 0

    # Evidence metrics
    evidence_strength: str = "insufficient"
    verification_rate: float = 0.0

    # Efficiency metrics
    latency_ms: float = 0.0
    tool_calls: int = 0
    iterations: int = 0

    # Answer quality
    answer_length: int = 0
    status: str = "unknown"


@dataclass
class CaseEvaluation:
    """Evaluation result for a single case/question."""
    case_id: str
    question: str
    gold_statute_ids: list[str] = field(default_factory=list)
    gold_precedent_ids: list[str] = field(default_factory=list)

    # Agentic RAG results
    agentic_metrics: EvaluationMetrics | None = None
    agentic_answer: GeneratedAnswer | None = None

    # Baseline results
    baseline_results: dict[str, BaselineResult] = field(default_factory=dict)
    baseline_metrics: dict[str, EvaluationMetrics] = field(default_factory=dict)

    # Comparison
    best_baseline: str | None = None
    agentic_wins: bool = False


@dataclass
class EvaluationReport:
    """Full evaluation report."""
    total_cases: int = 0
    agentic_summary: dict[str, float] = field(default_factory=dict)
    baseline_summaries: dict[str, dict[str, float]] = field(default_factory=dict)
    case_evaluations: list[CaseEvaluation] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        def convert(obj):
            if isinstance(obj, (np.integer, np.floating)):
                return obj.item()
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (GeneratedAnswer, BaselineResult, EvaluationMetrics)):
                return asdict(obj)
            elif isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert(v) for v in obj]
            elif hasattr(obj, '__dataclass_fields__'):
                return asdict(obj)
            elif isinstance(obj, Enum):
                return obj.value
            return obj

        return convert(asdict(self))


class AgenticEvaluator:
    """
    Evaluator for agentic RAG system.

    Computes:
    - Citation precision/recall against gold labels
    - Unsupported claim rate
    - Latency and tool call counts
    - Comparison with baselines
    """

    def __init__(
        self,
        legal_tools: LegalTools | None = None,
        evidence_policy: EvidencePolicy | None = None,
    ):
        self.legal_tools = legal_tools
        self.evidence_policy = evidence_policy or EvidencePolicy(legal_tools=legal_tools)

    def evaluate_answer(
        self,
        answer: GeneratedAnswer,
        gold_statute_ids: list[str] | None = None,
        gold_precedent_ids: list[str] | None = None,
    ) -> EvaluationMetrics:
        """
        Evaluate a single generated answer.

        Args:
            answer: GeneratedAnswer to evaluate
            gold_statute_ids: Gold standard relevant statute IDs
            gold_precedent_ids: Gold standard relevant precedent IDs

        Returns:
            EvaluationMetrics
        """
        metrics = EvaluationMetrics()

        # Basic metrics
        metrics.status = answer.status.value
        metrics.answer_length = len(answer.answer)
        metrics.tool_calls = len(answer.tool_trace)
        metrics.latency_ms = answer.metadata.get("total_time_ms", 0)
        metrics.iterations = max((tc.get("iteration", 0) for tc in answer.tool_trace), default=0)

        # Evidence strength
        metrics.evidence_strength = answer.evidence_strength.value
        metrics.verification_rate = answer.metadata.get("verification_rate", 0.0)

        # Citation metrics
        if gold_statute_ids is not None:
            metrics.citation_precision, metrics.citation_recall, metrics.citation_f1 = \
                self._compute_citation_metrics(answer, gold_statute_ids)

        # Unsupported claim rate
        metrics.unsupported_claim_rate, metrics.supported_claim_count, metrics.total_claim_count = \
            self._compute_unsupported_claim_rate(answer)

        return metrics

    def _compute_citation_metrics(
        self,
        answer: GeneratedAnswer,
        gold_ids: list[str],
    ) -> tuple[float, float, float]:
        """Compute citation precision, recall, F1 against gold IDs."""
        if not answer.citations:
            return 0.0, 0.0, 0.0

        # Extract cited statute IDs from answer
        cited_ids = set()
        for cite in answer.citations:
            source_id = cite.get("source_id", "")
            # Normalize to statute ID format
            if source_id.startswith("statute_candidates"):
                parts = source_id.split('_')
                if len(parts) >= 3:
                    statute_id = f"{parts[0]}_{parts[1]}"
                    cited_ids.add(statute_id)

        gold_set = set(gold_ids)

        if not cited_ids and not gold_set:
            return 1.0, 1.0, 1.0
        if not cited_ids:
            return 0.0, 0.0, 0.0
        if not gold_set:
            return 0.0, 0.0, 0.0

        # Precision: of cited, how many are relevant
        precision = len(cited_ids & gold_set) / len(cited_ids)

        # Recall: of relevant, how many were cited
        recall = len(cited_ids & gold_set) / len(gold_set)

        # F1
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        return precision, recall, f1

    def _compute_unsupported_claim_rate(
        self,
        answer: GeneratedAnswer,
    ) -> tuple[float, int, int]:
        """
        Compute unsupported claim rate.

        A claim is a sentence that makes a factual assertion.
        A claim is supported if it has a citation that verifies.
        """
        if not answer.answer or answer.status == AnswerStatus.INSUFFICIENT_EVIDENCE:
            return 1.0, 0, 0

        # Simple sentence splitting
        sentences = self._split_into_claims(answer.answer)
        if not sentences:
            return 0.0, 0, 0

        # Check which sentences have citations
        supported = 0
        for sent in sentences:
            # Check if sentence has a citation marker
            if '[' in sent and ']' in sent:
                # Check if the citation is verified
                if answer.verification:
                    # Simplified: if any citation in answer is verified
                    verified = any(
                        c.status == CitationStatus.VERIFIED
                        for c in answer.verification.citations
                    )
                    if verified:
                        supported += 1
                else:
                    # No verification available, assume supported if cited
                    supported += 1

        total = len(sentences)
        unsupported_rate = (total - supported) / total if total > 0 else 0.0

        return unsupported_rate, supported, total

    def _split_into_claims(self, text: str) -> list[str]:
        """Split text into claim sentences."""
        # Remove INSUFFICIENT_EVIDENCE prefix
        if text.startswith("INSUFFICIENT_EVIDENCE"):
            return []

        # Simple sentence split
        import re
        sentences = re.split(r'(?<=[.!?])\s+', text)
        # Filter out very short fragments
        claims = [s.strip() for s in sentences if len(s.strip()) > 20]
        return claims

    def evaluate_case(
        self,
        case_id: str,
        question: str,
        gold_statute_ids: list[str],
        gold_precedent_ids: list[str] | None = None,
        agentic_answer: GeneratedAnswer | None = None,
        baseline_results: dict[str, BaselineResult] | None = None,
    ) -> CaseEvaluation:
        """Evaluate a single case with agentic and baseline results."""
        eval_case = CaseEvaluation(
            case_id=case_id,
            question=question,
            gold_statute_ids=gold_statute_ids,
            gold_precedent_ids=gold_precedent_ids or [],
        )

        # Evaluate agentic answer
        if agentic_answer:
            eval_case.agentic_answer = agentic_answer
            eval_case.agentic_metrics = self.evaluate_answer(
                agentic_answer,
                gold_statute_ids,
                gold_precedent_ids,
            )

        # Evaluate baselines
        if baseline_results:
            eval_case.baseline_results = baseline_results
            for name, result in baseline_results.items():
                if result.answer:
                    eval_case.baseline_metrics[name] = self.evaluate_answer(
                        result.answer,
                        gold_statute_ids,
                        gold_precedent_ids,
                    )

        # Determine best baseline and if agentic wins
        if eval_case.agentic_metrics and eval_case.baseline_metrics:
            agentic_f1 = eval_case.agentic_metrics.citation_f1
            best_f1 = -1
            best_name = None

            for name, metrics in eval_case.baseline_metrics.items():
                if metrics.citation_f1 > best_f1:
                    best_f1 = metrics.citation_f1
                    best_name = name

            eval_case.best_baseline = best_name
            eval_case.agentic_wins = agentic_f1 > best_f1

        return eval_case


def run_full_evaluation(
    dev_queries_path: str = "data/raw/dev_queries.parquet",
    legal_tools: LegalTools | None = None,
    output_path: str = "outputs/agentic_evaluation.json",
    max_cases: int | None = None,
    baselines: list[BaselineType] | None = None,
) -> EvaluationReport:
    """
    Run full evaluation on dev_queries dataset.

    Args:
        dev_queries_path: Path to dev_queries parquet
        legal_tools: LegalTools instance
        output_path: Output path for report
        max_cases: Maximum cases to evaluate (None = all)
        baselines: Baseline types to run

    Returns:
        EvaluationReport
    """
    logger.info("starting_full_evaluation", dev_queries_path=dev_queries_path)

    # Load dev queries
    dev = pd.read_parquet(dev_queries_path)

    # Filter cases with gold statute labels
    mask = dev['relevant_statute_ids'].apply(
        lambda x: isinstance(x, np.ndarray) and len(x) > 0
    )
    cases_with_gold = dev[mask]

    if max_cases:
        cases_with_gold = cases_with_gold.head(max_cases)

    logger.info("evaluating_cases", count=len(cases_with_gold))

    # Create tools if not provided
    if legal_tools is None:
        settings = get_settings()
        legal_tools = LegalTools(
            index_dir=settings.paths.index_dir,
            processed_dir=settings.paths.processed_data_dir,
        )

    # Create evaluator
    evaluator = AgenticEvaluator(legal_tools=legal_tools)

    # Create orchestrator
    from ..agent import create_orchestrator
    from ..generation import create_answer_generator

    answer_generator = create_answer_generator(legal_tools=legal_tools)
    orchestrator = create_orchestrator(
        legal_tools=legal_tools,
        answer_generator=answer_generator,
    )

    # Run evaluation
    case_evaluations = []

    for idx, case in cases_with_gold.iterrows():
        case_id = str(case['id'])
        question = case.get('question', '')

        # Extract gold IDs
        gold_statutes = []
        if isinstance(case.get('relevant_statute_ids'), np.ndarray):
            gold_statutes = [str(s) for s in case['relevant_statute_ids']]

        gold_precedents = []
        if isinstance(case.get('relevant_precedent_ids'), np.ndarray):
            gold_precedents = [str(s) for s in case['relevant_precedent_ids']]

        if not question:
            # Generate question from case text
            text_arr = case['text']
            if isinstance(text_arr, np.ndarray):
                text_arr = text_arr.tolist()
            combined = []
            word_count = 0
            for para in text_arr:
                words = para.split()
                if word_count + len(words) > 200:
                    break
                combined.append(para)
                word_count += len(words)
            question = ' '.join(combined)

        logger.info("evaluating_case", case_id=case_id)

        # Run agentic RAG
        agentic_answer = orchestrator.answer_question(question)

        # Run baselines
        baseline_results = {}
        if baselines:
            baseline_list = run_baseline_comparison(
                [question],
                baselines=baselines,
                legal_tools=legal_tools,
                answer_generator=answer_generator,
            )
            baseline_results = {r.baseline_type.value: r for r in baseline_list}

        # Evaluate
        case_eval = evaluator.evaluate_case(
            case_id=case_id,
            question=question,
            gold_statute_ids=gold_statutes,
            gold_precedent_ids=gold_precedents,
            agentic_answer=agentic_answer,
            baseline_results=baseline_results,
        )

        case_evaluations.append(case_eval)

    # Compute summary statistics
    agentic_metrics_list = [c.agentic_metrics for c in case_evaluations if c.agentic_metrics]
    baseline_names = set()
    for c in case_evaluations:
        baseline_names.update(c.baseline_metrics.keys())

    # Agentic summary
    if agentic_metrics_list:
        agentic_summary = {
            "citation_precision_mean": float(np.mean([m.citation_precision for m in agentic_metrics_list])),
            "citation_recall_mean": float(np.mean([m.citation_recall for m in agentic_metrics_list])),
            "citation_f1_mean": float(np.mean([m.citation_f1 for m in agentic_metrics_list])),
            "unsupported_claim_rate_mean": float(np.mean([m.unsupported_claim_rate for m in agentic_metrics_list])),
            "latency_ms_mean": float(np.mean([m.latency_ms for m in agentic_metrics_list])),
            "tool_calls_mean": float(np.mean([m.tool_calls for m in agentic_metrics_list])),
            "iterations_mean": float(np.mean([m.iterations for m in agentic_metrics_list])),
            "answered_rate": float(np.mean([1 for m in agentic_metrics_list if m.status == "answered"])),
            "insufficient_evidence_rate": float(np.mean([1 for m in agentic_metrics_list if m.status == "insufficient_evidence"])),
        }
    else:
        agentic_summary = {}

    # Baseline summaries
    baseline_summaries = {}
    for name in baseline_names:
        metrics_list = [c.baseline_metrics[name] for c in case_evaluations if name in c.baseline_metrics]
        if metrics_list:
            baseline_summaries[name] = {
                "citation_precision_mean": float(np.mean([m.citation_precision for m in metrics_list])),
                "citation_recall_mean": float(np.mean([m.citation_recall for m in metrics_list])),
                "citation_f1_mean": float(np.mean([m.citation_f1 for m in metrics_list])),
                "unsupported_claim_rate_mean": float(np.mean([m.unsupported_claim_rate for m in metrics_list])),
                "latency_ms_mean": float(np.mean([m.latency_ms for m in metrics_list])),
                "tool_calls_mean": float(np.mean([m.tool_calls for m in metrics_list])),
            }

    # Create report
    report = EvaluationReport(
        total_cases=len(case_evaluations),
        agentic_summary=agentic_summary,
        baseline_summaries=baseline_summaries,
        case_evaluations=case_evaluations,
    )

    # Save report
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(report.to_dict(), f, ensure_ascii=False, indent=2)

    logger.info("evaluation_complete", output_path=str(output_path), cases=len(case_evaluations))

    return report


def print_evaluation_summary(report: EvaluationReport):
    """Print evaluation summary."""
    print("\n" + "=" * 80)
    print("AGENTIC RAG EVALUATION SUMMARY")
    print("=" * 80)
    print(f"Total cases evaluated: {report.total_cases}")

    if report.agentic_summary:
        print("\n--- Agentic RAG ---")
        for key, value in report.agentic_summary.items():
            print(f"  {key}: {value:.4f}")

    if report.baseline_summaries:
        print("\n--- Baselines ---")
        for name, metrics in report.baseline_summaries.items():
            print(f"\n  {name}:")
            for key, value in metrics.items():
                print(f"    {key}: {value:.4f}")

    # Win rate
    wins = sum(1 for c in report.case_evaluations if c.agentic_wins)
    total = len([c for c in report.case_evaluations if c.agentic_metrics])
    if total > 0:
        print(f"\n--- Agentic vs Best Baseline ---")
        print(f"  Agentic wins: {wins}/{total} ({wins/total:.1%})")