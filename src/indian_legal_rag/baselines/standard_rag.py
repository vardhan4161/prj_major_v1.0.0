"""
Standard RAG Baseline for Indian Legal Agentic RAG.

Fixed pipeline without iterative tool selection for comparison with agentic RAG.
"""

import time
from dataclasses import dataclass, field
from typing import Any
from enum import Enum

from ..config import get_settings
from ..logging_config import get_logger
from ..tools import LegalTools, ToolResult, RetrievalBackend
from ..generation import AnswerGenerator, GeneratedAnswer, AnswerStatus
from ..agent import EvidencePolicy

logger = get_logger(__name__)


class BaselineType(Enum):
    """Types of baselines."""
    CLOSED_BOOK = "closed_book"
    STANDARD_RAG = "standard_rag"
    STANDARD_RAG_BM25 = "standard_rag_bm25"
    STANDARD_RAG_FAISS = "standard_rag_faiss"
    STANDARD_RAG_RRF = "standard_rag_rrf"
    AGENTIC_RAG = "agentic_rag"
    AGENTIC_RAG_NO_CASE = "agentic_rag_no_case"
    AGENTIC_RAG_NO_STATUTE = "agentic_rag_no_statute"
    AGENTIC_RAG_NO_FULL_DOC = "agentic_rag_no_full_doc"


@dataclass
class BaselineResult:
    """Result from a baseline run."""
    baseline_type: BaselineType
    question: str
    answer: GeneratedAnswer
    retrieval_time_ms: float
    generation_time_ms: float
    total_time_ms: float
    num_retrieved: int
    retrieval_method: str
    metadata: dict[str, Any] = field(default_factory=dict)
    # Token usage from generation
    tokens_used: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0


class StandardRAGBaseline:
    """
    Standard RAG baseline: fixed retrieval + generation pipeline.

    No iterative tool selection, no multi-step reasoning.
    Single retrieval step followed by generation.
    """

    def __init__(
        self,
        legal_tools: LegalTools | None = None,
        answer_generator: AnswerGenerator | None = None,
        default_backend: RetrievalBackend = RetrievalBackend.RRF,
        default_top_k: int = 10,
    ):
        self.legal_tools = legal_tools or self._create_default_tools()
        self.answer_generator = answer_generator or self._create_default_generator()
        self.default_backend = default_backend
        self.default_top_k = default_top_k

    def _create_default_tools(self) -> LegalTools:
        settings = get_settings()
        return LegalTools(
            index_dir=settings.paths.index_dir,
            processed_dir=settings.paths.processed_data_dir,
            default_backend=RetrievalBackend.RRF,
            default_top_k=settings.retrieval.default_top_k,
            rrf_k=settings.retrieval.rrf_k,
        )

    def _create_default_generator(self) -> AnswerGenerator:
        from ..generation import create_answer_generator
        return create_answer_generator(legal_tools=self.legal_tools)

    def answer_question(
        self,
        question: str,
        backend: RetrievalBackend | None = None,
        top_k: int | None = None,
        use_case_law: bool = True,
        use_statutes: bool = True,
    ) -> BaselineResult:
        """
        Answer a question using standard RAG pipeline.

        Pipeline:
        1. Retrieve relevant documents (statutes and/or cases)
        2. Optionally fetch full documents for top results
        3. Generate answer from retrieved evidence
        """
        start_time = time.time()
        backend = backend or self.default_backend
        top_k = top_k or self.default_top_k

        tool_results = []

        # Step 1: Retrieve statutes
        if use_statutes:
            statute_results = self.legal_tools.search_statutes(
                query=question,
                top_k=top_k,
                backend=backend,
                include_text=True,
            )
            tool_results.append(statute_results)

        # Step 2: Retrieve case law
        if use_case_law:
            case_results = self.legal_tools.search_cases(
                query=question,
                top_k=top_k,
                backend=backend,
            )
            tool_results.append(case_results)

        retrieval_time_ms = (time.time() - start_time) * 1000

        # Step 3: Fetch full documents for top results (optional)
        if self.legal_tools:
            # Get top statute IDs
            for result in tool_results:
                if result.success and result.data and "results" in result.data:
                    for item in result.data["results"][:3]:
                        statute_id = item.get("statute_id")
                        if statute_id:
                            full_result = self.legal_tools.get_statute_content(
                                statute_id=statute_id,
                                include_chunks=True,
                            )
                            tool_results.append(full_result)

        # Step 4: Generate answer
        gen_start = time.time()

        # Build tool trace from tool results
        tool_trace = []
        for result in tool_results:
            if result.success and result.data:
                if "results" in result.data:
                    # Search results
                    tool_trace.append({
                        "tool": "search_statutes" if "statute_id" in str(result.data) else "search_cases",
                        "arguments": {"query": question, "top_k": top_k},
                        "status": "success",
                        "result_summary": {
                            "type": "search",
                            "count": result.data.get("count", 0),
                        },
                        "execution_time_ms": 0,  # Not tracked separately
                    })
                elif "full_text" in result.data:
                    # Full document fetch
                    tool_trace.append({
                        "tool": "get_statute_content",
                        "arguments": {"statute_id": result.data.get("statute_id", "")},
                        "status": "success",
                        "result_summary": {
                            "type": "full_document",
                            "source_id": result.data.get("statute_id", ""),
                        },
                        "execution_time_ms": 0,
                    })

        answer = self.answer_generator.generate_answer(
            question=question,
            tool_results=tool_results,
            tool_trace=tool_trace,
        )
        generation_time_ms = (time.time() - gen_start) * 1000

        total_time_ms = (time.time() - start_time) * 1000

        # Count retrieved documents
        num_retrieved = 0
        for r in tool_results:
            if r.success and r.data:
                if "results" in r.data:
                    num_retrieved += r.data.get("count", 0)
                elif "full_text" in r.data:
                    num_retrieved += 1

        return BaselineResult(
            baseline_type=BaselineType.STANDARD_RAG,
            question=question,
            answer=answer,
            retrieval_time_ms=retrieval_time_ms,
            generation_time_ms=generation_time_ms,
            total_time_ms=total_time_ms,
            num_retrieved=num_retrieved,
            retrieval_method=backend.value,
            tokens_used=answer.tokens_used,
            prompt_tokens=answer.prompt_tokens,
            completion_tokens=answer.completion_tokens,
            reasoning_tokens=answer.reasoning_tokens,
            metadata={
                "use_case_law": use_case_law,
                "use_statutes": use_statutes,
                "top_k": top_k,
            }
        )


class ClosedBookBaseline:
    """
    Closed-book baseline: LLM answers without any retrieval.

    Uses only the LLM's parametric knowledge.
    """

    def __init__(self, answer_generator: AnswerGenerator | None = None):
        self.answer_generator = answer_generator

    def answer_question(self, question: str) -> BaselineResult:
        """Answer using only LLM knowledge (no retrieval)."""
        start_time = time.time()

        # Create a minimal answer generator without evidence
        if self.answer_generator:
            # Use the generator but with empty tool results
            answer = self.answer_generator.generate_answer(
                question=question,
                tool_results=[],
                tool_trace=[],
            )
        else:
            # Direct LLM call
            from ..llm import generate
            response = generate(
                prompt=f"Answer this Indian legal question based on your knowledge:\n\n{question}",
                system_prompt="You are an expert Indian legal assistant. Answer based on your training knowledge.",
                temperature=0.0,
                max_tokens=2048,
            )

            from ..generation import GeneratedAnswer, AnswerStatus
            answer = GeneratedAnswer(
                question=question,
                answer=response.content if response.success else f"ERROR: {response.error}",
                status=AnswerStatus.ANSWERED if response.success else AnswerStatus.ERROR,
                tokens_used=response.tokens_used,
                prompt_tokens=response.metadata.get("prompt_tokens", 0),
                completion_tokens=response.metadata.get("completion_tokens", 0),
                reasoning_tokens=response.metadata.get("reasoning_tokens", 0),
            )

        total_time_ms = (time.time() - start_time) * 1000

        return BaselineResult(
            baseline_type=BaselineType.CLOSED_BOOK,
            question=question,
            answer=answer,
            retrieval_time_ms=0,
            generation_time_ms=total_time_ms,
            total_time_ms=total_time_ms,
            num_retrieved=0,
            retrieval_method="none",
            tokens_used=answer.tokens_used,
            prompt_tokens=answer.prompt_tokens,
            completion_tokens=answer.completion_tokens,
            reasoning_tokens=answer.reasoning_tokens,
        )


def run_baseline_comparison(
    questions: list[str],
    baselines: list[BaselineType] | None = None,
    legal_tools: LegalTools | None = None,
    answer_generator: AnswerGenerator | None = None,
) -> list[BaselineResult]:
    """
    Run multiple baselines on a set of questions for comparison.

    Args:
        questions: List of legal questions
        baselines: List of baseline types to run (default: all)
        legal_tools: LegalTools instance
        answer_generator: AnswerGenerator instance

    Returns:
        List of BaselineResult for each question-baseline combination
    """
    if baselines is None:
        baselines = [
            BaselineType.CLOSED_BOOK,
            BaselineType.STANDARD_RAG_RRF,
            BaselineType.AGENTIC_RAG,
        ]

    results = []

    # Create shared components
    if legal_tools is None:
        settings = get_settings()
        legal_tools = LegalTools(
            index_dir=settings.paths.index_dir,
            processed_dir=settings.paths.processed_data_dir,
        )

    if answer_generator is None:
        from ..generation import create_answer_generator
        answer_generator = create_answer_generator(legal_tools=legal_tools)

    standard_rag = StandardRAGBaseline(legal_tools, answer_generator)
    closed_book = ClosedBookBaseline(answer_generator)

    for question in questions:
        logger.info("running_baselines", question=question[:100])

        for baseline_type in baselines:
            try:
                if baseline_type == BaselineType.CLOSED_BOOK:
                    result = closed_book.answer_question(question)

                elif baseline_type in (
                    BaselineType.STANDARD_RAG,
                    BaselineType.STANDARD_RAG_RRF,
                ):
                    result = standard_rag.answer_question(
                        question,
                        backend=RetrievalBackend.RRF,
                    )
                    result.baseline_type = baseline_type

                elif baseline_type == BaselineType.STANDARD_RAG_BM25:
                    result = standard_rag.answer_question(
                        question,
                        backend=RetrievalBackend.BM25,
                    )
                    result.baseline_type = baseline_type

                elif baseline_type == BaselineType.STANDARD_RAG_FAISS:
                    result = standard_rag.answer_question(
                        question,
                        backend=RetrievalBackend.FAISS,
                    )
                    result.baseline_type = baseline_type

                elif baseline_type == BaselineType.AGENTIC_RAG:
                    from ..agent.orchestrator import create_orchestrator
                    orchestrator = create_orchestrator(
                        legal_tools=legal_tools,
                        answer_generator=answer_generator,
                    )
                    start = time.time()
                    answer = orchestrator.answer_question(question)
                    total_ms = (time.time() - start) * 1000

                    result = BaselineResult(
                        baseline_type=baseline_type,
                        question=question,
                        answer=answer,
                        retrieval_time_ms=0,  # Included in total
                        generation_time_ms=0,
                        total_time_ms=total_ms,
                        num_retrieved=len(answer.tool_trace),
                        retrieval_method="agentic",
                        metadata={"tool_calls": len(answer.tool_trace)},
                    )

                elif baseline_type == BaselineType.AGENTIC_RAG_NO_CASE:
                    from ..agent.orchestrator import create_orchestrator, OrchestratorConfig
                    orchestrator = create_orchestrator(
                        legal_tools=legal_tools,
                        answer_generator=answer_generator,
                        enable_case_tools=False,
                    )
                    start = time.time()
                    answer = orchestrator.answer_question(question)
                    total_ms = (time.time() - start) * 1000

                    result = BaselineResult(
                        baseline_type=baseline_type,
                        question=question,
                        answer=answer,
                        retrieval_time_ms=0,
                        generation_time_ms=0,
                        total_time_ms=total_ms,
                        num_retrieved=len(answer.tool_trace),
                        retrieval_method="agentic_no_case",
                        metadata={"tool_calls": len(answer.tool_trace)},
                    )

                elif baseline_type == BaselineType.AGENTIC_RAG_NO_STATUTE:
                    from ..agent.orchestrator import create_orchestrator
                    orchestrator = create_orchestrator(
                        legal_tools=legal_tools,
                        answer_generator=answer_generator,
                        enable_statute_tools=False,
                    )
                    start = time.time()
                    answer = orchestrator.answer_question(question)
                    total_ms = (time.time() - start) * 1000

                    result = BaselineResult(
                        baseline_type=baseline_type,
                        question=question,
                        answer=answer,
                        retrieval_time_ms=0,
                        generation_time_ms=0,
                        total_time_ms=total_ms,
                        num_retrieved=len(answer.tool_trace),
                        retrieval_method="agentic_no_statute",
                        metadata={"tool_calls": len(answer.tool_trace)},
                    )

                elif baseline_type == BaselineType.AGENTIC_RAG_NO_FULL_DOC:
                    from ..agent.orchestrator import create_orchestrator
                    orchestrator = create_orchestrator(
                        legal_tools=legal_tools,
                        answer_generator=answer_generator,
                        enable_full_document_lookup=False,
                    )
                    start = time.time()
                    answer = orchestrator.answer_question(question)
                    total_ms = (time.time() - start) * 1000

                    result = BaselineResult(
                        baseline_type=baseline_type,
                        question=question,
                        answer=answer,
                        retrieval_time_ms=0,
                        generation_time_ms=0,
                        total_time_ms=total_ms,
                        num_retrieved=len(answer.tool_trace),
                        retrieval_method="agentic_no_full_doc",
                        metadata={"tool_calls": len(answer.tool_trace)},
                    )

                else:
                    continue

                results.append(result)
                logger.info(
                    "baseline_complete",
                    baseline=baseline_type.value,
                    question=question[:50],
                    status=result.answer.status.value if result.answer else "ERROR",
                    time_ms=result.total_time_ms,
                )

            except Exception as e:
                logger.error("baseline_failed", baseline=baseline_type.value, error=str(e))
                # Add error result
                from ..generation import GeneratedAnswer, AnswerStatus
                error_answer = GeneratedAnswer(
                    question=question,
                    answer=f"ERROR: {str(e)}",
                    status=AnswerStatus.ERROR,
                )
                results.append(BaselineResult(
                    baseline_type=baseline_type,
                    question=question,
                    answer=error_answer,
                    retrieval_time_ms=0,
                    generation_time_ms=0,
                    total_time_ms=0,
                    num_retrieved=0,
                    retrieval_method="error",
                    metadata={"error": str(e)},
                ))

    return results


def print_baseline_comparison(results: list[BaselineResult]):
    """Print a comparison table of baseline results."""
    print("\n" + "=" * 100)
    print("BASELINE COMPARISON RESULTS")
    print("=" * 100)

    # Group by question
    by_question: dict[str, list[BaselineResult]] = {}
    for r in results:
        if r.question not in by_question:
            by_question[r.question] = []
        by_question[r.question].append(r)

    for question, q_results in by_question.items():
        print(f"\nQuestion: {question[:80]}...")
        print("-" * 100)
        print(f"{'Baseline':<30} {'Status':<20} {'Time(ms)':>10} {'Retrieved':>10} {'Method':<15}")
        print("-" * 100)

        for r in q_results:
            status = r.answer.status.value if r.answer else "ERROR"
            print(f"{r.baseline_type.value:<30} {status:<20} {r.total_time_ms:>10.1f} {r.num_retrieved:>10} {r.retrieval_method:<15}")

            # Show answer preview
            if r.answer and r.answer.answer:
                preview = r.answer.answer[:150].replace('\n', ' ')
                print(f"  Answer: {preview}...")


# Convenience function for quick baseline run
def quick_baseline(question: str) -> dict[str, BaselineResult]:
    """Run all baselines on a single question and return dict by baseline type."""
    results = run_baseline_comparison([question])
    return {r.baseline_type.value: r for r in results}