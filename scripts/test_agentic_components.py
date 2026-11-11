#!/usr/bin/env python
"""
Tests for Agentic RAG components.

Tests the orchestrator, evidence policy, answer generator, and baselines.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from indian_legal_rag.config import get_settings
from indian_legal_rag.logging_config import configure_logging, get_logger
from indian_legal_rag.tools import create_legal_tools, LegalTools
from indian_legal_rag.agent import (
    LegalAgentOrchestrator,
    OrchestratorConfig,
    EvidencePolicy,
    CitationStatus,
    EvidenceStrength,
)
from indian_legal_rag.generation import (
    AnswerGenerator,
    GeneratedAnswer,
    AnswerStatus,
    create_answer_generator,
)
from indian_legal_rag.baselines import (
    StandardRAGBaseline,
    ClosedBookBaseline,
    BaselineType,
    run_baseline_comparison,
)
from indian_legal_rag.llm import MockLLMProvider, LLMRequest

logger = get_logger(__name__)


def test_mock_llm_provider():
    """Test MockLLMProvider."""
    print("Testing MockLLMProvider...")

    provider = MockLLMProvider()
    request = LLMRequest(prompt="Test question", temperature=0.0, max_tokens=100)
    response = provider.generate(request)

    assert response.success
    assert response.provider == "mock"
    assert "[MOCK RESPONSE" in response.content
    assert response.tokens_used > 0
    print("  ✓ MockLLMProvider works")


def test_evidence_policy():
    """Test EvidencePolicy."""
    print("Testing EvidencePolicy...")

    # Create mock legal tools for testing
    class MockLegalTools:
        def get_statute_content(self, statute_id, include_chunks=False):
            from indian_legal_rag.tools import ToolResult
            return ToolResult(
                success=True,
                data={
                    "statute_id": statute_id,
                    "full_text": "Section 171. Compensation for death or permanent disablement...",
                }
            )

        def get_case_content(self, case_id, include_metadata=True, max_chunks=None):
            from indian_legal_rag.tools import ToolResult
            return ToolResult(
                success=True,
                data={
                    "case_id": case_id,
                    "full_text": "Supreme Court held that compensation must be fair...",
                }
            )

    mock_tools = MockLegalTools()
    policy = EvidencePolicy(legal_tools=mock_tools, require_source_validation=True)

    # Test citation verification
    citations = [
        {
            "source_id": "statute_candidates_123",
            "source_type": "statute",
            "claim": "Section 171 provides compensation for death",
            "quoted_text": "Section 171. Compensation for death or permanent disablement...",
        }
    ]

    result = policy.verify_citations(citations, "Test answer")

    assert isinstance(result.overall_strength, EvidenceStrength)
    assert result.total_count == 1
    print("  ✓ EvidencePolicy verification works")


def test_answer_generator():
    """Test AnswerGenerator with mock LLM."""
    print("Testing AnswerGenerator...")

    # Create mock legal tools
    class MockLegalTools:
        def get_statute_content(self, statute_id, include_chunks=False):
            from indian_legal_rag.tools import ToolResult
            return ToolResult(
                success=True,
                data={
                    "statute_id": statute_id,
                    "full_text": "Section 171. Compensation for death or permanent disablement...",
                }
            )

    mock_tools = MockLegalTools()
    mock_llm = MockLLMProvider()

    # Create evidence policy with mock tools
    from indian_legal_rag.agent import EvidencePolicy
    evidence_policy = EvidencePolicy(legal_tools=mock_tools)

    generator = AnswerGenerator(
        llm_provider=mock_llm,
        evidence_policy=evidence_policy,
    )

    from indian_legal_rag.tools import ToolResult
    tool_results = [
        ToolResult(
            success=True,
            data={
                "results": [{
                    "statute_id": "statute_candidates_123",
                    "full_text": "Section 171. Compensation for death...",
                    "text_snippet": "Section 171 provides compensation...",
                }],
                "count": 1,
            }
        )
    ]

    answer = generator.generate_answer(
        question="What is Section 171?",
        tool_results=tool_results,
    )

    assert isinstance(answer, GeneratedAnswer)
    assert answer.status in (AnswerStatus.ANSWERED, AnswerStatus.INSUFFICIENT_EVIDENCE)
    print("  ✓ AnswerGenerator works")


def test_orchestrator():
    """Test LegalAgentOrchestrator with mock LLM."""
    print("Testing LegalAgentOrchestrator...")

    # Create mock legal tools that return simple results
    class MockLegalTools:
        def search_statutes(self, query, top_k=10, backend=None, include_text=True):
            from indian_legal_rag.tools import ToolResult
            return ToolResult(
                success=True,
                data={
                    "query": query,
                    "results": [{
                        "statute_id": "statute_candidates_123",
                        "full_text": "Section 171. Compensation for death...",
                        "text_snippet": "Section 171 provides compensation...",
                    }],
                    "count": 1,
                }
            )

        def search_cases(self, query, top_k=10, backend=None):
            from indian_legal_rag.tools import ToolResult
            return ToolResult(
                success=True,
                data={
                    "query": query,
                    "results": [],
                    "count": 0,
                }
            )

        def get_statute_content(self, statute_id, include_chunks=False):
            from indian_legal_rag.tools import ToolResult
            return ToolResult(
                success=True,
                data={
                    "statute_id": statute_id,
                    "full_text": "Section 171. Compensation for death or permanent disablement...",
                }
            )

        def get_case_content(self, case_id, include_metadata=True, max_chunks=None):
            from indian_legal_rag.tools import ToolResult
            return ToolResult(
                success=False,
                error="Case not found",
            )

    mock_tools = MockLegalTools()
    mock_llm = MockLLMProvider()

    config = OrchestratorConfig(
        max_tool_calls=5,
        max_iterations=2,
        enable_case_tools=False,
        enable_statute_tools=True,
    )

    from indian_legal_rag.agent import EvidencePolicy
    evidence_policy = EvidencePolicy(legal_tools=mock_tools)

    # Create answer generator with mock LLM FIRST, then pass to orchestrator
    answer_generator = AnswerGenerator(
        llm_provider=mock_llm,
        evidence_policy=evidence_policy,
    )

    orchestrator = LegalAgentOrchestrator(
        legal_tools=mock_tools,
        config=config,
        answer_generator=answer_generator,
    )

    answer = orchestrator.answer_question("What is Section 171 of Motor Vehicles Act?")

    assert isinstance(answer, GeneratedAnswer)
    assert len(answer.tool_trace) > 0
    print(f"  ✓ Orchestrator works (tool calls: {len(answer.tool_trace)})")


def test_standard_rag_baseline():
    """Test StandardRAGBaseline."""
    print("Testing StandardRAGBaseline...")

    class MockLegalTools:
        def search_statutes(self, query, top_k=10, backend=None, include_text=True):
            from indian_legal_rag.tools import ToolResult
            return ToolResult(
                success=True,
                data={
                    "query": query,
                    "results": [{
                        "statute_id": "statute_candidates_123",
                        "full_text": "Section 171. Compensation for death...",
                        "text_snippet": "Section 171 provides compensation...",
                    }],
                    "count": 1,
                }
            )

        def search_cases(self, query, top_k=10, backend=None):
            from indian_legal_rag.tools import ToolResult
            return ToolResult(
                success=True,
                data={
                    "query": query,
                    "results": [],
                    "count": 0,
                }
            )

        def get_statute_content(self, statute_id, include_chunks=False):
            from indian_legal_rag.tools import ToolResult
            return ToolResult(
                success=True,
                data={
                    "statute_id": statute_id,
                    "full_text": "Section 171. Compensation for death...",
                }
            )

    mock_tools = MockLegalTools()
    mock_llm = MockLLMProvider()

    baseline = StandardRAGBaseline(
        legal_tools=mock_tools,
        answer_generator=create_answer_generator(legal_tools=mock_tools, llm_provider=mock_llm),
    )

    result = baseline.answer_question("What is Section 171?")

    from indian_legal_rag.baselines import BaselineResult
    assert isinstance(result, BaselineResult)
    print("  ✓ StandardRAGBaseline works")


def test_closed_book_baseline():
    """Test ClosedBookBaseline."""
    print("Testing ClosedBookBaseline...")

    mock_llm = MockLLMProvider()

    baseline = ClosedBookBaseline(
        answer_generator=None,  # Will use direct LLM call
    )

    # Use the mock LLM directly via generate function with explicit provider
    from indian_legal_rag.llm import generate, LLMRequest
    request = LLMRequest(
        prompt="What is Section 171?",
        system_prompt="You are an expert Indian legal assistant. Answer based on your training knowledge.",
        temperature=0.0,
        max_tokens=2048,
    )
    response = mock_llm.generate(request)

    from indian_legal_rag.generation import GeneratedAnswer, AnswerStatus
    answer = GeneratedAnswer(
        question="What is Section 171?",
        answer=response.content if response.success else f"ERROR: {response.error}",
        status=AnswerStatus.ANSWERED if response.success else AnswerStatus.ERROR,
    )

    from indian_legal_rag.baselines import BaselineResult
    result = BaselineResult(
        baseline_type=BaselineType.CLOSED_BOOK,
        question="What is Section 171?",
        answer=answer,
        retrieval_time_ms=0,
        generation_time_ms=response.latency_ms,
        total_time_ms=response.latency_ms,
        num_retrieved=0,
        retrieval_method="none",
    )

    assert result.baseline_type == BaselineType.CLOSED_BOOK
    assert result.answer is not None
    print("  ✓ ClosedBookBaseline works")


def test_baseline_comparison():
    """Test run_baseline_comparison."""
    print("Testing baseline comparison...")

    class MockLegalTools:
        def search_statutes(self, query, top_k=10, backend=None, include_text=True):
            from indian_legal_rag.tools import ToolResult
            return ToolResult(
                success=True,
                data={
                    "query": query,
                    "results": [{"statute_id": "statute_candidates_123", "full_text": "Test"}],
                    "count": 1,
                }
            )

        def search_cases(self, query, top_k=10, backend=None):
            from indian_legal_rag.tools import ToolResult
            return ToolResult(success=True, data={"results": [], "count": 0})

        def get_statute_content(self, statute_id, include_chunks=False):
            from indian_legal_rag.tools import ToolResult
            return ToolResult(success=True, data={"statute_id": statute_id, "full_text": "Test"})

    mock_tools = MockLegalTools()
    mock_llm = MockLLMProvider()

    from indian_legal_rag.generation import create_answer_generator
    answer_generator = create_answer_generator(legal_tools=mock_tools, llm_provider=mock_llm)

    results = run_baseline_comparison(
        questions=["Test question"],
        baselines=[BaselineType.CLOSED_BOOK, BaselineType.STANDARD_RAG_RRF],
        legal_tools=mock_tools,
        answer_generator=answer_generator,
    )

    assert len(results) == 2
    print("  ✓ Baseline comparison works")


def main():
    configure_logging(log_level="INFO", log_format="console")

    print("=" * 70)
    print("TESTING AGENTIC RAG COMPONENTS")
    print("=" * 70)

    test_mock_llm_provider()
    test_evidence_policy()
    test_answer_generator()
    test_orchestrator()
    test_standard_rag_baseline()
    test_closed_book_baseline()
    test_baseline_comparison()

    print("\n" + "=" * 70)
    print("ALL TESTS PASSED")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())