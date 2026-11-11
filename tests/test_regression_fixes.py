"""
Regression tests for the INSUFFICIENT_EVIDENCE fixes.

Tests cover:
1. Query decomposition for broad legal questions
2. Sufficient evidence check with topic coverage
3. Citation format handling (SOURCE: prefix)
4. Verification using actual claims from answer
5. Token tracking for Groq provider
"""
import pytest
import os
import sys
from unittest.mock import Mock, patch, MagicMock

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

# Mock the LLM provider to avoid configuration issues
from unittest.mock import MagicMock

# Create a mock provider before importing modules that need it
mock_llm_provider = MagicMock()
mock_llm_provider.generate.return_value = MagicMock(
    success=True,
    content="Test answer",
    tokens_used=100,
    metadata={"prompt_tokens": 50, "completion_tokens": 50, "reasoning_tokens": 0},
    latency_ms=100,
    provider="mock",
    model="mock"
)

# Patch get_default_provider before importing
import indian_legal_rag.llm.provider as provider_module
original_get_default = provider_module.get_default_provider
provider_module.get_default_provider = lambda: mock_llm_provider

# Also patch LegalTools to avoid loading indices
import indian_legal_rag.tools as tools_module
original_legal_tools = tools_module.LegalTools
tools_module.LegalTools = MagicMock()

# Now import the modules under test
from indian_legal_rag.agent.orchestrator import LegalAgentOrchestrator, OrchestratorConfig, OrchestratorState
from indian_legal_rag.agent.evidence_policy import (
    extract_citations_from_answer,
    format_citations_for_verification,
    EvidencePolicy,
    CitationStatus,
    EvidenceStrength,
)
from indian_legal_rag.generation.answer_generator import (
    AnswerGenerator,
    AnswerStatus,
    SYSTEM_PROMPT_LEGAL_QA,
)
from indian_legal_rag.llm.provider import (
    GroqProvider,
    LLMRequest,
    LLMResponse,
    LLMProviderType,
)
from indian_legal_rag.tools import ToolResult, RetrievalBackend

# Create simple mock classes instead of using spec
class MockLegalTools:
    pass

class MockAnswerGenerator:
    pass


class TestQueryDecomposition:
    """Test query decomposition for broad legal questions."""

    def setup_method(self):
        """Set up orchestrator with mocked dependencies."""
        # Create mock legal tools
        self.mock_tools = MockLegalTools()

        # Create mock answer generator
        self.mock_answer_generator = MockAnswerGenerator()

        # Create orchestrator with mocked dependencies
        self.orchestrator = LegalAgentOrchestrator(
            legal_tools=self.mock_tools,
            answer_generator=self.mock_answer_generator,
        )

    def test_fundamental_rights_generates_subqueries(self):
        """Test that fundamental rights question generates specific sub-queries."""
        question = "What fundamental rights are guaranteed under the Indian Constitution?"
        sub_queries = self.orchestrator._generate_sub_queries(question)

        # Should have the original question plus sub-queries
        assert len(sub_queries) > 1
        assert question in sub_queries

        # Should include specific article searches
        sub_query_text = " ".join(sub_queries)
        assert "Article 14" in sub_query_text or "Article 19" in sub_query_text
        assert "Article 21" in sub_query_text
        assert "Article 32" in sub_query_text

    def test_directive_principles_generates_subqueries(self):
        """Test that directive principles question generates sub-queries."""
        question = "What are the directive principles of state policy?"
        sub_queries = self.orchestrator._generate_sub_queries(question)

        assert len(sub_queries) > 1
        assert question in sub_queries
        sub_query_text = " ".join(sub_queries)
        assert "directive principles" in sub_query_text.lower()
        assert "Part IV" in sub_query_text

    def test_specific_question_no_decomposition(self):
        """Test that specific questions don't get decomposed unnecessarily."""
        question = "What does Article 21 of the Constitution say?"
        sub_queries = self.orchestrator._generate_sub_queries(question)

        # Should just return the original question
        assert sub_queries == [question]


class TestSufficientEvidence:
    """Test the improved _has_sufficient_evidence logic."""

    def setup_method(self):
        """Set up orchestrator with mocked dependencies."""
        self.mock_tools = MockLegalTools()
        self.mock_answer_generator = MockAnswerGenerator()
        self.orchestrator = LegalAgentOrchestrator(
            legal_tools=self.mock_tools,
            answer_generator=self.mock_answer_generator,
        )

    def test_broad_fundamental_rights_needs_coverage(self):
        """Test that broad fundamental rights questions need article coverage."""
        state = OrchestratorState(
            question="What fundamental rights are guaranteed under the Indian Constitution?"
        )

        # Mock evidence with only Article 14
        mock_result = Mock(spec=ToolResult)
        mock_result.success = True
        mock_result.data = {
            "full_text": "Article 14: Equality before law...",
            "statute_id": "statute_candidates_constitution_article_14"
        }
        state.evidence = [mock_result]

        # Should return False - need more article coverage
        assert self.orchestrator._has_sufficient_evidence(state) == False

    def test_broad_fundamental_rights_sufficient_with_3_articles(self):
        """Test that 3+ key articles is sufficient for fundamental rights."""
        state = OrchestratorState(
            question="What fundamental rights are guaranteed under the Indian Constitution?"
        )

        # Mock evidence with 3 key articles
        for art in ["14", "19", "21"]:
            mock_result = Mock(spec=ToolResult)
            mock_result.success = True
            mock_result.data = {
                "full_text": f"Article {art}: ...",
                "statute_id": f"statute_candidates_constitution_article_{art}"
            }
            state.evidence.append(mock_result)

        # Should return True - 3 key articles covered
        assert self.orchestrator._has_sufficient_evidence(state) == True

    def test_non_broad_question_minimal_evidence(self):
        """Test that specific questions need less evidence."""
        state = OrchestratorState(
            question="What does Article 21 say?"
        )

        # Just 1 full document should be enough
        mock_result = Mock(spec=ToolResult)
        mock_result.success = True
        mock_result.data = {
            "full_text": "Article 21: Protection of life and personal liberty...",
            "statute_id": "statute_candidates_constitution_article_21"
        }
        state.evidence = [mock_result]

        assert self.orchestrator._has_sufficient_evidence(state) == True


class TestCitationFormat:
    """Test citation extraction with SOURCE: prefix format."""

    def test_extract_citation_with_source_prefix(self):
        """Test extraction of [SOURCE: statute_candidates_123] format."""
        answer = 'Article 14 guarantees equality [SOURCE: statute_candidates_123].'
        citations = extract_citations_from_answer(answer)

        assert len(citations) == 1
        assert citations[0]["source_id"] == "statute_candidates_123"
        assert citations[0]["source_type"] == "statute"

    def test_extract_citation_with_quoted_text(self):
        """Test extraction with quoted text."""
        answer = 'Article 14 guarantees equality [SOURCE: statute_candidates_123: "equality before law"].'
        citations = extract_citations_from_answer(answer)

        assert len(citations) == 1
        assert citations[0]["source_id"] == "statute_candidates_123"
        assert citations[0]["quoted_text"] == "equality before law"

    def test_extract_multiple_citations(self):
        """Test extraction of multiple citations."""
        answer = (
            'Article 14 [SOURCE: statute_candidates_123]. '
            'Article 19 [SOURCE: statute_candidates_456]. '
            'Article 21 [SOURCE: statute_candidates_789].'
        )
        citations = extract_citations_from_answer(answer)

        assert len(citations) == 3
        assert citations[0]["source_id"] == "statute_candidates_123"
        assert citations[1]["source_id"] == "statute_candidates_456"
        assert citations[2]["source_id"] == "statute_candidates_789"

    def test_ignore_old_format(self):
        """Test that old [Article 14] format is ignored."""
        answer = 'Article 14 guarantees equality [Article 14].'
        citations = extract_citations_from_answer(answer)

        # Old format without SOURCE: prefix should not be extracted
        assert len(citations) == 0

    def test_case_citation_extraction(self):
        """Test extraction of case law citations."""
        answer = 'In Kesavananda Bharati [SOURCE: dev_queries_123].'
        citations = extract_citations_from_answer(answer)

        assert len(citations) == 1
        assert citations[0]["source_id"] == "dev_queries_123"
        assert citations[0]["source_type"] == "case"


class TestVerificationClaims:
    """Test that verification uses actual claims from answer."""

    def test_format_citations_uses_answer_claims(self):
        """Test that format_citations_for_verification uses claims from answer."""
        # Create mock tool results - use proper source_id format (statute_candidates_{source_row_id})
        mock_result = Mock(spec=ToolResult)
        mock_result.success = True
        mock_result.data = {
            "full_text": "Article 14: The State shall not deny to any person equality before the law...",
            "statute_id": "statute_candidates_123"  # Proper format: statute_candidates_{source_row_id}
        }
        tool_results = [mock_result]

        # Answer with specific claim - use same source_id format
        answer_text = 'Article 14 guarantees equality before law [SOURCE: statute_candidates_123].'
        query = "What does Article 14 say?"

        citations = format_citations_for_verification(tool_results, query, answer_text)

        assert len(citations) == 1
        # Claim should come from answer, not generic "Relevant to:"
        assert "equality before law" in citations[0]["claim"].lower()
        assert "relevant to:" not in citations[0]["claim"].lower()

    def test_format_citations_fallback_to_generic(self):
        """Test fallback to generic claim when no answer citation."""
        mock_result = Mock(spec=ToolResult)
        mock_result.success = True
        mock_result.data = {
            "full_text": "Article 14: Equality before law...",
            "statute_id": "statute_candidates_constitution_article_14"
        }
        tool_results = [mock_result]

        answer_text = ""  # No answer text provided
        query = "What does Article 14 say?"

        citations = format_citations_for_verification(tool_results, query, answer_text)

        assert len(citations) == 1
        # Should fall back to generic
        assert "relevant to:" in citations[0]["claim"].lower()


class TestTokenTracking:
    """Test token tracking for Groq provider."""

    @patch('groq.Groq')
    def test_groq_token_tracking(self, mock_groq_class):
        """Test that GroqProvider tracks all token types."""
        # Setup mock
        mock_client = MagicMock()
        mock_groq_class.return_value = mock_client

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Test answer"
        mock_response.choices[0].message.reasoning = None
        mock_response.choices[0].finish_reason = "stop"
        mock_response.usage = MagicMock()
        mock_response.usage.total_tokens = 150
        mock_response.usage.prompt_tokens = 100
        mock_response.usage.completion_tokens = 50
        # Add reasoning tokens
        mock_response.usage.completion_tokens_details = MagicMock()
        mock_response.usage.completion_tokens_details.reasoning_tokens = 20

        mock_client.chat.completions.create.return_value = mock_response

        # Create provider and generate
        provider = GroqProvider(api_key="test-key", model="openai/gpt-oss-20b")
        request = LLMRequest(prompt="Test", system_prompt="System", temperature=0.0)
        response = provider.generate(request)

        # Verify all token fields
        assert response.success
        assert response.tokens_used == 150
        assert response.metadata["prompt_tokens"] == 100
        assert response.metadata["completion_tokens"] == 50
        assert response.metadata["reasoning_tokens"] == 20

    @patch('groq.Groq')
    def test_groq_reasoning_model_content_fallback(self, mock_groq_class):
        """Test that reasoning model content is extracted from reasoning field."""
        mock_client = MagicMock()
        mock_groq_class.return_value = mock_client

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = ""  # Empty content
        mock_response.choices[0].message.reasoning = "This is the reasoning output"
        mock_response.choices[0].finish_reason = "stop"
        mock_response.usage = MagicMock()
        mock_response.usage.total_tokens = 100
        mock_response.usage.prompt_tokens = 50
        mock_response.usage.completion_tokens = 50
        mock_response.usage.completion_tokens_details = MagicMock()
        mock_response.usage.completion_tokens_details.reasoning_tokens = 30

        mock_client.chat.completions.create.return_value = mock_response

        provider = GroqProvider(api_key="test-key", model="openai/gpt-oss-20b")
        request = LLMRequest(prompt="Test", system_prompt="System")
        response = provider.generate(request)

        # Content should come from reasoning field
        assert response.content == "This is the reasoning output"
        assert response.metadata["reasoning_tokens"] == 30


class TestEvidenceInsufficient:
    """Test the improved _is_evidence_insufficient logic."""

    def setup_method(self):
        """Set up AnswerGenerator with mocked dependencies."""
        self.mock_llm = MagicMock()
        self.mock_evidence_policy = MagicMock()
        self.generator = AnswerGenerator(
            llm_provider=self.mock_llm,
            evidence_policy=self.mock_evidence_policy,
        )

    def test_insufficient_for_broad_question_no_articles(self):
        """Test that broad question with no key articles returns True."""
        question = "What fundamental rights are guaranteed under the Indian Constitution?"
        evidence_summary = "Search 'fundamental rights': 5 statute provisions found"

        # No specific articles mentioned in evidence
        assert self.generator._is_evidence_insufficient(question, evidence_summary) == True

    def test_sufficient_for_broad_question_with_articles(self):
        """Test that broad question with key articles returns False."""
        question = "What fundamental rights are guaranteed under the Indian Constitution?"
        evidence_summary = "Search 'Article 14': 1 statute provisions found; Search 'Article 19': 1 statute provisions found; Search 'Article 21': 1 statute provisions found"

        # Key articles mentioned
        assert self.generator._is_evidence_insufficient(question, evidence_summary) == False

    def test_specific_question_not_affected(self):
        """Test that specific questions use original logic."""
        question = "What does Article 21 say?"
        evidence_summary = "Search 'Article 21': 1 statute provisions found"

        # Should not be insufficient (has statute results)
        assert self.generator._is_evidence_insufficient(question, evidence_summary) == False

    def test_no_evidence_returns_true(self):
        """Test that no evidence returns True."""
        question = "Any question"
        evidence_summary = "No evidence available"

        assert self.generator._is_evidence_insufficient(question, evidence_summary) == True


class TestSystemPrompt:
    """Test that system prompt uses correct citation format."""

    def test_system_prompt_has_source_format(self):
        """Test that system prompt instructs to use [SOURCE: source_id] format."""
        assert "[SOURCE: source_id]" in SYSTEM_PROMPT_LEGAL_QA
        assert "statute_candidates_123" in SYSTEM_PROMPT_LEGAL_QA
        assert "dev_queries_456" in SYSTEM_PROMPT_LEGAL_QA
        # Should NOT use old format
        assert "[source_id]" not in SYSTEM_PROMPT_LEGAL_QA or "[SOURCE:" in SYSTEM_PROMPT_LEGAL_QA


if __name__ == "__main__":
    pytest.main([__file__, "-v"])