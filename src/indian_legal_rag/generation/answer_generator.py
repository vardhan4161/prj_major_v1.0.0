"""
Answer Generator for Indian Legal Agentic RAG.

Generates evidence-grounded answers with INSUFFICIENT_EVIDENCE handling
and structured citation formatting.
"""

import re
from dataclasses import dataclass, field
from typing import Any
from enum import Enum

from ..logging_config import get_logger
from ..llm import LLMProvider, LLMRequest, generate
from ..agent.evidence_policy import (
    EvidencePolicy,
    EvidenceStrength,
    CitationStatus,
    VerificationResult,
    format_citations_for_verification,
    extract_citations_from_answer,
)
from ..tools import LegalTools, ToolResult

logger = get_logger(__name__)


class AnswerStatus(Enum):
    """Status of generated answer."""
    ANSWERED = "answered"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    ERROR = "error"


@dataclass
class GeneratedAnswer:
    """Structured generated answer with evidence and metadata."""
    question: str
    answer: str
    status: AnswerStatus
    citations: list[dict[str, Any]] = field(default_factory=list)
    verification: VerificationResult | None = None
    evidence_strength: EvidenceStrength = EvidenceStrength.INSUFFICIENT
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    tokens_used: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0


# System prompts for different generation modes
SYSTEM_PROMPT_LEGAL_QA = """You are an expert Indian legal research assistant. Your task is to answer legal questions based ONLY on the provided evidence from Indian statutes and case law.

CRITICAL RULES:
1. ONLY use information from the provided evidence sources. Do not use external knowledge.
2. Every factual claim MUST be supported by a citation in the format [SOURCE: source_id] or [SOURCE: source_id: "quoted text"].
   The source_id is the EXACT ID shown in the evidence (e.g., statute_candidates_123_0, dev_queries_456_8).
   DO NOT cite as [Article 14], [Constitution], [Section 5] - use the provided SOURCE IDs.
3. If the evidence is insufficient to answer the question, you MUST respond with "INSUFFICIENT_EVIDENCE" followed by a brief explanation of what evidence is missing.
4. Be precise and legally accurate. Distinguish between statute provisions and case law holdings.
5. Cite specific sections, articles, or case paragraphs. Do not make general references.
6. If multiple sources support a claim, cite all relevant ones.
7. If sources contradict, acknowledge the contradiction and explain the prevailing view.
8. Format: Provide a clear, structured answer with headings where appropriate."""

SYSTEM_PROMPT_SYNTHESIS = """You are an expert Indian legal research assistant. Synthesize the provided evidence into a coherent legal analysis.

EVIDENCE:
{evidence}

QUESTION: {question}

Generate a comprehensive legal answer following these rules:
1. ONLY use the provided evidence. Do not hallucinate or use external knowledge.
2. Every factual claim MUST have a citation [SOURCE: source_id] or [SOURCE: source_id: "quoted text"].
   The source_id is the EXACT ID shown in the evidence (e.g., statute_candidates_123_0, dev_queries_456_8).
3. Structure your answer with clear sections: Issue, Analysis, Conclusion.
4. Distinguish between statutory provisions and judicial interpretations.
5. If evidence is insufficient, state "INSUFFICIENT_EVIDENCE: [explanation]" at the start.
6. Be precise about legal standards, tests, and holdings.
7. Cite specific section numbers, article numbers, and case paragraphs."""

SYSTEM_PROMPT_INSUFFICIENT = """The provided evidence is insufficient to answer the legal question.

Question: {question}

Available evidence summary:
{evidence_summary}

Explain what specific evidence is missing and what sources would be needed to answer this question authoritatively. Do not speculate or provide answers without evidence."""


class AnswerGenerator:
    """
    Generates evidence-grounded legal answers with citation verification.
    """

    def __init__(
        self,
        llm_provider: LLMProvider | None = None,
        evidence_policy: EvidencePolicy | None = None,
        max_context_chars: int = 12000,
        insufficient_evidence_threshold: float = 0.3,
    ):
        self.llm_provider = llm_provider
        self.evidence_policy = evidence_policy
        self.max_context_chars = max_context_chars
        self.insufficient_evidence_threshold = insufficient_evidence_threshold

    def generate_answer(
        self,
        question: str,
        tool_results: list[ToolResult],
        tool_trace: list[dict[str, Any]] | None = None,
    ) -> GeneratedAnswer:
        """
        Generate an answer from tool results.

        Args:
            question: The legal question
            tool_results: Results from legal tool calls
            tool_trace: Execution trace of tool calls

        Returns:
            GeneratedAnswer with citations and verification
        """
        # Format evidence from tool results
        evidence_texts = self._format_evidence(tool_results)

        if not evidence_texts:
            return self._create_insufficient_evidence_answer(
                question, "No evidence retrieved from legal tools", tool_trace
            )

        # Check if evidence is sufficient
        evidence_summary = self._summarize_evidence(tool_results)
        if self._is_evidence_insufficient(question, evidence_summary):
            return self._create_insufficient_evidence_answer(
                question, evidence_summary, tool_trace
            )

        # Build context for LLM
        context = self._build_context(evidence_texts)

        # Generate answer using LLM
        answer_text, token_usage = self._generate_with_llm(question, context)

        # Extract citations from answer
        citations = extract_citations_from_answer(answer_text)

        # Format citations for verification - pass answer_text to extract actual claims
        verification_citations = format_citations_for_verification(tool_results, question, answer_text)

        # Verify citations if evidence policy available
        verification = None
        if self.evidence_policy and verification_citations:
            verification = self.evidence_policy.verify_citations(verification_citations, answer_text)

        # Determine final status
        status = self._determine_status(answer_text, verification)

        # Create final answer
        return GeneratedAnswer(
            question=question,
            answer=answer_text,
            status=status,
            citations=citations,
            verification=verification,
            evidence_strength=verification.overall_strength if verification else EvidenceStrength.INSUFFICIENT,
            tool_trace=tool_trace or [],
            tokens_used=token_usage.get("total", 0),
            prompt_tokens=token_usage.get("prompt", 0),
            completion_tokens=token_usage.get("completion", 0),
            reasoning_tokens=token_usage.get("reasoning", 0),
            metadata={
                "evidence_sources": len(tool_results),
                "total_evidence_chars": sum(len(e) for e in evidence_texts),
                "citation_count": len(citations),
                "verification_rate": verification.verification_rate if verification else 0.0,
            }
        )

    def _format_evidence(self, tool_results: list[ToolResult]) -> list[str]:
        """Format tool results into evidence texts for LLM context."""
        evidence = []

        for result in tool_results:
            if not result.success or not result.data:
                continue

            if "results" in result.data:
                # search_statutes results - use doc_id for citation (format: statute_candidates_{row_id}_{chunk_idx})
                for item in result.data["results"]:
                    # Prefer doc_id (index document ID) over statute_id (provision ID)
                    source_id = item.get("doc_id") or item.get("statute_id", "")
                    text = item.get("full_text", item.get("text_snippet", ""))
                    if text:
                        evidence.append(f"[SOURCE: {source_id}]\n{text}")

            elif "full_text" in result.data:
                # get_statute_content or get_case_content - use doc_id from result data
                source_id = result.data.get("doc_id") or result.data.get("statute_id") or result.data.get("case_id", "")
                full_text = result.data.get("full_text", "")
                if full_text:
                    evidence.append(f"[SOURCE: {source_id}]\n{full_text}")

            elif "provisions" in result.data:
                # list_statute_articles search results - include full text, not just provision_name
                for prov in result.data["provisions"]:
                    source_id = prov.get("doc_id") or prov.get("statute_id", "")
                    # Use full_text if available, otherwise provision_name
                    text = prov.get("full_text", prov.get("provision_name", ""))
                    if text:
                        evidence.append(f"[SOURCE: {source_id}]\n{text}")

            elif "articles" in result.data:
                # list_statute_articles by ID
                statute_id = result.data.get("statute_id", "")
                for article in result.data["articles"]:
                    text = article.get("text", "")
                    if text:
                        chunk_idx = article.get('chunk_index', '')
                        source_id = f"{statute_id}_chunk_{chunk_idx}" if chunk_idx else statute_id
                        evidence.append(f"[SOURCE: {source_id}]\n{text}")

        return evidence

    def _summarize_evidence(self, tool_results: list[ToolResult]) -> str:
        """Create a summary of available evidence."""
        parts = []

        for result in tool_results:
            if not result.success:
                continue

            if "results" in result.data:
                rows = result.data["results"]
                if not rows:
                    # An empty case search must not cancel a successful statute lookup.
                    continue
                count = len(rows)
                query = result.data.get("query", "")
                if "case_id" in rows[0]:
                    parts.append(f"Search '{query}': {count} cases found")
                    continue
                # Include provision names from top results
                top_provisions = []
                for item in result.data.get("results", [])[:3]:
                    prov_name = item.get("provision_name", "")
                    if prov_name:
                        top_provisions.append(prov_name)
                if top_provisions:
                    parts.append(f"Search '{query}': {count} statute provisions found - {', '.join(top_provisions)}")
                else:
                    parts.append(f"Search '{query}': {count} statute provisions found")

            elif "full_text" in result.data:
                source_id = result.data.get("statute_id") or result.data.get("case_id", "")
                provision_name = result.data.get("provision_name", "")
                if provision_name:
                    parts.append(f"Full document: {source_id} ({provision_name})")
                else:
                    parts.append(f"Full document: {source_id}")

            elif "provisions" in result.data:
                count = result.data.get("count", 0)
                query = result.data.get("query", "")
                top_provisions = []
                for prov in result.data.get("provisions", [])[:3]:
                    prov_name = prov.get("provision_name", "")
                    if prov_name:
                        top_provisions.append(prov_name)
                if top_provisions:
                    parts.append(f"Provision search '{query}': {count} provisions found - {', '.join(top_provisions)}")
                else:
                    parts.append(f"Provision search '{query}': {count} provisions found")

            elif "articles" in result.data:
                count = result.data.get("count", 0)
                statute_id = result.data.get("statute_id", "")
                parts.append(f"Statute {statute_id}: {count} articles/sections")

        return "; ".join(parts) if parts else "No evidence available"

    def _is_evidence_insufficient(self, question: str, evidence_summary: str) -> bool:
        """Check if evidence is likely insufficient."""
        # Simple heuristic: if no specific legal content found
        if "No evidence" in evidence_summary:
            return True
        # Check for "0 statute" as a whole word (not part of "10 statute", "20 statute", etc.)
        import re
        if re.search(r'\b0\s+statute\b', evidence_summary):
            return True

        # For broad questions, check if we have relevant provisions
        question_lower = question.lower()
        if any(term in question_lower for term in ["fundamental right", "part iii", "guaranteed under the indian constitution"]):
            # Check if evidence mentions key fundamental rights articles
            key_articles = ["14", "15", "16", "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31", "32"]
            has_key_article = any(f"Article {art}" in evidence_summary or f"article {art}" in evidence_summary.lower() for art in key_articles)
            if not has_key_article:
                return True

        return False

    def _build_context(self, evidence_texts: list[str]) -> str:
        """Build context string from evidence, respecting max length."""
        context_parts = []
        total_chars = 0

        for i, text in enumerate(evidence_texts):
            if total_chars + len(text) > self.max_context_chars:
                # Truncate last piece to fit
                remaining = self.max_context_chars - total_chars
                if remaining > 200:
                    context_parts.append(text[:remaining] + "... [truncated]")
                break
            context_parts.append(text)
            total_chars += len(text)

        return "\n\n---\n\n".join(context_parts)

    def _generate_with_llm(self, question: str, context: str) -> tuple[str, dict[str, int]]:
        """Generate answer using LLM. Returns (content, token_usage_dict)."""
        if self.llm_provider is None:
            # Use default provider
            return self._generate_with_default(question, context)

        prompt = f"""EVIDENCE:
{context}

QUESTION: {question}

Answer the question using ONLY the provided evidence. Cite sources as [SOURCE: source_id] or [SOURCE: source_id: "quoted text"].
The source_id is the EXACT ID shown in the evidence (e.g., statute_candidates_123_0, dev_queries_456_8).
If evidence is insufficient, start with "INSUFFICIENT_EVIDENCE: " and explain what's missing."""

        from ..config import get_settings
        llm = get_settings().llm
        request = LLMRequest(
            prompt=prompt,
            system_prompt=SYSTEM_PROMPT_LEGAL_QA,
            temperature=llm.temperature,
            max_tokens=llm.max_tokens,
        )

        response = self.llm_provider.generate(request)

        if not response.success:
            logger.warning("llm_generation_failed", error=response.error)
            return f"INSUFFICIENT_EVIDENCE: LLM generation failed - {response.error}", {"total": 0, "prompt": 0, "completion": 0, "reasoning": 0}

        # Extract token usage from response metadata
        token_usage = {
            "total": response.tokens_used,
            "prompt": response.metadata.get("prompt_tokens", 0),
            "completion": response.metadata.get("completion_tokens", 0),
            "reasoning": response.metadata.get("reasoning_tokens", 0),
        }

        return response.content, token_usage

    def _generate_with_default(self, question: str, context: str) -> tuple[str, dict[str, int]]:
        """Generate answer using default provider (mock or configured)."""
        try:
            prompt = f"""EVIDENCE:
{context}

QUESTION: {question}

Answer the question using ONLY the provided evidence. Cite sources as [SOURCE: source_id] or [SOURCE: source_id: "quoted text"].
The source_id is the EXACT ID shown in the evidence (e.g., statute_candidates_123_0, dev_queries_456_8).
If evidence is insufficient, start with "INSUFFICIENT_EVIDENCE: " and explain what's missing."""

            from ..config import get_settings
            llm = get_settings().llm
            response = generate(
                prompt=prompt,
                system_prompt=SYSTEM_PROMPT_LEGAL_QA,
                temperature=llm.temperature,
                max_tokens=llm.max_tokens,
            )

            if not response.success:
                return f"INSUFFICIENT_EVIDENCE: Generation failed - {response.error}", {"total": 0, "prompt": 0, "completion": 0, "reasoning": 0}

            token_usage = {
                "total": response.tokens_used,
                "prompt": response.metadata.get("prompt_tokens", 0),
                "completion": response.metadata.get("completion_tokens", 0),
                "reasoning": response.metadata.get("reasoning_tokens", 0),
            }

            return response.content, token_usage

        except Exception as e:
            logger.error("default_generation_failed", error=str(e))
            return f"INSUFFICIENT_EVIDENCE: Generation error - {str(e)}", {"total": 0, "prompt": 0, "completion": 0, "reasoning": 0}

    def _create_insufficient_evidence_answer(
        self,
        question: str,
        evidence_summary: str,
        tool_trace: list[dict[str, Any]] | None,
    ) -> GeneratedAnswer:
        """Create an INSUFFICIENT_EVIDENCE answer."""
        answer_text = (
            f"INSUFFICIENT_EVIDENCE: The available evidence does not contain sufficient information "
            f"to answer this legal question authoritatively.\n\n"
            f"Evidence summary: {evidence_summary}\n\n"
            f"To answer this question, the following would be needed:\n"
            f"- Relevant statute provisions directly addressing the legal issue\n"
            f"- Applicable case law precedents from Indian courts\n"
            f"- Specific section/article references with full text"
        )

        return GeneratedAnswer(
            question=question,
            answer=answer_text,
            status=AnswerStatus.INSUFFICIENT_EVIDENCE,
            citations=[],
            evidence_strength=EvidenceStrength.INSUFFICIENT,
            tool_trace=tool_trace or [],
            tokens_used=0,
            prompt_tokens=0,
            completion_tokens=0,
            reasoning_tokens=0,
            metadata={
                "evidence_summary": evidence_summary,
                "reason": "Insufficient relevant evidence retrieved",
            }
        )

    def _determine_status(
        self,
        answer_text: str,
        verification: VerificationResult | None,
    ) -> AnswerStatus:
        """Determine final answer status."""
        if answer_text.startswith("INSUFFICIENT_EVIDENCE"):
            return AnswerStatus.INSUFFICIENT_EVIDENCE

        if verification and verification.overall_strength == EvidenceStrength.INSUFFICIENT:
            return AnswerStatus.INSUFFICIENT_EVIDENCE

        return AnswerStatus.ANSWERED


def create_answer_generator(
    llm_provider: LLMProvider | None = None,
    legal_tools: LegalTools | None = None,
    **kwargs
) -> AnswerGenerator:
    """
    Factory function to create AnswerGenerator with default dependencies.

    Args:
        llm_provider: LLM provider (uses default if None)
        legal_tools: LegalTools instance for evidence policy
        **kwargs: Additional AnswerGenerator parameters

    Returns:
        Configured AnswerGenerator
    """
    evidence_policy = None
    if legal_tools:
        from ..config import get_settings
        settings = get_settings()
        ep_config = settings.evidence_policy
        evidence_policy = EvidencePolicy(
            legal_tools=legal_tools,
            min_support_threshold=ep_config.min_support_threshold,
            require_source_validation=ep_config.require_source_validation,
            verification_backend=ep_config.verification_backend,
            crossencoder_model=ep_config.crossencoder_model,
            nli_model=ep_config.nli_model,
            nli_entailment_threshold=ep_config.nli_entailment_threshold,
            nli_contradiction_threshold=ep_config.nli_contradiction_threshold,
            enable_negation_detection=ep_config.enable_negation_detection,
            device=ep_config.device,
        )

    if llm_provider is None:
        from ..llm import get_default_provider
        llm_provider = get_default_provider()

    # Increase max context for broad constitutional questions
    if 'max_context_chars' not in kwargs:
        kwargs['max_context_chars'] = 50000

    return AnswerGenerator(
        llm_provider=llm_provider,
        evidence_policy=evidence_policy,
        **kwargs
    )