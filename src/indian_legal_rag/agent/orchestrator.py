"""
Agentic RAG Orchestrator for Indian Legal Agentic RAG.

Core orchestration logic that coordinates legal research tools with bounded execution,
evidence tracking, and structured final responses.
"""

import time
import uuid
import re
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING
from enum import Enum
from pathlib import Path

from ..config import get_settings
from ..logging_config import get_logger
from ..tools import LegalTools, ToolResult, RetrievalBackend
from .evidence_policy import EvidencePolicy

if TYPE_CHECKING:
    from ..generation import AnswerGenerator, GeneratedAnswer

logger = get_logger(__name__)

# Legal topic keywords for query decomposition
FUNDAMENTAL_RIGHTS_ARTICLES = {
    "equality": ["Article 14", "Article 15", "Article 16", "Article 17", "Article 18"],
    "freedom": ["Article 19", "Article 20", "Article 21", "Article 22"],
    "exploitation": ["Article 23", "Article 24"],
    "religion": ["Article 25", "Article 26", "Article 27", "Article 28"],
    "cultural": ["Article 29", "Article 30"],
    "remedies": ["Article 32"],
}

BROAD_LEGAL_TOPICS = {
    "fundamental rights": [
        # Broad queries
        "fundamental rights guaranteed under Indian Constitution",
        "Part III Constitution of India fundamental rights",
        # Right to Equality (Articles 14-18)
        "Article 14 equality before law equal protection",
        "Article 15 prohibition discrimination religion race caste sex",
        "Article 16 equality opportunity public employment",
        "Article 17 abolition untouchability",
        "Article 18 abolition titles",
        # Right to Freedom (Articles 19-22)
        "Article 19 freedom speech expression assembly association movement residence profession",
        "Article 20 protection conviction offences ex post facto double jeopardy self incrimination",
        "Article 21 protection life personal liberty due process",
        "Article 22 protection arrest detention preventive detention",
        # Right Against Exploitation (Articles 23-24)
        "Article 23 prohibition traffic human beings forced labor",
        "Article 24 prohibition child labor factories",
        # Right to Freedom of Religion (Articles 25-28)
        "Article 25 freedom conscience religion profession practice propagation",
        "Article 26 freedom manage religious affairs",
        "Article 27 freedom taxes religious purposes",
        "Article 28 freedom religious instruction educational institutions",
        # Cultural and Educational Rights (Articles 29-30)
        "Article 29 protection minorities culture language script",
        "Article 30 minorities right establish administer educational institutions",
        # Right to Property (Article 31 - repealed)
        "Article 31 property right",
        # Right to Constitutional Remedies (Article 32)
        "Article 32 constitutional remedies writ jurisdiction supreme court",
    ],
    "directive principles": [
        # Broad queries
        "directive principles of state policy",
        "Part IV Constitution of India directive principles",
        # Directive Principles articles (36-51)
        "Article 36 definition state",
        "Article 37 application of principles",
        "Article 38 social order welfare state",
        "Article 39 principles of policy",
        "Article 39A equal justice free legal aid",
        "Article 40 village panchayats",
        "Article 41 right to work education public assistance",
        "Article 42 just humane conditions work maternity relief",
        "Article 43 living wage workers",
        "Article 43A participation workers management",
        "Article 44 uniform civil code",
        "Article 45 early childhood care education",
        "Article 46 promotion educational economic interests weaker sections",
        "Article 47 nutrition standard of living public health",
        "Article 48 agriculture animal husbandry",
        "Article 48A protection environment forests wildlife",
        "Article 49 protection monuments places objects national importance",
        "Article 50 separation judiciary executive",
        "Article 51 promotion international peace security",
    ],
    "constitution": [
        "Constitution of India",
        "Indian Constitution provisions",
    ],
    "contract law": [
        "Indian Contract Act 1872",
        "contract formation India",
        "breach of contract India",
    ],
    "criminal law": [
        "Indian Penal Code 1860",
        "Code of Criminal Procedure 1973",
        "criminal law India",
    ],
    "civil procedure": [
        "Code of Civil Procedure 1908",
        "civil procedure India",
    ],
}


class ToolCallStatus(Enum):
    """Status of a tool call."""
    SUCCESS = "success"
    FAILED = "failed"
    TIMEOUT = "timeout"
    SKIPPED = "skipped"


@dataclass
class ToolCall:
    """Record of a single tool call."""
    call_id: str
    tool_name: str
    arguments: dict[str, Any]
    result: ToolResult | None = None
    status: ToolCallStatus = ToolCallStatus.SUCCESS
    error: str | None = None
    execution_time_ms: float = 0.0
    iteration: int = 0


@dataclass
class OrchestratorState:
    """Current state of the orchestrator."""
    question: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    evidence: list[ToolResult] = field(default_factory=list)
    iterations: int = 0
    total_tool_calls: int = 0
    start_time: float = field(default_factory=time.time)
    finished: bool = False
    final_answer: "GeneratedAnswer | None" = None
    termination_reason: str = ""


@dataclass
class OrchestratorConfig:
    """Configuration for the orchestrator."""
    max_tool_calls: int = 10
    max_iterations: int = 5
    enable_case_tools: bool = True
    enable_statute_tools: bool = True
    enable_full_document_lookup: bool = True
    default_top_k: int = 10
    default_backend: RetrievalBackend = RetrievalBackend.RRF
    tool_timeout_seconds: float = 30.0
    evidence_threshold: float = 0.3


class LegalAgentOrchestrator:
    """
    Main orchestrator for agentic legal RAG.

    Coordinates the 5 legal research tools:
    1. search_cases - Search case law corpus
    2. get_case_content - Retrieve full case content
    3. search_statutes - Search statute provisions
    4. get_statute_content - Retrieve full statute provision
    5. list_statute_articles - List articles/sections of a statute

    Enforces bounds: max_tool_calls, max_iterations, timeouts.
    Records execution trace for transparency.
    """

    def __init__(
        self,
        legal_tools: LegalTools | None = None,
        answer_generator: "AnswerGenerator | None" = None,
        config: OrchestratorConfig | None = None,
    ):
        self.legal_tools = legal_tools or self._create_default_tools()
        self.answer_generator = answer_generator
        self.config = config or self._create_default_config()

        # Initialize evidence policy if legal_tools available
        self.evidence_policy = EvidencePolicy(legal_tools=self.legal_tools)

        # Initialize answer generator if not provided
        if self.answer_generator is None:
            from ..generation import create_answer_generator
            self.answer_generator = create_answer_generator(
                legal_tools=self.legal_tools,
            )

    def _create_default_tools(self) -> LegalTools:
        """Create default LegalTools instance."""
        settings = get_settings()
        return LegalTools(
            index_dir=settings.paths.index_dir,
            processed_dir=settings.paths.processed_data_dir,
            default_backend=RetrievalBackend.RRF,
            default_top_k=settings.retrieval.default_top_k,
            rrf_k=settings.retrieval.rrf_k,
        )

    def _create_default_config(self) -> OrchestratorConfig:
        """Create default config from settings."""
        settings = get_settings()
        return OrchestratorConfig(
            max_tool_calls=settings.agent.max_tool_calls,
            max_iterations=settings.agent.max_iterations,
            enable_case_tools=settings.agent.enable_case_tools,
            enable_statute_tools=settings.agent.enable_statute_tools,
            enable_full_document_lookup=settings.agent.enable_full_document_lookup,
            default_top_k=settings.retrieval.default_top_k,
            default_backend=RetrievalBackend.RRF,
            evidence_threshold=settings.agent.evidence_threshold,
        )

    def answer_question(self, question: str) -> "GeneratedAnswer":
        """
        Main entry point: answer a legal question using agentic RAG.

        Args:
            question: Natural language legal question

        Returns:
            GeneratedAnswer with full tool trace and citations
        """
        logger.info("orchestrator_start", question=question[:100])

        state = OrchestratorState(question=question)

        try:
            # Run the agentic loop
            self._run_agentic_loop(state)

            # Generate final answer
            final_answer = self.answer_generator.generate_answer(
                question=question,
                tool_results=state.evidence,
                tool_trace=[self._tool_call_to_dict(tc) for tc in state.tool_calls],
            )

            state.final_answer = final_answer
            state.finished = True
            state.termination_reason = "completed"

            logger.info(
                "orchestrator_complete",
                question=question[:100],
                tool_calls=state.total_tool_calls,
                iterations=state.iterations,
                status=final_answer.status.value,
            )

            return final_answer

        except Exception as e:
            logger.error("orchestrator_error", question=question[:100], error=str(e))
            state.finished = True
            state.termination_reason = f"error: {str(e)}"

            # Return error answer
            from ..generation import AnswerStatus, GeneratedAnswer
            return GeneratedAnswer(
                question=question,
                answer=f"ERROR: Orchestrator failed - {str(e)}",
                status=AnswerStatus.ERROR,
                tool_trace=[self._tool_call_to_dict(tc) for tc in state.tool_calls],
                metadata={"error": str(e), "termination_reason": state.termination_reason},
            )

    def _run_agentic_loop(self, state: OrchestratorState):
        """
        Run the main agentic loop with bounded iterations and tool calls.
        """
        while not self._should_terminate(state):
            state.iterations += 1
            logger.debug("orchestrator_iteration", iteration=state.iterations)

            # Decide next tool calls based on current evidence
            tool_calls = self._plan_tool_calls(state)

            if not tool_calls:
                logger.info("orchestrator_no_more_tools", iteration=state.iterations)
                break

            # Execute tool calls
            for tool_name, arguments in tool_calls:
                if self._should_terminate(state):
                    break

                result = self._execute_tool(state, tool_name, arguments)
                state.tool_calls.append(result)

                # Add successful results to evidence
                if result.status == ToolCallStatus.SUCCESS and result.result and result.result.success:
                    state.evidence.append(result.result)

                state.total_tool_calls += 1

            # Check if we have sufficient evidence
            if self._has_sufficient_evidence(state):
                logger.info("orchestrator_sufficient_evidence", iteration=state.iterations)
                break

    def _should_terminate(self, state: OrchestratorState) -> bool:
        """Check if orchestrator should terminate."""
        if state.total_tool_calls >= self.config.max_tool_calls:
            state.termination_reason = "max_tool_calls_reached"
            return True

        if state.iterations >= self.config.max_iterations:
            state.termination_reason = "max_iterations_reached"
            return True

        # Check timeout
        elapsed = time.time() - state.start_time
        if elapsed > self.config.tool_timeout_seconds * self.config.max_tool_calls:
            state.termination_reason = "overall_timeout"
            return True

        return False

    def _extract_statute_query(self, question: str) -> str:
        """Extract statute-focused query from question."""
        # Remove case-specific terms, focus on statutory language
        q = question
        # Keep legal terms that suggest statute lookup
        return q

    def _extract_case_query(self, question: str) -> str:
        """Extract case law-focused query from question."""
        # Focus on precedent, judgment, case law terms
        return question

    def _generate_sub_queries(self, question: str) -> list[str]:
        """
        Generate sub-queries for broad legal questions.

        This implements query decomposition: breaking broad questions into
        specific sub-queries targeting individual legal provisions.
        """
        question_lower = question.lower()
        sub_queries = []

        # Check if this is a specific article/section question (should NOT decompose)
        # Pattern: "What does Article X say", "What does Section X say", "Article X of the Constitution"
        import re
        if re.search(r'\b(?:article|section)\s+\d+[a-z]?\b', question_lower):
            # This is a specific article/section question - don't decompose
            return [question]

        # Check for fundamental rights questions - ONLY broad questions, not specific article questions
        # Broad terms that indicate a general question about fundamental rights
        broad_fundamental_rights_terms = [
            "fundamental right", "part iii", "guaranteed under",
            "what are the fundamental", "list fundamental", "all fundamental",
            "freedom of movement", "walk freely", "right to move", "move freely"
        ]
        if any(term in question_lower for term in broad_fundamental_rights_terms):
            sub_queries.extend(BROAD_LEGAL_TOPICS.get("fundamental rights", []))

        # Check for directive principles
        elif any(term in question_lower for term in ["directive principle", "part iv", "what are the directive", "list directive", "all directive"]):
            sub_queries.extend(BROAD_LEGAL_TOPICS.get("directive principles", []))

        # Check for constitution general questions - only if it's a broad question about the constitution
        elif "constitution" in question_lower and len(question.split()) < 10:
            # Exclude questions that ask about specific provisions
            if not re.search(r'\b(?:article|section|part|schedule)\s+\d+', question_lower):
                sub_queries.extend(BROAD_LEGAL_TOPICS.get("constitution", []))

        # Check for contract law
        elif any(term in question_lower for term in ["contract", "agreement", "breach", "consideration", "offer", "acceptance"]):
            sub_queries.extend(BROAD_LEGAL_TOPICS.get("contract law", []))

        # Check for criminal law
        elif any(term in question_lower for term in ["criminal", "ipc", "penal code", "crpc", "criminal procedure", "arrest", "bail", "fir"]):
            sub_queries.extend(BROAD_LEGAL_TOPICS.get("criminal law", []))

        # Check for civil procedure
        elif any(term in question_lower for term in ["civil procedure", "cpc", "suit", "plaint", "decree", "execution"]):
            sub_queries.extend(BROAD_LEGAL_TOPICS.get("civil procedure", []))

        # If no specific topic matched, return the original question
        if not sub_queries:
            return [question]

        # Add the original question as well
        sub_queries.insert(0, question)
        return sub_queries

    def _plan_tool_calls(self, state: OrchestratorState) -> list[tuple[str, dict[str, Any]]]:
        """
        Plan next tool calls based on question and current evidence.

        This is a rule-based planner. In a more advanced version, this could use an LLM.
        """
        question = state.question.lower()
        calls = []

        # Track what we've already done
        done_searches = set()
        done_lookups = set()

        for tc in state.tool_calls:
            if tc.tool_name in ("search_statutes", "search_cases"):
                key = (tc.tool_name, tc.arguments.get("query", ""))
                done_searches.add(key)
            elif tc.tool_name in ("get_statute_content", "get_case_content", "list_statute_articles"):
                key = (tc.tool_name, tc.arguments.get("statute_id") or tc.arguments.get("case_id") or tc.arguments.get("search_query", ""))
                done_lookups.add(key)

        # Determine if this is a broad fundamental rights question (for call limits)
        question_lower = state.question.lower()
        is_broad_fundamental_rights = any(term in question_lower for term in [
            "fundamental right", "part iii", "guaranteed under the indian constitution",
            "freedom of movement", "walk freely", "right to move", "move freely"
        ])
        is_broad_directive_principles = any(term in question_lower for term in [
            "directive principle", "part iv", "directive principles of state policy"
        ])

        # Strategy: For broad questions, generate sub-queries and search each
        sub_queries = self._generate_sub_queries(state.question)

        # If we're on the first iteration (iterations=1 after increment) and have sub-queries, use them
        if state.iterations == 1 and len(sub_queries) > 1:
            # For broad fundamental rights questions, use a MORE EFFICIENT strategy:
            # 1. One broad search for "Part III fundamental rights Constitution of India" with high top_k
            # 2. Then fetch full content for key articles
            # This avoids 26 separate searches that exhaust tool call budget
            if is_broad_fundamental_rights and self.config.enable_statute_tools:
                broad_query = "Part III fundamental rights Constitution of India"
                if ("search_statutes", broad_query) not in done_searches:
                    calls.append(("search_statutes", {
                        "query": broad_query,
                        "top_k": 100,  # High top_k to get many articles in one search
                        "backend": self.config.default_backend,
                        "include_text": True,
                    }))

                # Also search cases for the original question
                if self.config.enable_case_tools:
                    case_query = self._extract_case_query(state.question)
                    if case_query and ("search_cases", case_query) not in done_searches:
                        calls.append(("search_cases", {
                            "query": case_query,
                            "top_k": self.config.default_top_k,
                            "backend": self.config.default_backend,
                        }))
            elif is_broad_directive_principles and self.config.enable_statute_tools:
                # Similar efficient strategy for Directive Principles
                broad_query = "Part IV directive principles of state policy Constitution of India"
                if ("search_statutes", broad_query) not in done_searches:
                    calls.append(("search_statutes", {
                        "query": broad_query,
                        "top_k": 100,  # High top_k to get many articles in one search
                        "backend": self.config.default_backend,
                        "include_text": True,
                    }))

                # Also search cases for the original question
                if self.config.enable_case_tools:
                    case_query = self._extract_case_query(state.question)
                    if case_query and ("search_cases", case_query) not in done_searches:
                        calls.append(("search_cases", {
                            "query": case_query,
                            "top_k": self.config.default_top_k,
                            "backend": self.config.default_backend,
                        }))
            else:
                # Original sub-query strategy for other broad topics
                if self.config.enable_statute_tools:
                    # Allow more searches for broad constitutional questions - search all sub-queries
                    max_searches = len(sub_queries) if (is_broad_fundamental_rights or is_broad_directive_principles) else 3
                    for sq in sub_queries:
                        if ("search_statutes", sq) not in done_searches:
                            calls.append(("search_statutes", {
                                "query": sq,
                                "top_k": self.config.default_top_k,
                                "backend": self.config.default_backend,
                                "include_text": True,
                            }))
                            if len(calls) >= max_searches:
                                break

                # Search cases for the original question only (case law is less structured)
                if self.config.enable_case_tools:
                    case_query = self._extract_case_query(state.question)
                    if case_query and ("search_cases", case_query) not in done_searches:
                        calls.append(("search_cases", {
                            "query": case_query,
                            "top_k": self.config.default_top_k,
                            "backend": self.config.default_backend,
                        }))

        # For broad fundamental rights questions, on iteration 2+, check for missing articles and search them
        if is_broad_fundamental_rights and state.iterations >= 2 and self.config.enable_statute_tools:
            # Collect all article numbers we've already found from search results
            found_articles = set()
            for ev in state.evidence:
                if hasattr(ev, 'data') and ev.data and "results" in ev.data:
                    for item in ev.data["results"]:
                        provision_name = item.get("provision_name", "")
                        article_match = re.search(r'Article\s+(\d+[A-Z]?)', provision_name, re.IGNORECASE)
                        if article_match:
                            article_str = article_match.group(1)
                            # Only add numeric article numbers (skip things like 51A)
                            if article_str.isdigit():
                                found_articles.add(int(article_str))
                elif hasattr(ev, 'data') and ev.data and "full_text" in ev.data:
                    provision_name = ev.data.get("provision_name") or ev.data.get("full_text", "")[:100]
                    article_match = re.search(r'Article\s+(\d+[A-Z]?)', provision_name, re.IGNORECASE)
                    if article_match:
                        article_str = article_match.group(1)
                        if article_str.isdigit():
                            found_articles.add(int(article_str))

            # Check which fundamental rights articles (12-35) are missing
            all_fr_articles = set(range(12, 36))
            missing_articles = sorted(all_fr_articles - found_articles)

            # Search for missing articles (up to 5 per iteration to stay within limits)
            for article_num in missing_articles[:5]:
                query = f"Article {article_num} Constitution of India"
                if ("search_statutes", query) not in done_searches:
                    calls.append(("search_statutes", {
                        "query": query,
                        "top_k": 10,
                        "backend": self.config.default_backend,
                        "include_text": True,
                    }))

        # For broad directive principles questions, on iteration 2+, check for missing articles and search them
        if is_broad_directive_principles and state.iterations >= 2 and self.config.enable_statute_tools:
            # Collect all article numbers we've already found from search results
            found_articles = set()
            for ev in state.evidence:
                if hasattr(ev, 'data') and ev.data and "results" in ev.data:
                    for item in ev.data["results"]:
                        provision_name = item.get("provision_name", "")
                        article_match = re.search(r'Article\s+(\d+[A-Z]?)', provision_name, re.IGNORECASE)
                        if article_match:
                            article_str = article_match.group(1)
                            # Only add numeric article numbers (skip things like 51A)
                            if article_str.isdigit():
                                found_articles.add(int(article_str))
                elif hasattr(ev, 'data') and ev.data and "full_text" in ev.data:
                    provision_name = ev.data.get("provision_name") or ev.data.get("full_text", "")[:100]
                    article_match = re.search(r'Article\s+(\d+[A-Z]?)', provision_name, re.IGNORECASE)
                    if article_match:
                        article_str = article_match.group(1)
                        if article_str.isdigit():
                            found_articles.add(int(article_str))

            # Check which directive principles articles (36-51) are missing
            all_dp_articles = set(range(36, 52))
            missing_articles = sorted(all_dp_articles - found_articles)

            # Search for missing articles (up to 5 per iteration to stay within limits)
            for article_num in missing_articles[:5]:
                query = f"Article {article_num} Constitution of India"
                if ("search_statutes", query) not in done_searches:
                    calls.append(("search_statutes", {
                        "query": query,
                        "top_k": 10,
                        "backend": self.config.default_backend,
                        "include_text": True,
                    }))

        else:
            # Original logic for subsequent iterations or non-broad questions
            # Strategy: Always search statutes first if enabled
            if self.config.enable_statute_tools:
                statute_query = self._extract_statute_query(question)
                if statute_query and ("search_statutes", statute_query) not in done_searches:
                    calls.append(("search_statutes", {
                        "query": statute_query,
                        "top_k": self.config.default_top_k,
                        "backend": self.config.default_backend,
                        "include_text": True,
                    }))

            # Search cases if enabled
            if self.config.enable_case_tools:
                case_query = self._extract_case_query(question)
                if case_query and ("search_cases", case_query) not in done_searches:
                    calls.append(("search_cases", {
                        "query": case_query,
                        "top_k": self.config.default_top_k,
                        "backend": self.config.default_backend,
                    }))

        # Determine if this is a broad fundamental rights question (for call limits)
        question_lower = state.question.lower()
        is_broad_fundamental_rights = any(term in question_lower for term in [
            "fundamental right", "part iii", "guaranteed under the indian constitution",
            "freedom of movement", "walk freely", "right to move", "move freely"
        ])
        is_broad_directive_principles = any(term in question_lower for term in [
            "directive principle", "part iv", "directive principles of state policy"
        ])

        # If we have search results, do full document lookups for top results
        # This applies to BOTH broad and non-broad questions
        if self.config.enable_full_document_lookup and state.evidence:
            # Look up top statute results from ALL search results
            # Prioritize key fundamental rights articles for broad questions
            key_articles = {"14", "15", "16", "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31", "32"}
            # All fundamental rights articles (Part III: Articles 12-35)
            fundamental_rights_articles = {str(i) for i in range(12, 36)}
            # All directive principles articles (Part IV: Articles 36-51)
            directive_principles_articles = {str(i) for i in range(36, 52)}
            # Key Income Tax sections for tax queries
            key_income_tax_sections = {"68", "69", "69A", "69B", "69C", "69D", "131", "133", "133A", "142", "143", "144", "147", "148", "149", "153", "154", "45", "48", "54", "54F", "271", "276C"}

            # Collect all statute results with their article/section numbers
            all_results = []
            for ev in state.evidence:
                if hasattr(ev, 'data') and ev.data and "results" in ev.data:
                    for idx, item in enumerate(ev.data["results"]):
                        statute_id = item.get("statute_id", "")
                        provision_name = item.get("provision_name", "")
                        # Match both "Article X" and "Section X"
                        article_match = re.search(r'Article\s+(\d+[A-Z]?)', provision_name, re.IGNORECASE)
                        section_match = re.search(r'Section\s+(\d+[A-Z]?)', provision_name, re.IGNORECASE)
                        article_num = article_match.group(1) if article_match else None
                        section_num = section_match.group(1) if section_match else None
                        is_key_article = article_num in key_articles if article_num else False
                        is_key_section = section_num in key_income_tax_sections if section_num else False
                        is_key = is_key_article or is_key_section
                        # For broad fundamental rights questions, ONLY consider fundamental rights articles (12-35)
                        is_fundamental_right = article_num in fundamental_rights_articles if article_num else False
                        # For broad directive principles questions, ONLY consider directive principles articles (36-51)
                        is_directive_principle = article_num in directive_principles_articles if article_num else False
                        if is_broad_fundamental_rights and not is_fundamental_right:
                            continue  # Skip non-fundamental-rights articles for broad FR questions
                        if is_broad_directive_principles and not is_directive_principle:
                            continue  # Skip non-directive-principles articles for broad DP questions
                        all_results.append({
                            "statute_id": statute_id,
                            "article_num": article_num,
                            "section_num": section_num,
                            "is_key": is_key,
                            "is_fundamental_right": is_fundamental_right,
                            "is_directive_principle": is_directive_principle,
                            "provision_name": provision_name,
                            "order": idx,
                        })

            # Deduplicate by statute_id (keep first occurrence which has highest priority)
            seen_statute_ids = set()
            deduped_results = []
            for item in all_results:
                if item["statute_id"] not in seen_statute_ids:
                    seen_statute_ids.add(item["statute_id"])
                    deduped_results.append(item)

            # Sort: key articles first, then fundamental rights/directive principles articles, then by order in results
            if is_broad_fundamental_rights:
                deduped_results.sort(key=lambda x: (not x["is_key"], not x.get("is_fundamental_right", False), x["order"]))
            elif is_broad_directive_principles:
                deduped_results.sort(key=lambda x: (not x["is_key"], not x.get("is_directive_principle", False), x["order"]))
            else:
                deduped_results.sort(key=lambda x: (not x["is_key"], x["order"]))

            # Add full document lookups for top results (prioritizing key articles)
            # For broad fundamental rights/directive principles, allow MANY more lookups to cover all key articles
            # For tax/other specific queries, also allow more lookups to get key sections
            max_lookups = 30 if (is_broad_fundamental_rights or is_broad_directive_principles) else 10
            lookup_count = 0
            for item in deduped_results:
                if lookup_count >= max_lookups:
                    break
                statute_id = item["statute_id"]
                if statute_id and ("get_statute_content", statute_id) not in done_lookups:
                    calls.append(("get_statute_content", {
                        "statute_id": statute_id,
                        "include_chunks": True,
                    }))
                    # Track within this iteration to avoid duplicates
                    done_lookups.add(("get_statute_content", statute_id))
                    lookup_count += 1

        # Limit calls per iteration - increased for broad questions and tax/legal queries
        max_calls = 50 if (is_broad_fundamental_rights or is_broad_directive_principles) else 15
        return calls[:max_calls]

    def _execute_tool(
        self,
        state: OrchestratorState,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> ToolCall:
        """Execute a single tool call with timing and error handling."""
        call_id = str(uuid.uuid4())[:8]
        start_time = time.time()

        logger.info("tool_call_start", call_id=call_id, tool=tool_name, args=arguments)

        try:
            # Map tool names to methods
            tool_method = getattr(self.legal_tools, tool_name, None)
            if not tool_method:
                raise ValueError(f"Unknown tool: {tool_name}")

            # Execute with timeout handling
            result = tool_method(**arguments)

            execution_time_ms = (time.time() - start_time) * 1000

            tool_call = ToolCall(
                call_id=call_id,
                tool_name=tool_name,
                arguments=arguments,
                result=result,
                status=ToolCallStatus.SUCCESS if result.success else ToolCallStatus.FAILED,
                error=result.error if not result.success else None,
                execution_time_ms=execution_time_ms,
                iteration=state.iterations,
            )

            logger.info(
                "tool_call_complete",
                call_id=call_id,
                tool=tool_name,
                status=tool_call.status.value,
                time_ms=execution_time_ms,
            )

            return tool_call

        except Exception as e:
            execution_time_ms = (time.time() - start_time) * 1000
            logger.error("tool_call_error", call_id=call_id, tool=tool_name, error=str(e))

            return ToolCall(
                call_id=call_id,
                tool_name=tool_name,
                arguments=arguments,
                result=None,
                status=ToolCallStatus.FAILED,
                error=str(e),
                execution_time_ms=execution_time_ms,
                iteration=state.iterations,
            )

    def _has_sufficient_evidence(self, state: OrchestratorState) -> bool:
        """Check if we have sufficient evidence to answer."""
        if not state.evidence:
            return False

        # Count unique full document sources (not search results)
        full_doc_count = 0
        search_result_count = 0
        covered_articles = set()

        for ev in state.evidence:
            if hasattr(ev, 'data') and ev.data:
                if "full_text" in ev.data:
                    full_doc_count += 1
                    # Extract article numbers from provision_name (e.g., "Article 14 of The Constitution...")
                    provision_name = ev.data.get("provision_name") or ev.data.get("full_text", "")[:100]
                    article_match = re.search(r'Article\s+(\d+[A-Z]?)', provision_name, re.IGNORECASE)
                    if article_match:
                        covered_articles.add(article_match.group(1))
                    # Also check statute_id (for any that might have article in them)
                    statute_id = ev.data.get("statute_id", "")
                    article_match = re.search(r'Article\s+(\d+[A-Z]?)', statute_id, re.IGNORECASE)
                    if article_match:
                        covered_articles.add(article_match.group(1))
                    # Also check full_text for article references
                    full_text = ev.data.get("full_text", "")
                    article_matches = re.findall(r'Article\s+(\d+[A-Z]?)', full_text, re.IGNORECASE)
                    covered_articles.update(article_matches)
                elif "results" in ev.data:
                    search_result_count += ev.data.get("count", 0)
                    # Check search results for article coverage
                    for item in ev.data.get("results", []):
                        # Check provision_name in search results
                        provision_name = item.get("provision_name", "")
                        article_match = re.search(r'Article\s+(\d+[A-Z]?)', provision_name, re.IGNORECASE)
                        if article_match:
                            covered_articles.add(article_match.group(1))
                        # Also check statute_id
                        statute_id = item.get("statute_id", "")
                        article_match = re.search(r'Article\s+(\d+[A-Z]?)', statute_id, re.IGNORECASE)
                        if article_match:
                            covered_articles.add(article_match.group(1))

        # For broad questions about fundamental rights, check coverage of key articles
        question_lower = state.question.lower()
        is_broad_fundamental_rights = any(term in question_lower for term in [
            "fundamental right", "part iii", "guaranteed under the indian constitution",
            "freedom of movement", "walk freely", "right to move", "move freely"
        ])
        is_broad_directive_principles = any(term in question_lower for term in [
            "directive principle", "part iv", "directive principles of state policy"
        ])

        if is_broad_fundamental_rights:
            # Need coverage of at least 3 key fundamental rights articles FROM FULL DOCUMENTS
            key_articles = {"14", "15", "16", "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31", "32"}
            # Extract key articles ONLY from full documents (not search results)
            covered_key_from_full_docs = set()
            for ev in state.evidence:
                if hasattr(ev, 'data') and ev.data and "full_text" in ev.data:
                    provision_name = ev.data.get("provision_name") or ev.data.get("full_text", "")[:100]
                    article_match = re.search(r'Article\s+(\d+[A-Z]?)', provision_name, re.IGNORECASE)
                    if article_match and article_match.group(1) in key_articles:
                        covered_key_from_full_docs.add(article_match.group(1))

            # If no full documents yet, continue to fetch them
            if full_doc_count == 0:
                return False

            # If we have full docs but not enough key articles from them, continue searching
            if len(covered_key_from_full_docs) < 3:
                return False

            # Sufficient: at least 3 key fundamental rights articles from full documents
            return True

        if is_broad_directive_principles:
            # Need coverage of at least 3 key directive principles articles FROM FULL DOCUMENTS
            key_articles = {"36", "37", "38", "39", "39A", "40", "41", "42", "43", "43A", "44", "45", "46", "47", "48", "48A", "49", "50", "51"}
            # Extract key articles ONLY from full documents (not search results)
            covered_key_from_full_docs = set()
            for ev in state.evidence:
                if hasattr(ev, 'data') and ev.data and "full_text" in ev.data:
                    provision_name = ev.data.get("provision_name") or ev.data.get("full_text", "")[:100]
                    article_match = re.search(r'Article\s+(\d+[A-Z]?)', provision_name, re.IGNORECASE)
                    if article_match and article_match.group(1) in key_articles:
                        covered_key_from_full_docs.add(article_match.group(1))

            # If no full documents yet, continue to fetch them
            if full_doc_count == 0:
                return False

            # If we have full docs but not enough key articles from them, continue searching
            if len(covered_key_from_full_docs) < 3:
                return False

            # Sufficient: at least 3 key directive principles articles from full documents
            return True

        # Use config threshold for general cases
        threshold = self.config.evidence_threshold

        # Heuristic: at least 3 full documents OR we have search results but no full docs yet
        if full_doc_count >= 3:
            return True

        # If we have search results but haven't done full document lookups yet,
        # continue to allow full document lookup
        if search_result_count > 0 and full_doc_count == 0:
            return False

        # Default: need at least 1 full document
        if full_doc_count >= 1:
            # Also check if we have at least some relevant articles based on threshold
            if len(covered_articles) >= max(1, int(threshold * 10)):
                return True

        return full_doc_count >= 1

    def _tool_call_to_dict(self, tool_call: ToolCall) -> dict[str, Any]:
        """Convert ToolCall to dictionary for trace."""
        return {
            "call_id": tool_call.call_id,
            "tool_name": tool_call.tool_name,
            "arguments": tool_call.arguments,
            "status": tool_call.status.value,
            "error": tool_call.error,
            "execution_time_ms": tool_call.execution_time_ms,
            "iteration": tool_call.iteration,
            "result_summary": self._summarize_result(tool_call.result),
        }

    def _summarize_result(self, result: ToolResult | None) -> dict[str, Any]:
        """Summarize tool result for trace."""
        if not result:
            return {"success": False, "error": "No result"}

        summary = {"success": result.success}
        if result.success and result.data:
            if "results" in result.data:
                summary["type"] = "search"
                summary["count"] = result.data.get("count", 0)
            elif "full_text" in result.data:
                summary["type"] = "full_document"
                summary["source_id"] = result.data.get("statute_id") or result.data.get("case_id")
            elif "provisions" in result.data:
                summary["type"] = "provision_list"
                summary["count"] = result.data.get("count", 0)
            elif "articles" in result.data:
                summary["type"] = "article_list"
                summary["count"] = result.data.get("count", 0)
        else:
            summary["error"] = result.error

        return summary

    def get_execution_trace(self) -> list[dict[str, Any]]:
        """Get the execution trace from the last run."""
        # This would be populated during answer_question
        # For now, return empty - the trace is in the GeneratedAnswer
        return []


def create_orchestrator(
    legal_tools: LegalTools | None = None,
    answer_generator: "AnswerGenerator | None" = None,
    **config_kwargs
) -> LegalAgentOrchestrator:
    """
    Factory function to create orchestrator with default dependencies.

    Args:
        legal_tools: LegalTools instance (creates default if None)
        answer_generator: AnswerGenerator instance (creates default if None)
        **config_kwargs: Override OrchestratorConfig values

    Returns:
        Configured LegalAgentOrchestrator
    """
    config = OrchestratorConfig(**config_kwargs) if config_kwargs else None
    return LegalAgentOrchestrator(
        legal_tools=legal_tools,
        answer_generator=answer_generator,
        config=config,
    )