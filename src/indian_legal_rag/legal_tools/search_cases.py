"""
search_cases legal tool for Indian Legal Agentic RAG.

Searches case law by query using the retrieval system.
"""

from typing import Any
from dataclasses import dataclass

from ..retrieval.index_manager import IndexManager, SearchResult
from ..logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class CaseSearchResult:
    """Result from case search."""
    case_id: str
    case_name: str
    court: str
    date: str | None
    citation: str | None
    score: float
    snippet: str
    metadata: dict[str, Any]


class SearchCasesTool:
    """Tool for searching case law."""

    def __init__(self, index_manager: IndexManager):
        self.index_manager = index_manager

    def search(
        self,
        query: str,
        top_k: int = 10,
        court: str | None = None,
        date_range: tuple[str, str] | None = None,
    ) -> list[CaseSearchResult]:
        """
        Search for cases matching the query.

        Args:
            query: Search query
            top_k: Maximum number of results
            court: Optional court filter
            date_range: Optional (start_date, end_date) filter in YYYY-MM-DD format

        Returns:
            List of case search results
        """
        logger.info("search_cases", query=query, top_k=top_k)

        filter_metadata = {"source_type": ["precedent", "case"]}
        if court:
            filter_metadata["court"] = court

        results = self.index_manager.search(
            query=query,
            top_k=top_k,
            method="fused",
            filter_metadata=filter_metadata,
        )

        case_results = []
        for r in results:
            metadata = r.metadata
            # Extract snippet
            snippet = self._extract_snippet(r.text, query)

            case_results.append(CaseSearchResult(
                case_id=r.doc_id,
                case_name=metadata.get("case_name", "Unknown"),
                court=metadata.get("court", "Unknown"),
                date=metadata.get("date"),
                citation=metadata.get("citation"),
                score=r.score,
                snippet=snippet,
                metadata=metadata,
            ))

        logger.info("search_cases_complete", results=len(case_results))
        return case_results

    def _extract_snippet(self, text: str, query: str, max_length: int = 300) -> str:
        """Extract relevant snippet from text."""
        if len(text) <= max_length:
            return text

        # Find query terms in text
        query_terms = query.lower().split()
        text_lower = text.lower()

        best_pos = 0
        best_score = -1

        for i in range(0, len(text) - max_length, 50):
            window = text_lower[i:i + max_length]
            score = sum(1 for term in query_terms if term in window)
            if score > best_score:
                best_score = score
                best_pos = i

        snippet = text[best_pos:best_pos + max_length]
        if best_pos > 0:
            snippet = "..." + snippet
        if best_pos + max_length < len(text):
            snippet = snippet + "..."

        return snippet


def create_search_cases_tool(index_manager: IndexManager) -> SearchCasesTool:
    """Factory function to create search_cases tool."""
    return SearchCasesTool(index_manager)