"""
Agent module for Indian Legal Agentic RAG.
"""

from .evidence_policy import (
    EvidencePolicy,
    Citation,
    CitationStatus,
    EvidenceStrength,
    VerificationResult,
    EvidenceBundle,
    VerificationBackend,
    extract_citations_from_answer,
    format_citations_for_verification,
)
from .orchestrator import (
    LegalAgentOrchestrator,
    OrchestratorConfig,
    OrchestratorState,
    ToolCall,
    ToolCallStatus,
    create_orchestrator,
)

__all__ = [
    "EvidencePolicy",
    "Citation",
    "CitationStatus",
    "EvidenceStrength",
    "VerificationResult",
    "EvidenceBundle",
    "VerificationBackend",
    "extract_citations_from_answer",
    "format_citations_for_verification",
    "LegalAgentOrchestrator",
    "OrchestratorConfig",
    "OrchestratorState",
    "ToolCall",
    "ToolCallStatus",
    "create_orchestrator",
]