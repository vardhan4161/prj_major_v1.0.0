"""
Evidence Policy and Citation Verification for Indian Legal Agentic RAG.

Implements citation verification with source-ID validation and semantic support assessment.
Supports multiple verification backends: Jaccard (legacy), CrossEncoder, NLI, and Hybrid.
"""

import re
import logging
from dataclasses import dataclass, field
from typing import Any, Optional
from enum import Enum
from collections import defaultdict

from ..logging_config import get_logger
from ..tools import LegalTools, ToolResult

logger = get_logger(__name__)


class CitationStatus(Enum):
    """Citation verification status."""
    VERIFIED = "verified"               # Source ID exists and content semantically supports claim
    SOURCE_NOT_FOUND = "source_not_found"  # Source ID not found in corpus
    CONTENT_MISMATCH = "content_mismatch"  # Source found but content contradicts claim
    PARTIAL_SUPPORT = "partial_support"    # Source partially supports claim
    UNVERIFIED = "unverified"           # Cannot verify (e.g., mock mode, no backend)
    NEEDS_REVIEW = "needs_review"       # Uncertain - requires human review (low confidence, contradiction detected)
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"  # Not enough evidence to verify


class EvidenceStrength(Enum):
    """Evidence strength levels."""
    STRONG = "strong"       # Multiple sources, direct support
    MODERATE = "moderate"   # Single source, direct support
    WEAK = "weak"           # Indirect or partial support
    INSUFFICIENT = "insufficient"  # No supporting evidence


class VerificationBackend(Enum):
    """Verification backend types."""
    JACCARD = "jaccard"           # Legacy keyword overlap (fast, limited)
    CROSSENCODER = "crossencoder"  # Cross-encoder semantic similarity (accurate)
    NLI = "nli"                   # Natural Language Inference (entailment/contradiction)
    HYBRID = "hybrid"             # Combination of CrossEncoder + NLI


@dataclass
class Citation:
    """A single citation with verification status."""
    source_id: str  # Display ID (index document ID format: statute_candidates_584_0)
    source_type: str  # "statute" or "case"
    claim: str  # The claim being cited
    quoted_text: str | None = None  # Relevant text from source
    status: CitationStatus = CitationStatus.UNVERIFIED
    confidence: float = 0.0
    notes: str = ""
    # Lookup ID for fetching source content (numeric statute_id for statutes, case_id for cases)
    lookup_id: str | None = None
    # Additional metadata for cross-encoder/NLI
    entailment_score: float | None = None
    contradiction_score: float | None = None
    semantic_similarity: float | None = None


@dataclass
class VerificationResult:
    """Result of citation verification."""
    citations: list[Citation]
    overall_strength: EvidenceStrength
    verified_count: int
    total_count: int
    verification_rate: float
    summary: str
    # New fields for detailed analysis
    needs_review_count: int = 0
    contradiction_detected: bool = False


@dataclass
class EvidenceBundle:
    """Collection of evidence for a claim."""
    claim: str
    supporting_citations: list[Citation] = field(default_factory=list)
    contradicting_citations: list[Citation] = field(default_factory=list)
    strength: EvidenceStrength = EvidenceStrength.INSUFFICIENT


class EvidencePolicy:
    """
    Policy for evidence handling and citation verification.

    Provides:
    - Source-ID validation against known corpus
    - Semantic support assessment (claim vs. source content)
    - Evidence aggregation and strength assessment
    - Configurable verification backend (Jaccard, CrossEncoder, NLI, Hybrid)
    """

    def __init__(
        self,
        legal_tools: LegalTools | None = None,
        min_support_threshold: float = 0.6,
        require_source_validation: bool = True,
        verification_backend: str | VerificationBackend = VerificationBackend.CROSSENCODER,
        crossencoder_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2",
        nli_model: str = "cross-encoder/nli-deberta-v3-small",
        nli_entailment_threshold: float = 0.5,
        nli_contradiction_threshold: float = 0.5,
        enable_negation_detection: bool = True,
        device: str = "cpu",
    ):
        """
        Initialize EvidencePolicy.

        Args:
            legal_tools: LegalTools instance for fetching source content
            min_support_threshold: Minimum semantic similarity for VERIFIED status
            require_source_validation: Whether to validate source IDs against corpus
            verification_backend: Backend to use for semantic verification
            crossencoder_model: CrossEncoder model name for semantic similarity
            nli_model: NLI model name for entailment/contradiction detection
            nli_entailment_threshold: Threshold for entailment classification
            nli_contradiction_threshold: Threshold for contradiction classification
            enable_negation_detection: Whether to use NLI for negation detection
            device: Device to run models on (cpu or cuda)
        """
        self.legal_tools = legal_tools
        self.min_support_threshold = min_support_threshold
        self.require_source_validation = require_source_validation
        self.verification_backend = VerificationBackend(verification_backend) if isinstance(verification_backend, str) else verification_backend
        self.crossencoder_model_name = crossencoder_model
        self.nli_model_name = nli_model
        self.nli_entailment_threshold = nli_entailment_threshold
        self.nli_contradiction_threshold = nli_contradiction_threshold
        self.enable_negation_detection = enable_negation_detection
        self.device = device

        # Model instances (lazy loaded)
        self._crossencoder = None
        self._nli_model = None

        # Cache for source lookups
        self._source_cache: dict[str, str] = {}

        # Negation patterns for rule-based fallback
        self._negation_patterns = [
            r'\bnot\b', r'\bno\b', r'\bnever\b', r'\bnone\b',
            r'\bdoes not\b', r'\bdo not\b', r'\bdid not\b',
            r'\bis not\b', r'\bare not\b', r'\bwas not\b', r'\bwere not\b',
            r'\bhas not\b', r'\bhave not\b', r'\bhad not\b',
            r'\bwill not\b', r'\bwould not\b', r'\bcannot\b',
            r'\bwithout\b', r'\babsence of\b', r'\black of\b',
            r'\bdenies?\b', r'\brefutes?\b', r'\bcontradicts?\b',
        ]

    @property
    def crossencoder(self):
        """Lazy load CrossEncoder model."""
        if self._crossencoder is None and self.verification_backend in (VerificationBackend.CROSSENCODER, VerificationBackend.HYBRID):
            try:
                from sentence_transformers import CrossEncoder
                self._crossencoder = CrossEncoder(self.crossencoder_model_name, device=self.device)
                logger.info("crossencoder_loaded", model=self.crossencoder_model_name, device=self.device)
            except Exception as e:
                logger.error("crossencoder_load_failed", model=self.crossencoder_model_name, error=str(e))
                # Fallback to Jaccard
                self.verification_backend = VerificationBackend.JACCARD
        return self._crossencoder

    @property
    def nli_model(self):
        """Lazy load NLI model."""
        if self._nli_model is None and self.verification_backend in (VerificationBackend.NLI, VerificationBackend.HYBRID):
            try:
                from sentence_transformers import CrossEncoder
                self._nli_model = CrossEncoder(self.nli_model_name, device=self.device)
                logger.info("nli_model_loaded", model=self.nli_model_name, device=self.device)
            except Exception as e:
                logger.error("nli_load_failed", model=self.nli_model_name, error=str(e))
                # Fallback to CrossEncoder only
                if self.verification_backend == VerificationBackend.HYBRID:
                    self.verification_backend = VerificationBackend.CROSSENCODER
        return self._nli_model

    def verify_citations(
        self,
        citations: list[dict[str, Any]],
        answer_text: str,
    ) -> VerificationResult:
        """
        Verify a list of citations against the corpus.

        Args:
            citations: List of citation dicts with keys:
                - source_id: The document/source ID
                - source_type: "statute" or "case"
                - claim: The claim being supported
                - quoted_text: Optional quoted text from source
            answer_text: The full answer text for context

        Returns:
            VerificationResult with status for each citation
        """
        verified_citations = []

        for cite_dict in citations:
            citation = self._verify_single_citation(cite_dict)
            verified_citations.append(citation)

        # Assess overall evidence strength
        verified_count = sum(1 for c in verified_citations if c.status == CitationStatus.VERIFIED)
        needs_review_count = sum(1 for c in verified_citations if c.status == CitationStatus.NEEDS_REVIEW)
        total_count = len(verified_citations)
        verification_rate = verified_count / total_count if total_count > 0 else 0.0
        contradiction_detected = any(
            c.status == CitationStatus.CONTENT_MISMATCH and c.contradiction_score
            and c.contradiction_score > self.nli_contradiction_threshold
            for c in verified_citations
        )

        # Determine overall strength
        overall_strength = self._assess_overall_strength(verified_citations)

        # Generate summary
        summary = self._generate_verification_summary(verified_citations, verification_rate, needs_review_count)

        return VerificationResult(
            citations=verified_citations,
            overall_strength=overall_strength,
            verified_count=verified_count,
            total_count=total_count,
            verification_rate=verification_rate,
            summary=summary,
            needs_review_count=needs_review_count,
            contradiction_detected=contradiction_detected,
        )

    def _verify_single_citation(self, cite_dict: dict[str, Any]) -> Citation:
        """Verify a single citation."""
        source_id = cite_dict.get("source_id", "")
        source_type = cite_dict.get("source_type", "unknown")
        claim = cite_dict.get("claim", "")
        quoted_text = cite_dict.get("quoted_text")
        # lookup_id is the numeric ID used for fetching content (statute_id for statutes)
        lookup_id = cite_dict.get("lookup_id", source_id)

        citation = Citation(
            source_id=source_id,
            source_type=source_type,
            claim=claim,
            quoted_text=quoted_text,
            lookup_id=lookup_id,
        )

        # Step 1: Validate source ID exists in corpus
        # Use lookup_id for fetching content (numeric statute_id for statutes)
        if self.require_source_validation and self.legal_tools:
            source_content = self._fetch_source_content(lookup_id, source_type)
            if not source_content:
                citation.status = CitationStatus.SOURCE_NOT_FOUND
                citation.notes = f"Source ID '{lookup_id}' not found in {source_type} corpus"
                citation.confidence = 0.0
                return citation
        else:
            # Mock mode - assume source exists
            source_content = quoted_text or ""

        if self.require_source_validation and self.legal_tools:
            from ..citations import SOURCES, pinpoint
            normalized = " ".join(source_content.split())
            path = cite_dict.get("pinpoint")
            if path:
                doc = SOURCES.get(lookup_id)
                hit = pinpoint(doc["code"], doc["number"], path) if doc else None
                if not hit or len(hit.passages) != 1 or hit.passages[0] not in normalized:
                    citation.status = CitationStatus.SOURCE_NOT_FOUND
                    citation.notes = "Missing or ambiguous pinpoint"
                    return citation
                source_content = normalized = hit.passages[0]
            if quoted_text and " ".join(quoted_text.split()) not in normalized:
                citation.status = CitationStatus.CONTENT_MISMATCH
                citation.notes = "Quoted passage absent from cited source"
                return citation

        # Step 2: Semantic support assessment
        support_score, metadata = self._assess_semantic_support(claim, source_content, quoted_text)

        # Store metadata
        citation.semantic_similarity = metadata.get("semantic_similarity")
        citation.entailment_score = metadata.get("entailment_score")
        citation.contradiction_score = metadata.get("contradiction_score")

        # Step 3: Determine status based on scores and backend
        if metadata.get("contradiction_detected"):
            citation.status = CitationStatus.CONTENT_MISMATCH
            citation.confidence = metadata.get("contradiction_score", 1.0 - support_score)
            citation.notes = "Contradiction detected between claim and source content"
        elif support_score >= self.min_support_threshold:
            citation.status = CitationStatus.VERIFIED
            citation.confidence = support_score
            citation.notes = "Source content semantically supports the claim"
        elif support_score >= self.min_support_threshold * 0.5:
            citation.status = CitationStatus.PARTIAL_SUPPORT
            citation.confidence = support_score
            citation.notes = "Source content partially supports the claim"
        elif support_score < 0.2:
            # Very low support - likely mismatch
            citation.status = CitationStatus.CONTENT_MISMATCH
            citation.confidence = 1.0 - support_score
            citation.notes = "Source content does not support the claim"
        else:
            # Uncertain zone - needs review
            citation.status = CitationStatus.NEEDS_REVIEW
            citation.confidence = support_score
            citation.notes = "Insufficient evidence to verify; requires human review"

        return citation

    def _fetch_source_content(self, source_id: str, source_type: str) -> str | None:
        """Fetch full content of a source by ID."""
        cache_key = f"{source_type}:{source_id}"

        if cache_key in self._source_cache:
            return self._source_cache[cache_key]

        if not self.legal_tools:
            return None

        try:
            if source_type == "statute":
                result: ToolResult = self.legal_tools.get_statute_content(source_id, include_chunks=True)
            elif source_type == "case":
                result: ToolResult = self.legal_tools.get_case_content(source_id, max_chunks=None)
            else:
                return None

            if result.success and result.data:
                if source_type == "statute":
                    content = result.data.get("full_text", "")
                else:
                    content = result.data.get("full_text", "")

                self._source_cache[cache_key] = content
                return content

        except Exception as e:
            logger.warning("source_fetch_failed", source_id=source_id, source_type=source_type, error=str(e))

        return None

    def _assess_semantic_support(
        self,
        claim: str,
        source_content: str,
        quoted_text: str | None = None,
    ) -> tuple[float, dict[str, Any]]:
        """
        Assess semantic support between claim and source content.

        Returns:
            Tuple of (support_score, metadata_dict)
        """
        if not source_content or not claim:
            return 0.0, {"semantic_similarity": 0.0, "entailment_score": 0.0, "contradiction_score": 0.0}

        # Use quoted text if provided, otherwise use full source
        reference_text = quoted_text if quoted_text else source_content

        metadata = {
            "semantic_similarity": 0.0,
            "entailment_score": 0.0,
            "contradiction_score": 0.0,
            "contradiction_detected": False,
            "negation_mismatch": False,
        }

        # Dispatch to appropriate backend
        if self.verification_backend == VerificationBackend.JACCARD:
            score = self._assess_jaccard(claim, reference_text, quoted_text)
            metadata["semantic_similarity"] = score
            return score, metadata

        elif self.verification_backend == VerificationBackend.CROSSENCODER:
            score = self._assess_crossencoder(claim, reference_text)
            metadata["semantic_similarity"] = score
            return score, metadata

        elif self.verification_backend == VerificationBackend.NLI:
            score, nli_meta = self._assess_nli(claim, reference_text)
            metadata.update(nli_meta)
            return score, metadata

        elif self.verification_backend == VerificationBackend.HYBRID:
            return self._assess_hybrid(claim, reference_text)

        # Fallback
        return self._assess_jaccard(claim, reference_text), metadata

    def _assess_jaccard(self, claim: str, source_content: str, quoted_text: str | None = None) -> float:
        """Legacy Jaccard similarity assessment."""
        claim_words = set(self._normalize_text(claim).split())
        source_words = set(self._normalize_text(source_content).split())

        if not claim_words:
            return 0.0

        intersection = claim_words & source_words
        union = claim_words | source_words

        if not union:
            return 0.0

        jaccard = len(intersection) / len(union)

        # Boost if quoted text matches
        if quoted_text and quoted_text in source_content:
            jaccard = min(1.0, jaccard + 0.2)

        # Legal-specific boosters
        jaccard = self._apply_legal_boosters(claim, source_content, jaccard)

        return min(1.0, jaccard)

    def _assess_crossencoder(self, claim: str, source_content: str) -> float:
        """CrossEncoder-based semantic similarity assessment."""
        if not self.crossencoder:
            # Fallback to Jaccard if model not loaded
            return self._assess_jaccard(claim, source_content)

        try:
            # CrossEncoder expects pairs of (query, passage)
            score = self.crossencoder.predict([(claim, source_content)])
            # CrossEncoder outputs raw logits, apply sigmoid for probability-like score
            import math
            sigmoid_score = 1 / (1 + math.exp(-float(score[0])))
            return float(sigmoid_score)
        except Exception as e:
            logger.warning("crossencoder_failed", error=str(e))
            return self._assess_jaccard(claim, source_content)

    def _assess_nli(self, claim: str, source_content: str) -> tuple[float, dict[str, Any]]:
        """NLI-based entailment/contradiction assessment."""
        metadata = {
            "semantic_similarity": 0.0,
            "entailment_score": 0.0,
            "contradiction_score": 0.0,
            "contradiction_detected": False,
            "negation_mismatch": False,
        }

        if not self.nli_model:
            # Fallback to Jaccard if model not loaded
            score = self._assess_jaccard(claim, source_content)
            metadata["semantic_similarity"] = score
            return score, metadata

        try:
            # NLI model: premise = source_content, hypothesis = claim
            # This model (cross-encoder/nli-deberta-v3-small) outputs [contradiction, entailment, neutral]
            scores = self.nli_model.predict([(source_content, claim)])
            probs = self._softmax(scores[0])

            # Model output order: [contradiction, entailment, neutral]
            contradiction_score = float(probs[0])
            entailment_score = float(probs[1])
            neutral_score = float(probs[2])

            metadata["entailment_score"] = entailment_score
            metadata["contradiction_score"] = contradiction_score
            metadata["semantic_similarity"] = entailment_score  # Use entailment as support score

            # Detect contradiction
            if contradiction_score > self.nli_contradiction_threshold:
                metadata["contradiction_detected"] = True

            # Detect negation mismatch (claim has negation, source doesn't, or vice versa)
            if self.enable_negation_detection:
                claim_has_negation = self._has_negation(claim)
                source_has_negation = self._has_negation(source_content)
                if claim_has_negation != source_has_negation:
                    metadata["negation_mismatch"] = True
                    metadata["contradiction_detected"] = True
                    contradiction_score = max(contradiction_score, 0.7)

            # Support score is entailment probability
            support_score = entailment_score

            return support_score, metadata

        except Exception as e:
            logger.warning("nli_failed", error=str(e))
            score = self._assess_jaccard(claim, source_content)
            metadata["semantic_similarity"] = score
            return score, metadata

    def _assess_hybrid(self, claim: str, source_content: str) -> tuple[float, dict[str, Any]]:
        """Hybrid assessment: CrossEncoder for similarity + NLI for entailment/contradiction."""
        metadata = {
            "semantic_similarity": 0.0,
            "entailment_score": 0.0,
            "contradiction_score": 0.0,
            "contradiction_detected": False,
            "negation_mismatch": False,
        }

        # Get CrossEncoder similarity
        crossencoder_score = self._assess_crossencoder(claim, source_content)
        metadata["semantic_similarity"] = crossencoder_score

        # Get NLI scores if available
        if self.nli_model:
            _, nli_meta = self._assess_nli(claim, source_content)
            metadata["entailment_score"] = nli_meta["entailment_score"]
            metadata["contradiction_score"] = nli_meta["contradiction_score"]
            metadata["contradiction_detected"] = nli_meta["contradiction_detected"]
            metadata["negation_mismatch"] = nli_meta["negation_mismatch"]

            # Combine: use entailment as primary, modulated by crossencoder similarity
            support_score = nli_meta["entailment_score"] * crossencoder_score
        else:
            # CrossEncoder only fallback
            support_score = crossencoder_score

        return support_score, metadata

    def _softmax(self, logits: list[float]) -> list[float]:
        """Compute softmax probabilities."""
        import math
        max_logit = max(logits)
        exp_logits = [math.exp(l - max_logit) for l in logits]
        sum_exp = sum(exp_logits)
        return [e / sum_exp for e in exp_logits]

    def _has_negation(self, text: str) -> bool:
        """Check if text contains negation patterns."""
        text_lower = text.lower()
        for pattern in self._negation_patterns:
            if re.search(pattern, text_lower):
                return True
        return False

    def _normalize_text(self, text: str) -> str:
        """Normalize text for comparison."""
        # Remove extra whitespace, lowercase
        text = re.sub(r'\s+', ' ', text.lower().strip())
        # Remove punctuation except legal references
        text = re.sub(r'[^\w\s§\.\d]', ' ', text)
        return text

    def _apply_legal_boosters(self, claim: str, source_content: str, base_score: float) -> float:
        """Apply legal-domain specific scoring boosters."""
        score = base_score

        # Boost if claim contains statute section references that appear in source
        claim_sections = re.findall(r'(?:section|sec\.?|article|art\.?)\s*\d+[a-z]?', claim.lower())
        for section in claim_sections:
            if section in source_content.lower():
                score += 0.1

        # Boost if claim references specific act/statute name
        claim_acts = re.findall(r'\b(?:act|code|ordinance|regulation|rules?)\b', claim.lower())
        source_acts = re.findall(r'\b(?:act|code|ordinance|regulation|rules?)\b', source_content.lower())
        if claim_acts and source_acts:
            # Simple overlap check
            score += 0.05

        # Boost for case citations
        if re.search(r'\bv\.\s', claim.lower()) or re.search(r'\bversus\b', claim.lower()):
            if re.search(r'\bv\.\s', source_content.lower()) or re.search(r'\bversus\b', source_content.lower()):
                score += 0.1

        return min(1.0, score)

    def _assess_overall_strength(self, citations: list[Citation]) -> EvidenceStrength:
        """Assess overall evidence strength from verified citations."""
        verified = [c for c in citations if c.status == CitationStatus.VERIFIED]
        partial = [c for c in citations if c.status == CitationStatus.PARTIAL_SUPPORT]
        needs_review = [c for c in citations if c.status == CitationStatus.NEEDS_REVIEW]
        mismatched = [c for c in citations if c.status == CitationStatus.CONTENT_MISMATCH]
        source_not_found = [c for c in citations if c.status == CitationStatus.SOURCE_NOT_FOUND]

        # If there are NO verified or partial citations at all, evidence is INSUFFICIENT
        if not verified and not partial:
            return EvidenceStrength.INSUFFICIENT

        # If contradictions detected, downgrade strength
        if mismatched:
            if len(verified) >= 2:
                return EvidenceStrength.MODERATE
            return EvidenceStrength.WEAK

        # If many need review, indicate uncertainty
        if needs_review and len(needs_review) > len(verified):
            return EvidenceStrength.WEAK

        if len(verified) >= 2:
            avg_conf = sum(c.confidence for c in verified) / len(verified)
            if avg_conf >= 0.7:
                return EvidenceStrength.STRONG
            return EvidenceStrength.MODERATE

        if len(verified) == 1:
            if verified[0].confidence >= 0.7:
                return EvidenceStrength.MODERATE
            return EvidenceStrength.WEAK

        if len(partial) >= 2:
            return EvidenceStrength.WEAK

        if len(partial) == 1:
            return EvidenceStrength.WEAK

        return EvidenceStrength.INSUFFICIENT

    def _generate_verification_summary(
        self,
        citations: list[Citation],
        verification_rate: float,
        needs_review_count: int,
    ) -> str:
        """Generate human-readable verification summary."""
        status_counts = defaultdict(int)
        for c in citations:
            status_counts[c.status.value] += 1

        parts = [
            f"Total citations: {len(citations)}",
            f"Verified: {status_counts.get('verified', 0)}",
            f"Partial support: {status_counts.get('partial_support', 0)}",
            f"Content mismatch: {status_counts.get('content_mismatch', 0)}",
            f"Source not found: {status_counts.get('source_not_found', 0)}",
            f"Needs review: {status_counts.get('needs_review', 0)}",
            f"Unverified: {status_counts.get('unverified', 0)}",
            f"Verification rate: {verification_rate:.1%}",
        ]

        if needs_review_count > 0:
            parts.append(f"⚠️ {needs_review_count} citations need human review")

        return "; ".join(parts)


def extract_citations_from_answer(answer_text: str) -> list[dict[str, Any]]:
    """
    Extract citations from answer text.

    Expected citation format: [SOURCE: source_id] or [SOURCE: source_id: "quoted text"]
    Also extracts the claim text that precedes each citation.
    """
    citations = []

    # Pattern: [SOURCE: source_id] or [SOURCE: source_id: "quoted text"]
    pattern = r'\[SOURCE:\s*([^\]]+)\]'

    for match in re.finditer(pattern, answer_text):
        cite_content = match.group(1).strip()
        citation_start = match.start()
        citation_end = match.end()

        # Parse source_id and optional quoted text
        clause_match = re.fullmatch(r"([^:]+):\s*(?:clause|sub-?section|para(?:graph)?)?\s*((?:\(\s*[a-z0-9]+\s*\)\s*)+)", cite_content, re.I)
        pinpoint_path = None
        if clause_match:
            source_id = clause_match[1].strip()
            pinpoint_path = ".".join(re.findall(r"[a-z0-9]+",clause_match[2].lower()))
            quoted = None
        elif ':' in cite_content and '"' in cite_content:
            # Format: source_id: "quoted text"
            parts = cite_content.split(':', 1)
            source_id = parts[0].strip()
            quoted = parts[1].strip().strip('"\'')
        else:
            source_id = cite_content
            quoted = None

        # Extract claim text: text before the citation (up to previous period, sentence boundary, or start)
        # Look backwards from citation start for the claim
        preceding_text = answer_text[:citation_start].strip()
        # Find the last sentence boundary (period, question mark, exclamation) before the citation
        # But also handle case where citation is mid-sentence
        claim = ""
        if preceding_text:
            # Try to find the most recent sentence ending
            sentence_end = max(
                preceding_text.rfind('. '),
                preceding_text.rfind('? '),
                preceding_text.rfind('! '),
                preceding_text.rfind('.\n'),
                preceding_text.rfind('?\n'),
                preceding_text.rfind('!\n'),
            )
            if sentence_end >= 0:
                claim = preceding_text[sentence_end + 2:].strip()  # +2 to skip ". "
            else:
                # No sentence boundary found, use all preceding text (up to a reasonable limit)
                claim = preceding_text[-200:] if len(preceding_text) > 200 else preceding_text

        if pinpoint_path:
            claim = preceding_text.splitlines()[-1].lstrip("- ").strip() if preceding_text else ""
        # Determine source type from ID prefix
        if source_id.isdigit() or source_id.startswith("statute_candidates"):
            source_type = "statute"
            # Extract base statute ID from chunk ID (for lookup purposes)
            # statute_candidates_{source_row_id} (full statute) or
            # statute_candidates_{source_row_id}_{chunk_index} (chunk)
            parts = source_id.split('_')
            if len(parts) >= 4:
                # Chunk format: statute_candidates_{source_row_id}_{chunk_index}
                base_statute_id = f"{parts[0]}_{parts[1]}_{parts[2]}"  # statute_candidates_{source_row_id}
            elif len(parts) >= 3:
                # Full statute format: statute_candidates_{source_row_id}
                base_statute_id = source_id
            else:
                base_statute_id = source_id
        elif source_id.startswith(("dev_queries", "SCR-")):
            source_type = "case"
            # dev_queries_{source_row_id} or dev_queries_{source_row_id}_{chunk_index}
            parts = source_id.split('_')
            if len(parts) >= 4:
                base_statute_id = f"{parts[0]}_{parts[1]}_{parts[2]}"
            elif len(parts) >= 3:
                base_statute_id = source_id
            else:
                base_statute_id = source_id
        else:
            source_type = "unknown"
            base_statute_id = source_id

        citations.append({
            "source_id": source_id,  # Keep original doc_id for citation matching
            "base_statute_id": base_statute_id,  # Base ID without chunk index for lookup
            "source_type": source_type,
            "claim": claim,
            "quoted_text": quoted,
            "raw_citation": cite_content,
            "pinpoint": pinpoint_path,
            "position": match.start(),
        })

    return citations


def format_citations_for_verification(
    tool_results: list[ToolResult],
    query: str,
    answer_text: str = "",
) -> list[dict[str, Any]]:
    """
    Format tool results into citations for verification.

    Args:
        tool_results: List of tool results from legal tools
        query: Original query for context
        answer_text: Generated answer text to extract actual claims from

    Returns:
        List of citation dicts ready for verification
    """
    citations = []

    # First, extract citations from the answer to get the source_ids actually used
    if answer_text:
        answer_citations = extract_citations_from_answer(answer_text)
        # Build a map of source_id -> claim from answer
        answer_claims = {c["source_id"]: c.get("claim", "") for c in answer_citations}
    else:
        answer_claims = {}

    for result in tool_results:
        if not result.success or not result.data:
            continue

        # Handle different tool result types
        if "results" in result.data:
            # search_statutes results
            for item in result.data["results"]:
                # Use doc_id (index document ID format) for display/citation
                source_id = item.get("doc_id") or item.get("statute_id") or item.get("case_id", "")
                # Use statute_id (numeric) for verification lookup
                lookup_id = item.get("statute_id") or item.get("case_id", "")
                # Use claim from answer if available, otherwise generic
                claim = answer_claims.get(source_id, f"Relevant to: {query}")
                citations.append({
                    "source_id": source_id,
                    "source_type": "case" if item.get("case_id") else "statute",
                    "claim": claim,
                    "quoted_text": item.get("text_snippet", ""),
                    "lookup_id": lookup_id,
                })
        elif "full_text" in result.data:
            # get_statute_content or get_case_content
            # Use doc_id if available, otherwise construct from statute_id
            source_id = result.data.get("doc_id") or result.data.get("statute_id") or result.data.get("case_id", "")
            source_type = "statute" if "statute_id" in result.data else "case"
            # Lookup ID is the numeric statute_id for statutes, case_id for cases
            lookup_id = result.data.get("statute_id") or result.data.get("case_id", "")

            # Extract relevant snippets (first 500 chars)
            full_text = result.data.get("full_text", "")
            snippet = full_text[:500] if full_text else ""

            claim = answer_claims.get(source_id, f"Relevant to: {query}")

            citations.append({
                "source_id": source_id,
                "source_type": source_type,
                "claim": claim,
                "quoted_text": snippet,
                "lookup_id": lookup_id,
            })
        elif "provisions" in result.data:
            # list_statute_articles search results
            for prov in result.data["provisions"]:
                source_id = prov.get("doc_id") or prov.get("statute_id", "")
                lookup_id = prov.get("statute_id", "")
                claim = answer_claims.get(source_id, f"Relevant to: {query}")
                citations.append({
                    "source_id": source_id,
                    "source_type": "statute",
                    "claim": claim,
                    "quoted_text": prov.get("provision_name", ""),
                    "lookup_id": lookup_id,
                })
        elif "articles" in result.data:
            # list_statute_articles by ID
            statute_id = result.data.get("statute_id", "")
            # Need row_idx to construct proper doc_id - fallback to statute_id
            for article in result.data["articles"]:
                # Construct doc_id: statute_candidates_{source_row_id}_{chunk_index}
                # We don't have source_row_id here, so use statute_id + chunk
                chunk_idx = article.get('chunk_index', '')
                if chunk_idx != '':
                    source_id = f"{statute_id}_chunk_{chunk_idx}"
                else:
                    source_id = statute_id
                claim = answer_claims.get(source_id, f"Section {article.get('chunk_index', '')} of {result.data.get('provision_name', '')}")
                citations.append({
                    "source_id": source_id,
                    "source_type": "statute",
                    "claim": claim,
                    "quoted_text": article.get("text", "")[:500],
                    "lookup_id": statute_id,
                })

    if answer_text:
        # Only count citations used in the answer, including unsupported IDs.
        index = {c["source_id"]: c for c in citations}
        return [
            {**c, "lookup_id": index[c["source_id"]]["lookup_id"] if c["source_id"] in index else "",
             "source_type": index.get(c["source_id"], c)["source_type"]}
            for c in answer_citations
        ]
    return citations