#!/usr/bin/env python
"""
End-to-End Validation Script for LexIndia AI - Smart Mock Version

Uses a mock LLM that generates responses citing the actual evidence sources.
"""

import sys
import json
import time
from pathlib import Path
from datetime import datetime
from typing import Any

sys.path.insert(0, str(Path(__file__).parent / "src"))

from indian_legal_rag.llm.provider import MockLLMProvider, LLMRequest, LLMResponse
from indian_legal_rag.tools import create_legal_tools
from indian_legal_rag.config import get_settings
from indian_legal_rag.generation import create_answer_generator
from indian_legal_rag.agent import create_orchestrator
from indian_legal_rag.agent.evidence_policy import extract_citations_from_answer

# Load settings
settings = get_settings()

# Create legal tools
legal_tools = create_legal_tools(
    index_dir=settings.paths.index_dir,
    processed_dir=settings.paths.processed_data_dir,
    default_top_k=10,
)


class SmartMockProvider(MockLLMProvider):
    """
    Mock provider that generates responses citing actual evidence sources.
    """

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a response that cites sources from the evidence in the prompt."""
        start_time = time.time()
        self.call_count += 1

        # Extract source IDs from the evidence in the prompt
        # Evidence format: [SOURCE: statute_id]\ntext
        import re
        source_ids = re.findall(r'\[SOURCE:\s*([^\]]+)\]', request.prompt)
        # Deduplicate while preserving order
        seen = set()
        unique_sources = []
        for sid in source_ids:
            if sid not in seen:
                seen.add(sid)
                unique_sources.append(sid)

        # Determine question type from prompt
        prompt_lower = request.prompt.lower()

        if "fundamental right" in prompt_lower and "article 14" in prompt_lower:
            # Article 14 specific question
            content = (
                "Article 14 of the Constitution of India guarantees equality before law "
                "and equal protection of the laws within the territory of India. "
                "This means that the State shall not deny to any person equality before the law "
                "or the equal protection of the laws. This is a fundamental right that applies "
                "to all persons, including citizens and non-citizens."
            )
            # Add citation if we have Article 14 in sources
            if any('367586' in sid for sid in unique_sources):
                content += " [SOURCE: 367586]"
            elif unique_sources:
                content += f" [SOURCE: {unique_sources[0]}]"

        elif "fundamental right" in prompt_lower:
            # Broad fundamental rights question
            content = (
                "Based on the provided evidence, the Constitution of India guarantees "
                "several fundamental rights under Part III (Articles 12-35). "
            )
            # Add citations for each relevant article found
            article_map = {
                '367586': 'Article 14 (equality before law)',
                '1218090': 'Article 19 (freedom of speech)',
                '1199182': 'Article 21 (life and liberty)',
                '981147': 'Article 32 (constitutional remedies)',
                '134715': 'Article 13 (laws inconsistent with fundamental rights)',
                '609139': 'Article 12 (definition of State)',
            }
            cited = []
            for sid in unique_sources:
                if sid in article_map:
                    cited.append(f"{article_map[sid]} [SOURCE: {sid}]")
            if cited:
                content += "Key provisions include: " + "; ".join(cited) + "."
            else:
                content += "The evidence contains relevant constitutional provisions."

        elif "contract" in prompt_lower or "clause" in prompt_lower:
            # Contract analysis
            content = (
                "Based on the provided contract clause and Indian legal provisions, "
                "this clause appears to be generally compliant with Indian contract law. "
                "However, specific legal advice should be sought for binding conclusions."
            )
            if unique_sources:
                content += f" [SOURCE: {unique_sources[0]}]"

        else:
            content = (
                "Based on the provided legal sources, I can provide the following analysis. "
                "However, this is a mock response - please configure a real LLM provider for actual legal analysis."
            )
            if unique_sources:
                content += f" [SOURCE: {unique_sources[0]}]"

        # Add mock marker
        content = f"[MOCK RESPONSE - Call #{self.call_count}]\n\n{content}"

        latency_ms = (time.time() - start_time) * 1000
        token_count = len(content.split())

        return LLMResponse(
            content=content,
            provider="mock",
            model="mock-smart-v1",
            tokens_used=token_count,
            latency_ms=latency_ms,
            metadata={
                "mock_call": self.call_count,
                "prompt_tokens": len(request.prompt.split()),
                "completion_tokens": token_count - len(request.prompt.split()),
                "reasoning_tokens": 0,
            },
        )


# Create smart mock provider
mock_provider = SmartMockProvider()

# Create answer generator
answer_generator = create_answer_generator(
    llm_provider=mock_provider,
    legal_tools=legal_tools,
)

# Create orchestrator
orchestrator = create_orchestrator(
    legal_tools=legal_tools,
    answer_generator=answer_generator,
    max_tool_calls=15,  # Increased to allow more sub-query searches
    max_iterations=5,
    enable_case_tools=True,
    enable_statute_tools=True,
    enable_full_document_lookup=True,
)


def run_test(name: str, question: str) -> dict:
    """Run a single test question through the orchestrator."""
    print(f"\n{'='*80}")
    print(f"TEST: {name}")
    print(f"QUESTION: {question}")
    print(f"{'='*80}")

    start_time = time.time()

    # Run orchestrator
    answer = orchestrator.answer_question(question)

    latency_ms = (time.time() - start_time) * 1000

    # Extract citations
    citations = extract_citations_from_answer(answer.answer)

    # Use verification from answer
    verification = answer.verification

    # Collect retrieved evidence details
    retrieved_evidence = []
    for ev in answer.tool_trace:
        if ev.get('result_summary', {}).get('type') == 'full_document':
            retrieved_evidence.append({
                'source_id': ev['result_summary'].get('source_id'),
                'type': 'statute',
                'provision': ev['result_summary'].get('provision', ''),
            })
        elif ev.get('result_summary', {}).get('type') == 'search':
            retrieved_evidence.append({
                'type': 'search',
                'count': ev['result_summary'].get('count', 0),
            })

    # Collect results
    result = {
        "test_name": name,
        "question": question,
        "answer": answer.answer,
        "status": answer.status.value,
        "citations": citations,
        "verification": {
            "overall_strength": verification.overall_strength.value if verification else "none",
            "verified_count": verification.verified_count if verification else 0,
            "total_count": verification.total_count if verification else 0,
            "verification_rate": verification.verification_rate if verification else 0.0,
            "summary": verification.summary if verification else "No verification",
            "needs_review_count": verification.needs_review_count if verification else 0,
            "contradiction_detected": verification.contradiction_detected if verification else False,
        } if verification else {
            "overall_strength": "none",
            "verified_count": 0,
            "total_count": 0,
            "verification_rate": 0.0,
            "summary": "No verification performed",
            "needs_review_count": 0,
            "contradiction_detected": False,
        },
        "tool_trace": answer.tool_trace,
        "token_usage": {
            "total": answer.tokens_used,
            "prompt_tokens": answer.prompt_tokens,
            "completion_tokens": answer.completion_tokens,
            "reasoning_tokens": answer.reasoning_tokens,
        },
        "latency_ms": latency_ms,
        "evidence_strength": answer.evidence_strength.value,
        "retrieved_evidence": retrieved_evidence,
    }

    # Print summary
    print(f"STATUS: {answer.status.value}")
    print(f"EVIDENCE STRENGTH: {answer.evidence_strength.value}")
    print(f"LATENCY: {latency_ms:.0f} ms")
    print(f"TOKEN USAGE: {result['token_usage']}")
    if verification:
        print(f"VERIFICATION: {verification.overall_strength.value} ({verification.verified_count}/{verification.total_count} verified)")
    else:
        print("VERIFICATION: None performed")
    print(f"CITATIONS EXTRACTED: {len(citations)}")

    for i, cite in enumerate(citations):
        print(f"  Citation {i+1}: source_id={cite['source_id']}, type={cite['source_type']}, claim={cite['claim'][:80]}...")

    print(f"TOOL TRACE ({len(answer.tool_trace)} calls):")
    for tc in answer.tool_trace:
        rs = tc.get('result_summary', {})
        print(f"  {tc['tool_name']}: {tc['status']} ({tc['execution_time_ms']:.1f}ms) - {rs.get('type', 'unknown')}")

    return result


def run_contract_test() -> dict:
    """Run contract analysis test."""
    print(f"\n{'='*80}")
    print(f"TEST: Contract Analysis")
    print(f"{'='*80}")

    # Load contract
    contract_path = Path("data/demo/sample_service_agreement.txt")
    contract_text = contract_path.read_text(encoding="utf-8")

    # Extract clauses
    import re
    clause_pattern = r'(CLAUSE \d+:.*?)(?=CLAUSE \d+:|SCHEDULE|SIGNATURES|$)'
    clauses = re.findall(clause_pattern, contract_text, re.DOTALL | re.IGNORECASE)

    print(f"Extracted {len(clauses)} clauses")

    start_time = time.time()
    all_analyses = []
    total_tool_calls = 0
    all_token_usage = {"total": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}

    for i, clause in enumerate(clauses[:3]):  # Test first 3 clauses for speed
        clause_num = i + 1
        print(f"\nAnalyzing clause {clause_num}...")

        clause_question = f"Analyze this contract clause for legal compliance under Indian law: {clause[:500]}"

        answer = orchestrator.answer_question(clause_question)
        total_tool_calls += len(answer.tool_trace)

        # Aggregate token usage
        all_token_usage["total"] += answer.tokens_used
        all_token_usage["prompt_tokens"] += answer.prompt_tokens
        all_token_usage["completion_tokens"] += answer.completion_tokens
        all_token_usage["reasoning_tokens"] += answer.reasoning_tokens

        # Extract citations
        citations = extract_citations_from_answer(answer.answer)

        # Use verification from answer
        verification = answer.verification

        clause_analysis = {
            "clause_number": clause_num,
            "clause_excerpt": clause[:300],
            "analysis": answer.answer,
            "status": answer.status.value,
            "citations": citations,
            "verification": {
                "overall_strength": verification.overall_strength.value if verification else "none",
                "verified_count": verification.verified_count if verification else 0,
                "total_count": verification.total_count if verification else 0,
                "verification_rate": verification.verification_rate if verification else 0.0,
            } if verification else {
                "overall_strength": "none",
                "verified_count": 0,
                "total_count": 0,
                "verification_rate": 0.0,
            },
            "tool_calls": len(answer.tool_trace),
            "token_usage": {
                "total": answer.tokens_used,
                "prompt_tokens": answer.prompt_tokens,
                "completion_tokens": answer.completion_tokens,
                "reasoning_tokens": answer.reasoning_tokens,
            },
        }
        all_analyses.append(clause_analysis)

        print(f"  Status: {answer.status.value}")
        if verification:
            print(f"  Verification: {verification.overall_strength.value} ({verification.verified_count}/{verification.total_count})")
        else:
            print("  Verification: None")
        print(f"  Tool calls: {len(answer.tool_trace)}")

    latency_ms = (time.time() - start_time) * 1000

    result = {
        "test_name": "Contract Analysis",
        "clauses_analyzed": len(all_analyses),
        "total_tool_calls": total_tool_calls,
        "analyses": all_analyses,
        "token_usage": all_token_usage,
        "latency_ms": latency_ms,
    }

    print(f"\nCONTRACT ANALYSIS SUMMARY:")
    print(f"  Clauses analyzed: {len(all_analyses)}")
    print(f"  Total tool calls: {total_tool_calls}")
    print(f"  Total latency: {latency_ms:.0f} ms")
    print(f"  Total tokens: {all_token_usage}")

    return result


def main():
    print("LexIndia AI - End-to-End Validation (Smart Mock)")
    print("=" * 80)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Using SmartMockProvider (offline mode)")

    all_results = {}

    # Test 1: Fundamental Rights
    result1 = run_test(
        "Fundamental Rights",
        "What fundamental rights are guaranteed under the Indian Constitution?"
    )
    all_results["fundamental_rights"] = result1

    # Test 2: Article 14
    result2 = run_test(
        "Article 14",
        "What does Article 14 of the Indian Constitution guarantee?"
    )
    all_results["article_14"] = result2

    # Test 3: Contract Analysis
    result3 = run_contract_test()
    all_results["contract_analysis"] = result3

    # Print final summary
    print(f"\n{'='*80}")
    print("FINAL VALIDATION SUMMARY")
    print(f"{'='*80}")

    for test_name, result in all_results.items():
        if test_name == "contract_analysis":
            print(f"\n{test_name}:")
            print(f"  Clauses analyzed: {result['clauses_analyzed']}")
            print(f"  Total tool calls: {result['total_tool_calls']}")
            print(f"  Latency: {result['latency_ms']:.0f} ms")
            print(f"  Token usage: {result['token_usage']}")
        else:
            print(f"\n{test_name}:")
            print(f"  Question: {result['question']}")
            print(f"  Status: {result['status']}")
            print(f"  Evidence strength: {result['evidence_strength']}")
            print(f"  Verification: {result['verification']['overall_strength']} ({result['verification']['verified_count']}/{result['verification']['total_count']})")
            print(f"  Latency: {result['latency_ms']:.0f} ms")
            print(f"  Token usage: {result['token_usage']}")
            print(f"  Citations: {len(result['citations'])}")
            print(f"  Retrieved evidence: {len(result.get('retrieved_evidence', []))}")

    # Save results
    output_path = Path("outputs/e2e_validation_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\nResults saved to: {output_path}")

    return all_results


if __name__ == "__main__":
    results = main()