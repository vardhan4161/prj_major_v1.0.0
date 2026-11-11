#!/usr/bin/env python
"""
Sample Output Validation Experiment
Runs Closed-Book, Standard RAG, and Agentic RAG on 3 sample questions.
"""

import sys
import os
import json
import time
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional

# Load environment
from dotenv import load_dotenv
load_dotenv()

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from indian_legal_rag.config import get_settings
from indian_legal_rag.logging_config import configure_logging, get_logger
from indian_legal_rag.tools import create_legal_tools
from indian_legal_rag.agent import (
    LegalAgentOrchestrator,
    OrchestratorConfig,
    EvidencePolicy,
)
from indian_legal_rag.generation import (
    AnswerGenerator,
    create_answer_generator,
)
from indian_legal_rag.baselines import (
    StandardRAGBaseline,
    ClosedBookBaseline,
    BaselineType,
    BaselineResult,
)
from indian_legal_rag.llm import (
    create_llm_provider,
    LLMRequest,
    GroqProvider,
)

logger = get_logger(__name__)

# Sample questions
QUESTIONS = [
    {
        "id": "Q1",
        "question": "What are the essential elements of a valid contract under Indian law?",
    },
    {
        "id": "Q2",
        "question": "What remedies are available for breach of contract under Indian law?",
    },
    {
        "id": "Q3",
        "question": "What is the importance of judicial precedent in the Indian legal system?",
    },
]

# Configuration
CONFIG = {
    "provider": "groq",
    "model": "openai/gpt-oss-20b",
    "temperature": 0.0,
    "max_tokens": 2048,
    "retrieval_backend": "rrf",
    "top_k": 10,
    "agent_max_iterations": 5,
    "agent_max_tool_calls": 10,
    "max_llm_calls": 15,
}

OUTPUT_DIR = Path("outputs/evaluations/sample_runs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

@dataclass
class ExperimentResult:
    question_id: str
    question: str
    approach: str
    answer: str
    retrieved_docs: List[Dict[str, Any]]
    tool_trace: List[Dict[str, Any]]
    citation_verification: Optional[Dict[str, Any]]
    latency_ms: float
    tokens_used: int
    llm_calls: int
    error: Optional[str] = None
    timestamp: str = ""

def run_closed_book(question: str, llm_provider) -> ExperimentResult:
    """Run Closed-Book QA."""
    start = time.time()
    llm_calls = 0

    system_prompt = """You are an expert Indian legal assistant. Answer based on your training knowledge of Indian law.
Provide clear, accurate answers with legal reasoning. Cite relevant statutes and case law by name where possible.
If uncertain, acknowledge limitations."""

    request = LLMRequest(
        prompt=question,
        system_prompt=system_prompt,
        temperature=CONFIG["temperature"],
        max_tokens=CONFIG["max_tokens"],
    )

    response = llm_provider.generate(request)
    llm_calls += 1
    latency = (time.time() - start) * 1000

    return ExperimentResult(
        question_id="",
        question=question,
        approach="closed_book",
        answer=response.content if response.success else f"ERROR: {response.error}",
        retrieved_docs=[],
        tool_trace=[],
        citation_verification=None,
        latency_ms=latency,
        tokens_used=response.tokens_used,
        llm_calls=llm_calls,
        error=None if response.success else response.error,
        timestamp=datetime.now().isoformat(),
    )

def run_standard_rag(question: str, legal_tools, answer_generator) -> ExperimentResult:
    """Run Standard RAG."""
    start = time.time()

    baseline = StandardRAGBaseline(
        legal_tools=legal_tools,
        answer_generator=answer_generator,
    )

    result = baseline.answer_question(question)
    latency = (time.time() - start) * 1000

    # Extract retrieved docs from tool trace (on GeneratedAnswer)
    tool_trace = result.answer.tool_trace if result.answer and hasattr(result.answer, 'tool_trace') else []
    retrieved_docs = []
    for trace in tool_trace:
        if trace.get("tool") in ["search_statutes", "search_cases"]:
            retrieved_docs.append({
                "tool": trace.get("tool"),
                "query": trace.get("args", {}).get("query"),
                "result_count": trace.get("result", {}).get("data", {}).get("count", 0),
            })

    return ExperimentResult(
        question_id="",
        question=question,
        approach="standard_rag",
        answer=result.answer.answer if result.answer else "ERROR",
        retrieved_docs=retrieved_docs,
        tool_trace=tool_trace,
        citation_verification={
            "overall_strength": str(result.answer.citation_strength) if result.answer and hasattr(result.answer, 'citation_strength') else "unknown",
            "total_citations": len(result.answer.citations) if result.answer and result.answer.citations else 0,
        },
        latency_ms=latency,
        tokens_used=0,  # Not directly tracked in baseline result
        llm_calls=1,  # Approximate
        error=None,
        timestamp=datetime.now().isoformat(),
    )

def run_agentic_rag(question: str, legal_tools, answer_generator, evidence_policy) -> ExperimentResult:
    """Run Agentic RAG."""
    start = time.time()

    config = OrchestratorConfig(
        max_tool_calls=CONFIG["agent_max_tool_calls"],
        max_iterations=CONFIG["agent_max_iterations"],
        enable_case_tools=True,
        enable_statute_tools=True,
    )

    orchestrator = LegalAgentOrchestrator(
        legal_tools=legal_tools,
        config=config,
        answer_generator=answer_generator,
    )

    # orchestrator.answer_question returns GeneratedAnswer directly
    answer = orchestrator.answer_question(question)
    latency = (time.time() - start) * 1000

    # Extract tool trace from GeneratedAnswer
    tool_trace = answer.tool_trace if hasattr(answer, 'tool_trace') else []

    # Extract retrieved docs
    retrieved_docs = []
    for trace in tool_trace:
        if trace.get("tool") in ["search_statutes", "search_cases", "get_statute_content", "get_case_content"]:
            retrieved_docs.append({
                "tool": trace.get("tool"),
                "args": trace.get("args"),
                "success": trace.get("status") == "success",
            })

    return ExperimentResult(
        question_id="",
        question=question,
        approach="agentic_rag",
        answer=answer.answer if answer else "ERROR",
        retrieved_docs=retrieved_docs,
        tool_trace=tool_trace,
        citation_verification={
            "overall_strength": str(answer.citation_strength) if hasattr(answer, 'citation_strength') else "unknown",
            "total_citations": len(answer.citations) if answer.citations else 0,
        },
        latency_ms=latency,
        tokens_used=0,
        llm_calls=len([t for t in tool_trace if t.get("tool") == "llm_generate"]) + 1,
        error=None,
        timestamp=datetime.now().isoformat(),
    )

def main():
    print("=" * 70)
    print("SAMPLE OUTPUT VALIDATION EXPERIMENT")
    print("=" * 70)
    print(f"Provider: {CONFIG['provider']}")
    print(f"Model: {CONFIG['model']}")
    print(f"Temperature: {CONFIG['temperature']}")
    print(f"Max Tokens: {CONFIG['max_tokens']}")
    print(f"Questions: {len(QUESTIONS)}")
    print(f"Approaches: closed_book, standard_rag, agentic_rag")
    print(f"Max LLM Calls: {CONFIG['max_llm_calls']}")
    print("=" * 70)

    # Initialize components
    print("\n[1/4] Initializing LLM provider...")
    llm_provider = create_llm_provider(
        CONFIG["provider"],
        api_key=os.getenv("GROQ_API_KEY"),
        model=CONFIG["model"],
    )
    print(f"    Provider: {llm_provider.get_provider_name()}, Model: {llm_provider.get_model_name()}")

    print("\n[2/4] Creating legal tools...")
    settings = get_settings()
    legal_tools = create_legal_tools(
        index_dir=settings.paths.index_dir,
        processed_dir=settings.paths.processed_data_dir,
    )
    print("    Legal tools created")

    print("\n[3/4] Creating answer generator and evidence policy...")
    # Note: create_answer_generator creates evidence_policy internally from legal_tools
    answer_generator = create_answer_generator(
        legal_tools=legal_tools,
        llm_provider=llm_provider,
    )
    evidence_policy = answer_generator.evidence_policy
    print("    Answer generator created")

    # Run experiments
    print("\n[4/4] Running experiments...")
    all_results = []
    total_llm_calls = 0

    for q_data in QUESTIONS:
        qid = q_data["id"]
        question = q_data["question"]
        print(f"\n--- {qid}: {question[:60]}... ---")

        for approach in ["closed_book", "standard_rag", "agentic_rag"]:
            if total_llm_calls >= CONFIG["max_llm_calls"]:
                print(f"  MAX LLM CALLS ({CONFIG['max_llm_calls']}) REACHED - STOPPING")
                break

            print(f"  Running {approach}...", end=" ", flush=True)

            try:
                if approach == "closed_book":
                    result = run_closed_book(question, llm_provider)
                elif approach == "standard_rag":
                    result = run_standard_rag(question, legal_tools, answer_generator)
                elif approach == "agentic_rag":
                    result = run_agentic_rag(question, legal_tools, answer_generator, evidence_policy)

                result.question_id = qid
                all_results.append(result)
                total_llm_calls += result.llm_calls

                status = "OK" if not result.error else f"ERROR ({result.error})"
                print(f"  {status} | Latency: {result.latency_ms:.0f}ms | LLM calls: {result.llm_calls}")

            except Exception as e:
                print(f"  ERROR: {e}")
                result = ExperimentResult(
                    question_id=qid,
                    question=question,
                    approach=approach,
                    answer=f"ERROR: {e}",
                    retrieved_docs=[],
                    tool_trace=[],
                    citation_verification=None,
                    latency_ms=0,
                    tokens_used=0,
                    llm_calls=0,
                    error=str(e),
                    timestamp=datetime.now().isoformat(),
                )
                all_results.append(result)

            if total_llm_calls >= CONFIG["max_llm_calls"]:
                break

    # Save results
    print(f"\n\nTotal LLM API calls: {total_llm_calls}")
    print(f"Total results: {len(all_results)}")

    # Save individual results
    for result in all_results:
        filename = f"{result.question_id}_{result.approach}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        filepath = OUTPUT_DIR / filename
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(asdict(result), f, indent=2, default=str, ensure_ascii=False)
        print(f"  Saved: {filepath}")

    # Generate comparison report
    generate_report(all_results)

    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETE")
    print("=" * 70)

    return 0

def generate_report(results: List[ExperimentResult]):
    """Generate comparison report."""
    report_path = Path("outputs/evaluations/sample_output_validation.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# Sample Output Validation Report\n\n")
        f.write(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"**Provider:** {CONFIG['provider']}\n")
        f.write(f"**Model:** {CONFIG['model']}\n")
        f.write(f"**Total LLM API Calls:** {sum(r.llm_calls for r in results)}\n\n")

        # Summary table
        f.write("## Comparison Summary\n\n")
        f.write("| Question | Approach | Latency (ms) | LLM Calls | Tokens | Status |\n")
        f.write("|----------|----------|--------------|-----------|--------|--------|\n")

        for r in results:
            status = "OK" if not r.error else f"ERROR: {r.error}"
            f.write(f"| {r.question_id} | {r.approach} | {r.latency_ms:.0f} | {r.llm_calls} | {r.tokens_used} | {status} |\n")

        f.write("\n")

        # Detailed results per question
        for q_data in QUESTIONS:
            qid = q_data["id"]
            question = q_data["question"]
            q_results = [r for r in results if r.question_id == qid]

            f.write(f"## {qid}: {question}\n\n")

            for r in q_results:
                f.write(f"### {r.approach.replace('_', ' ').title()}\n\n")
                f.write(f"**Latency:** {r.latency_ms:.0f} ms  \n")
                f.write(f"**LLM Calls:** {r.llm_calls}  \n")
                f.write(f"**Tokens Used:** {r.tokens_used}  \n")
                if r.error:
                    f.write(f"**Error:** {r.error}  \n")
                f.write("\n")

                f.write("**Answer:**\n")
                f.write(f"{r.answer}\n\n")

                if r.retrieved_docs:
                    f.write("**Retrieved Documents:**\n")
                    for doc in r.retrieved_docs:
                        f.write(f"- {doc}\n")
                    f.write("\n")

                if r.tool_trace:
                    f.write("**Tool Trace:**\n")
                    for trace in r.tool_trace[:5]:  # Limit to first 5
                        f.write(f"- {trace.get('tool', 'unknown')}: {trace.get('status', 'unknown')}\n")
                    f.write("\n")

                if r.citation_verification:
                    f.write("**Citation Verification:**\n")
                    for k, v in r.citation_verification.items():
                        f.write(f"- {k}: {v}\n")
                    f.write("\n")

            f.write("---\n\n")

        # Observations
        f.write("## Observations\n\n")
        f.write("1. **Closed-Book**: Relies on parametric knowledge only\n")
        f.write("2. **Standard RAG**: Retrieves then generates in single step\n")
        f.write("3. **Agentic RAG**: Iterative tool use with evidence verification\n\n")

        # Problems discovered
        f.write("## Problems Discovered\n\n")
        f.write("- [To be filled after review]\n\n")

        f.write("## Recommendations\n\n")
        f.write("- [To be filled after review]\n")

    print(f"\nReport saved to: {report_path}")

if __name__ == "__main__":
    configure_logging(log_level="WARNING", log_format="console")
    sys.exit(main())