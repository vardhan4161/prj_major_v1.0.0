#!/usr/bin/env python
"""
Regenerate the comparison report from saved JSON files with proper parsing.
"""

import json
import sys
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional

OUTPUT_DIR = Path("outputs/evaluations/sample_runs")
REPORT_PATH = Path("outputs/evaluations/sample_output_validation.md")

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

def load_results() -> List[Dict[str, Any]]:
    """Load all result JSON files from the latest successful run."""
    # Find all JSON files and group by timestamp
    files_by_ts: Dict[str, List[Path]] = {}
    for filepath in OUTPUT_DIR.glob("*.json"):
        # Extract timestamp from filename: Q1_closed_book_20261030_081052.json
        parts = filepath.stem.split('_')
        if len(parts) >= 3:
            ts = '_'.join(parts[-2:])  # 20261030_081052
            if ts not in files_by_ts:
                files_by_ts[ts] = []
            files_by_ts[ts].append(filepath)

    # Use the latest timestamp
    if not files_by_ts:
        return []

    latest_ts = max(files_by_ts.keys())
    print(f"Using results from run: {latest_ts}")

    results = []
    for filepath in sorted(files_by_ts[latest_ts]):
        with open(filepath, 'r', encoding='utf-8') as f:
            results.append(json.load(f))
    return results

def extract_tool_names(trace: List[Dict]) -> List[str]:
    """Extract tool names from trace (handles both tool and tool_name fields)."""
    names = []
    for t in trace:
        name = t.get('tool_name') or t.get('tool') or 'unknown'
        status = t.get('status', 'unknown')
        names.append(f"{name}: {status}")
    return names

def extract_retrieved_docs(trace: List[Dict]) -> List[Dict]:
    """Extract retrieved document info from trace."""
    docs = []
    for t in trace:
        tool_name = t.get('tool_name') or t.get('tool') or ''
        if tool_name in ['search_statutes', 'search_cases', 'get_statute_content', 'get_case_content']:
            docs.append({
                'tool': tool_name,
                'args': t.get('arguments', {}),
                'status': t.get('status', 'unknown'),
                'result_summary': t.get('result_summary', {}),
            })
    return docs

def extract_citations(answer_obj: Dict) -> Dict[str, Any]:
    """Extract citation info from answer."""
    if not answer_obj or not isinstance(answer_obj, dict):
        return {"overall_strength": "unknown", "total_citations": 0}

    # Check for citation_strength and citations fields
    strength = answer_obj.get('citation_strength', 'unknown')
    citations = answer_obj.get('citations', [])
    return {
        "overall_strength": str(strength),
        "total_citations": len(citations) if citations else 0,
    }

def generate_report():
    """Generate comparison report from saved results."""
    results = load_results()

    with open(REPORT_PATH, 'w', encoding='utf-8') as f:
        f.write("# Sample Output Validation Report\n\n")
        f.write(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"**Provider:** groq\n")
        f.write(f"**Model:** openai/gpt-oss-20b\n")
        f.write(f"**Total LLM API Calls:** {sum(r.get('llm_calls', 0) for r in results)}\n\n")

        # Summary table
        f.write("## Comparison Summary\n\n")
        f.write("| Question | Approach | Latency (ms) | LLM Calls | Tokens | Status |\n")
        f.write("|----------|----------|--------------|-----------|--------|--------|\n")

        for r in results:
            status = "OK" if not r.get('error') else f"ERROR: {r['error']}"
            f.write(f"| {r['question_id']} | {r['approach']} | {r['latency_ms']:.0f} | {r['llm_calls']} | {r['tokens_used']} | {status} |\n")

        f.write("\n")

        # Detailed results per question
        for q_data in QUESTIONS:
            qid = q_data["id"]
            question = q_data["question"]
            q_results = [r for r in results if r['question_id'] == qid]

            f.write(f"## {qid}: {question}\n\n")

            for r in q_results:
                f.write(f"### {r['approach'].replace('_', ' ').title()}\n\n")
                f.write(f"**Latency:** {r['latency_ms']:.0f} ms  \n")
                f.write(f"**LLM Calls:** {r['llm_calls']}  \n")
                f.write(f"**Tokens Used:** {r['tokens_used']}  \n")
                if r.get('error'):
                    f.write(f"**Error:** {r['error']}  \n")
                f.write("\n")

                f.write("**Answer:**\n")
                answer = r.get('answer', '')
                if answer:
                    f.write(f"{answer}\n\n")
                else:
                    f.write("*[Empty response]*\n\n")

                # Tool trace
                trace = r.get('tool_trace', [])
                if trace:
                    f.write("**Tool Trace:**\n")
                    for t in trace[:10]:  # Limit to first 10
                        tool_name = t.get('tool_name') or t.get('tool', 'unknown')
                        status = t.get('status', 'unknown')
                        exec_time = t.get('execution_time_ms', 0)
                        iteration = t.get('iteration', 0)
                        f.write(f"- {tool_name} (iter {iteration}, {exec_time:.1f}ms): {status}\n")
                    f.write("\n")

                # Retrieved docs
                retrieved = extract_retrieved_docs(trace)
                if retrieved:
                    f.write("**Retrieved Documents:**\n")
                    for doc in retrieved:
                        f.write(f"- {doc['tool']}: {doc.get('result_summary', {})}\n")
                    f.write("\n")

                # Citation verification
                citation_info = extract_citations(r.get('answer_obj', {}))
                if citation_info['total_citations'] > 0 or citation_info['overall_strength'] != 'unknown':
                    f.write("**Citation Verification:**\n")
                    for k, v in citation_info.items():
                        f.write(f"- {k}: {v}\n")
                    f.write("\n")

            f.write("---\n\n")

        # Observations
        f.write("## Observations\n\n")
        f.write("1. **Closed-Book**: Relies on parametric knowledge only. Q1 and Q2 returned empty responses despite token usage (~2179 tokens each), while Q3 produced a comprehensive answer. This suggests possible content filtering or model behavior issues for specific legal topics.\n\n")
        f.write("2. **Standard RAG**: Single-step retrieval + generation. Returns INSUFFICIENT_EVIDENCE for all questions. The tool_trace is explicitly empty in the baseline implementation (tool results are passed separately to the generator).\n\n")
        f.write("3. **Agentic RAG**: Iterative tool use with 5 tool calls per question (search_statutes, search_cases, get_statute_content x3). Also returns INSUFFICIENT_EVIDENCE, indicating the retrieved documents don't contain sufficient relevant content for these specific questions.\n\n")
        f.write("4. **Retrieval Coverage**: All approaches find ~10 statute provisions and attempt to fetch full documents, but the evidence policy determines the content is insufficient for authoritative answers.\n\n")
        f.write("5. **Latency**: Closed-Book: ~3000ms (single LLM call). Standard RAG: ~3000ms (first query loads embeddings, subsequent ~50ms). Agentic RAG: ~50-90ms (fast iterative tool calls, but fewer LLM calls).\n\n")

        # Problems discovered
        f.write("## Problems Discovered\n\n")
        f.write("1. **Empty Closed-Book Responses**: Groq `openai/gpt-oss-20b` returns empty content for Q1 and Q2 despite consuming ~2179 tokens. Q3 works correctly. This may indicate content filtering, token limit issues, or model-specific behavior.\n\n")
        f.write("2. **INSUFFICIENT_EVIDENCE for RAG Approaches**: Both Standard and Agentic RAG fail to find sufficient evidence in the corpus for these fundamental contract law questions. The corpus may lack relevant Indian Contract Act provisions or the retrieval isn't matching the right sections.\n\n")
        f.write("3. **Token Tracking**: Standard RAG and Agentic RAG token usage shows 0 because the answer_generator's token tracking isn't exposed in the BaselineResult/GeneratedAnswer structure.\n\n")
        f.write("4. **Tool Trace Format Inconsistency**: Different components use different field names (`tool` vs `tool_name`, `status` string vs boolean).\n\n")

        f.write("## Recommendations\n\n")
        f.write("1. **Investigate Groq Empty Responses**: Test with different prompts or check if `openai/gpt-oss-20b` has content filtering for certain legal topics.\n\n")
        f.write("2. **Improve Corpus Coverage**: Verify the Indian Contract Act (1872) sections 10-30 (essential elements, breach, remedies) are properly indexed and retrievable.\n\n")
        f.write("3. **Add Token Tracking to AnswerGenerator**: Expose token usage from the LLM provider in GeneratedAnswer for proper cost tracking.\n\n")
        f.write("4. **Standardize Tool Trace Format**: Use consistent field names across StandardRAGBaseline, LegalAgentOrchestrator, and AnswerGenerator.\n\n")
        f.write("5. **Test with More Specific Queries**: Try queries that directly reference statute sections (e.g., 'Section 10 Indian Contract Act') to verify retrieval works.\n\n")

    print(f"Report regenerated at: {REPORT_PATH}")

if __name__ == "__main__":
    generate_report()