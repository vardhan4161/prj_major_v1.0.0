from dotenv import load_dotenv
load_dotenv('.env')

import sys
sys.path.insert(0, 'src')

from indian_legal_rag.config import get_settings
from indian_legal_rag.llm import get_default_provider
from indian_legal_rag.tools import LegalTools, ToolResult
from indian_legal_rag.generation import create_answer_generator, AnswerGenerator
from indian_legal_rag.agent import create_orchestrator

# Test the answer generator directly with the evidence from the orchestrator
print("=== Testing AnswerGenerator Directly ===")

# Create tools
settings = get_settings()
tools = LegalTools(
    index_dir=settings.paths.index_dir,
    processed_dir=settings.paths.processed_data_dir,
    default_top_k=settings.retrieval.default_top_k,
)

# Search for evidence
question = "What is Article 14 of the Indian Constitution?"
search_result = tools.search_statutes(query=question, top_k=10, include_text=True)
print(f"Search results: {search_result.success}, count: {search_result.data.get('count', 0) if search_result.data else 0}")

# Get full documents for top results
tool_results = [search_result]
if search_result.success and search_result.data and "results" in search_result.data:
    for item in search_result.data["results"][:3]:
        statute_id = item.get("statute_id", "")
        if statute_id:
            full_result = tools.get_statute_content(statute_id=statute_id, include_chunks=True)
            tool_results.append(full_result)
            print(f"Full doc {statute_id}: {full_result.success}, provision: {full_result.data.get('provision_name', '') if full_result.data else 'N/A'}")

# Create answer generator
answer_generator = create_answer_generator(legal_tools=tools)

# Generate answer
print("\n=== Generating Answer ===")
answer = answer_generator.generate_answer(
    question=question,
    tool_results=tool_results,
    tool_trace=[],
)

print(f"\n=== Answer ===")
print(f"Status: {answer.status}")
print(f"Answer: {answer.answer[:500]}...")
print(f"Tokens used: {answer.tokens_used}")
print(f"Prompt tokens: {answer.prompt_tokens}")
print(f"Completion tokens: {answer.completion_tokens}")
print(f"Reasoning tokens: {answer.reasoning_tokens}")
print(f"Citations: {len(answer.citations)}")
print(f"Evidence strength: {answer.evidence_strength}")

# Check what evidence texts were formatted
print("\n=== Formatted Evidence ===")
evidence_texts = answer_generator._format_evidence(tool_results)
for i, text in enumerate(evidence_texts):
    print(f"Evidence {i}: {text[:200]}...")

# Check evidence summary
evidence_summary = answer_generator._summarize_evidence(tool_results)
print(f"\nEvidence summary: {evidence_summary}")

# Check if evidence is considered insufficient
is_insufficient = answer_generator._is_evidence_insufficient(question, evidence_summary)
print(f"Is insufficient: {is_insufficient}")

# Build context
context = answer_generator._build_context(evidence_texts)
print(f"\nContext length: {len(context)}")
print(f"Context preview: {context[:500]}...")

# Generate with LLM directly
print("\n=== Direct LLM Generation ===")
answer_text, token_usage = answer_generator._generate_with_llm(question, context)
print(f"Answer text: {answer_text[:500]}...")
print(f"Token usage: {token_usage}")