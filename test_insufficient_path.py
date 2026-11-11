from dotenv import load_dotenv
load_dotenv('.env')

import sys
sys.path.insert(0, 'src')

from indian_legal_rag.config import get_settings
from indian_legal_rag.tools import LegalTools
from indian_legal_rag.generation import create_answer_generator
from indian_legal_rag.agent import create_orchestrator

# Test with a question that has no evidence
print("=== Testing INSUFFICIENT_EVIDENCE Path ===")

settings = get_settings()
tools = LegalTools(
    index_dir=settings.paths.index_dir,
    processed_dir=settings.paths.processed_data_dir,
    default_top_k=settings.retrieval.default_top_k,
)

answer_generator = create_answer_generator(legal_tools=tools)
orchestrator = create_orchestrator(
    legal_tools=tools,
    answer_generator=answer_generator,
)

# Question about a very obscure topic that likely has no evidence
question = "What are the legal provisions for time travel in the Indian Constitution?"
print(f"\nQuestion: {question}")

answer = orchestrator.answer_question(question)

print(f"\n=== Answer ===")
print(f"Status: {answer.status}")
print(f"Answer: {answer.answer[:300]}...")
print(f"Tokens used: {answer.tokens_used}")
print(f"Evidence strength: {answer.evidence_strength}")
print(f"Tool calls: {len(answer.tool_trace)}")

for i, tc in enumerate(answer.tool_trace):
    print(f"  Tool {i+1}: {tc['tool_name']} - {tc['status']} - {tc.get('result_summary', {})}")