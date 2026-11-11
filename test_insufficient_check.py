from dotenv import load_dotenv
load_dotenv('.env')

import sys
sys.path.insert(0, 'src')

from indian_legal_rag.config import get_settings
from indian_legal_rag.tools import LegalTools
from indian_legal_rag.generation import AnswerGenerator

settings = get_settings()
tools = LegalTools(
    index_dir=settings.paths.index_dir,
    processed_dir=settings.paths.processed_data_dir,
    default_top_k=settings.retrieval.default_top_k,
)

question = "What is Article 14 of the Indian Constitution?"
search_result = tools.search_statutes(query=question, top_k=10, include_text=True)

tool_results = [search_result]
if search_result.success and search_result.data and "results" in search_result.data:
    for item in search_result.data["results"][:3]:
        statute_id = item.get("statute_id", "")
        if statute_id:
            full_result = tools.get_statute_content(statute_id=statute_id, include_chunks=True)
            tool_results.append(full_result)

answer_generator = AnswerGenerator()

evidence_summary = answer_generator._summarize_evidence(tool_results)
print(f"Evidence summary: {evidence_summary}")

question_lower = question.lower()
print(f"Question lower: {question_lower}")

# Check the conditions
print(f"'fundamental right' in question: {'fundamental right' in question_lower}")
print(f"'part iii' in question: {'part iii' in question_lower}")
print(f"'guaranteed under the indian constitution' in question: {'guaranteed under the indian constitution' in question_lower}")

# Check the fundamental rights condition
fr_terms = ["fundamental right", "part iii", "guaranteed under the indian constitution"]
fr_match = any(term in question_lower for term in fr_terms)
print(f"Fundamental rights match: {fr_match}")

if fr_match:
    key_articles = ["14", "15", "16", "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31", "32"]
    has_key_article = any(f"Article {art}" in evidence_summary or f"article {art}" in evidence_summary.lower() for art in key_articles)
    print(f"Has key article: {has_key_article}")
    for art in key_articles:
        in_summary = f"Article {art}" in evidence_summary
        in_summary_lower = f"article {art}" in evidence_summary.lower()
        if in_summary or in_summary_lower:
            print(f"  Article {art}: in_summary={in_summary}, in_summary_lower={in_summary_lower}")

# Check the simple heuristic
print(f"'No evidence' in summary: {'No evidence' in evidence_summary}")
print(f"'0 statute' in summary: {'0 statute' in evidence_summary}")

# Final result
result = answer_generator._is_evidence_insufficient(question, evidence_summary)
print(f"\n_is_evidence_insufficient result: {result}")