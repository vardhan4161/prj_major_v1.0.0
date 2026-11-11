import os
# Reads GEMINI_API_KEY from environment or .env
os.environ['LLM__PROVIDER'] = 'gemini'
os.environ['LLM__FREE_TIER_ONLY'] = 'true'
os.environ['LLM__EXPLICIT_PROVIDER'] = 'gemini'
os.environ['LLM__EXPLICIT_MODEL'] = 'gemini-flash-latest'

# Clear the settings cache
import src.indian_legal_rag.config as config_module
config_module.get_settings.cache_clear()

from src.indian_legal_rag.agent.orchestrator import create_orchestrator

orchestrator = create_orchestrator()
question = 'What fundamental rights are guaranteed under the Indian Constitution?'
print('Testing orchestrator with:', question)
answer = orchestrator.answer_question(question)
print('Status:', answer.status.value)
print('Answer:', answer.answer)
print('Citations:', answer.citations)
print('Tokens:', answer.tokens_used)