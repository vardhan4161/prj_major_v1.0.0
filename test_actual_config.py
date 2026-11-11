from dotenv import load_dotenv
load_dotenv('.env')

import sys
sys.path.insert(0, 'src')

from indian_legal_rag.config import get_settings

s = get_settings()
print('LLM provider:', s.llm.provider)
print('LLM model:', s.llm.model)
print('LLM free_tier_only:', s.llm.free_tier_only)
print('LLM explicit_provider:', s.llm.explicit_provider)
print('LLM explicit_model:', s.llm.explicit_model)