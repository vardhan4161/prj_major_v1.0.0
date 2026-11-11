from dotenv import load_dotenv
load_dotenv('.env')

import sys
sys.path.insert(0, 'src')

# Clear the cache
from indian_legal_rag.config import get_settings
get_settings.cache_clear()

settings = get_settings()
print('provider:', settings.llm.provider)
print('model:', settings.llm.model)
print('free_tier_only:', settings.llm.free_tier_only)
print('explicit_provider:', settings.llm.explicit_provider)
print('explicit_model:', settings.llm.explicit_model)

# Now test get_default_provider
from indian_legal_rag.llm import get_default_provider
try:
    provider = get_default_provider()
    print('Provider:', provider.get_provider_name())
    print('Model:', provider.get_model_name())
except Exception as e:
    print('Error:', e)
    import traceback
    traceback.print_exc()