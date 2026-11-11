from dotenv import load_dotenv
load_dotenv('.env')

import sys
sys.path.insert(0, 'src')

from indian_legal_rag.config import get_settings
from indian_legal_rag.llm import get_default_provider, GroqProvider

# Test 1: Check settings
print("=== Settings ===")
s = get_settings()
print('provider:', s.llm.provider)
print('model:', s.llm.model)
print('free_tier_only:', s.llm.free_tier_only)
print('explicit_provider:', s.llm.explicit_provider)
print('explicit_model:', s.llm.explicit_model)

# Test 2: Get default provider
print("\n=== Default Provider ===")
try:
    provider = get_default_provider()
    print('Provider type:', type(provider).__name__)
    print('Provider name:', provider.get_provider_name())
    print('Model name:', provider.get_model_name())
except Exception as e:
    print('Error getting default provider:', e)

# Test 3: Create GroqProvider directly
print("\n=== Direct GroqProvider ===")
try:
    groq = GroqProvider(model="openai/gpt-oss-20b")
    print('GroqProvider created successfully')
    print('Model:', groq.get_model_name())

    # Test generation
    from indian_legal_rag.llm import LLMRequest
    request = LLMRequest(
        prompt="What is Article 14 of the Indian Constitution?",
        system_prompt="You are a legal expert.",
        temperature=0.0,
        max_tokens=512,
    )
    response = groq.generate(request)
    print('\n--- Generation Response ---')
    print('Success:', response.success)
    print('Content:', response.content[:200] if response.content else 'None')
    print('Error:', response.error)
    print('Tokens used:', response.tokens_used)
    print('Metadata:', response.metadata)
except Exception as e:
    print('Error:', e)
    import traceback
    traceback.print_exc()