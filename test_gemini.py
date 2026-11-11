#!/usr/bin/env python
"""Test Gemini LLM provider with real API key."""

# Load .env into os.environ first
from dotenv import load_dotenv
load_dotenv()

from indian_legal_rag.llm import get_default_provider

def test_gemini():
    print("Testing Gemini provider...")
    provider = get_default_provider()
    print(f"Provider: {provider.get_provider_name()}")
    print(f"Model: {provider.get_model_name()}")

    # Test a simple generation
    from indian_legal_rag.llm import LLMRequest
    request = LLMRequest(
        prompt="What is Article 21 of the Indian Constitution?",
        system_prompt="You are a legal expert. Answer briefly.",
        temperature=0.0,
        max_tokens=500
    )

    response = provider.generate(request)
    print(f"Success: {response.success}")
    print(f"Content: {response.content[:200]}...")
    print(f"Tokens: {response.tokens_used}")
    print(f"Latency: {response.latency_ms:.0f}ms")

    if not response.success:
        print(f"Error: {response.error}")

if __name__ == "__main__":
    test_gemini()