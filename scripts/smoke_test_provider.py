#!/usr/bin/env python
"""
Smoke test for free-tier LLM providers.

This script sends a single test prompt to the configured provider
to verify connectivity and basic functionality.

REQUIRES EXPLICIT CONFIRMATION: Use --confirm flag to proceed.
"""

import sys
import os
import argparse
from pathlib import Path
from datetime import datetime

# Load environment variables from .env
from dotenv import load_dotenv
load_dotenv()

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from indian_legal_rag.config import get_settings
from indian_legal_rag.logging_config import configure_logging, get_logger
from indian_legal_rag.llm import (
    LLMRequest,
    get_default_provider,
    ConfigurationError,
    FREE_TIER_MODELS,
)

logger = get_logger(__name__)


# Free-tier eligibility info (from research as of 2025-10)
FREE_TIER_INFO = {
    "gemini": {
        "models": ["gemini-flash-latest", "gemini-flash-lite-latest", "gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3.8-flash", "gemini-3.8-flash-lite"],
        "rate_limits": "Free tier limits vary; check Google AI Studio for current limits",
        "billing_required": False,
        "uncertainties": [
            "Free tier may require Google Cloud billing account setup (no charge but card on file)",
            "Rate limits may vary by region and model",
            "Model names and availability subject to rapid change (google.generativeai is deprecated)",
        ],
    },
    "nvidia": {
        "models": ["nvidia/nemotron-3-ultra-550b-a55b", "nvidia/nemotron-3-super-120b-a12b", "meta/llama-3.2-11b-vision-instruct", "google/gemma-3-12b-it", "google/gemma-3-4b-it", "mistralai/mistral-7b-instruct-v0.3", "microsoft/phi-3.5-moe-instruct"],
        "rate_limits": "Varies by model; check build.nvidia.com for current limits",
        "billing_required": False,
        "uncertainties": [
            "Free tier via build.nvidia.com may require NVIDIA account",
            "Rate limits not publicly documented for all models",
            "Models deprecated rapidly; check current availability before use",
        ],
    },
    "groq": {
        "models": ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b", "google/gemma-2-9b-it", "meta-llama/llama-3.3-70b-instruct"],
        "rate_limits": "Free tier: 30 RPM for most models; check Groq console for current limits",
        "billing_required": False,
        "uncertainties": [
            "Free tier limits subject to change",
            "Models deprecated rapidly; check current availability before use",
            "Higher rate limits require paid plan",
        ],
    },
}


def print_smoke_test_info(provider: str, model: str, max_tokens: int):
    """Print smoke test information for user confirmation."""
    info = FREE_TIER_INFO.get(provider.lower(), {})

    print("\n" + "=" * 70)
    print("SMOKE TEST CONFIGURATION")
    print("=" * 70)
    print(f"Provider:        {provider}")
    print(f"Model:           {model}")
    print(f"Max output tokens: {max_tokens}")
    print(f"Max requests:    1 (smoke test)")
    print(f"Date:            {datetime.now().isoformat()}")

    print(f"\n--- Free-Tier Eligibility (as of research) ---")
    print(f"Allowed models:  {info.get('models', 'Unknown')}")
    print(f"Rate limits:     {info.get('rate_limits', 'Unknown')}")
    print(f"Billing required: {info.get('billing_required', 'Unknown')}")

    uncertainties = info.get('uncertainties', [])
    if uncertainties:
        print(f"\n--- Uncertainties / Caveats ---")
        for u in uncertainties:
            print(f"  [!] {u}")

    # Check if model is in allowlist
    allowed = FREE_TIER_MODELS.get(provider.lower(), [])
    if model not in allowed:
        print(f"\n[ERROR] Model '{model}' is NOT in the free-tier allowlist for {provider}!")
        print(f"   Allowed models: {allowed}")
        return False

    print(f"\n[OK] Model '{model}' is in the free-tier allowlist for {provider}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Smoke test free-tier LLM provider")
    parser.add_argument("--provider", help="Provider name (gemini, nvidia, groq)")
    parser.add_argument("--model", help="Model ID")
    parser.add_argument("--prompt", default="What is the capital of India?", help="Test prompt")
    parser.add_argument("--max-tokens", type=int, default=100, help="Max output tokens")
    parser.add_argument("--temperature", type=float, default=0.0, help="Temperature")
    parser.add_argument("--confirm", action="store_true", help="Confirm and execute the test")
    parser.add_argument("--list-providers", action="store_true", help="List available free-tier providers and models")

    args = parser.parse_args()

    if args.list_providers:
        print("Free-tier providers and models:")
        for provider, models in FREE_TIER_MODELS.items():
            print(f"  {provider}: {', '.join(models)}")
        return 0

    # Get settings
    settings = get_settings()

    # Determine provider and model
    provider = args.provider or getattr(settings.llm, 'explicit_provider', None)
    model = args.model or getattr(settings.llm, 'explicit_model', None)

    if not provider:
        print("❌ Error: Provider not specified. Use --provider or set LLM_EXPLICIT_PROVIDER")
        return 1

    if not model:
        print("❌ Error: Model not specified. Use --model or set LLM_EXPLICIT_MODEL")
        return 1

    # Print configuration and check eligibility
    eligible = print_smoke_test_info(provider, model, args.max_tokens)

    if not eligible:
        print("\n❌ Cannot proceed: model not in free-tier allowlist")
        return 1

    if not args.confirm:
        print("\n" + "=" * 70)
        print("[!] CONFIRMATION REQUIRED")
        print("=" * 70)
        print("This will make ONE real API call to the provider.")
        print("Re-run with --confirm to proceed.")
        print("=" * 70)
        return 0

    # Check for uncertainties
    info = FREE_TIER_INFO.get(provider.lower(), {})
    if info.get('uncertainties'):
        print("\n[!] There are uncertainties about free-tier eligibility.")
        print("Please verify the provider's current free-tier terms before proceeding.")
        if not args.confirm:
            response = input("Do you want to continue anyway? [y/N]: ")
            if response.lower() != 'y':
                print("Aborted.")
                return 0
        else:
            print("[*] --confirm provided, proceeding despite uncertainties...")

    # Configure logging
    configure_logging(log_level="INFO", log_format="console")

    print("\n[*] Executing smoke test...")

    try:
        # Create provider directly using CLI args (bypasses config free_tier_only checks)
        from indian_legal_rag.llm import create_llm_provider
        provider_instance = create_llm_provider(
            provider,
            api_key=os.getenv(f"{provider.upper()}_API_KEY"),
            model=model,
        )

        # Create request
        request = LLMRequest(
            prompt=args.prompt,
            system_prompt="You are a helpful assistant. Answer concisely.",
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )

        # Execute
        response = provider_instance.generate(request)

        print("\n" + "=" * 70)
        print("SMOKE TEST RESULT")
        print("=" * 70)
        print(f"Provider:      {response.provider}")
        print(f"Model:         {response.model}")
        print(f"Success:       {response.success}")
        print(f"Latency:       {response.latency_ms:.1f} ms")
        print(f"Tokens used:   {response.tokens_used}")
        print(f"\nResponse:")
        print(response.content)

        if not response.success:
            print(f"\n[ERROR] Error: {response.error}")
            return 1

        print("\n[OK] Smoke test completed successfully!")
        return 0

    except ConfigurationError as e:
        print(f"\n❌ Configuration Error: {e}")
        return 1
    except ValueError as e:
        print(f"\n❌ Value Error: {e}")
        return 1
    except ImportError as e:
        print(f"\n❌ Missing dependency: {e}")
        print("Install required package and try again.")
        return 1
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        logger.exception("smoke_test_failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())