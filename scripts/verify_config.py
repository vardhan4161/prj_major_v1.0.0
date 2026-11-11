#!/usr/bin/env python
"""
Verify API keys are loaded from .env file without displaying them.
"""

from dotenv import load_dotenv
import os

load_dotenv()

print("Verifying API keys in environment...")
print("-" * 50)

keys = {
    "GEMINI_API_KEY": "Google Gemini",
    "NVIDIA_API_KEY": "NVIDIA NIM",
    "GROQ_API_KEY": "Groq",
}

all_set = True
for env_var, provider_name in keys.items():
    value = os.getenv(env_var)
    if value:
        print(f"[OK] {provider_name} ({env_var}): SET (length: {len(value)})")
    else:
        print(f"[ERROR] {provider_name} ({env_var}): NOT SET")
        all_set = False

print("-" * 50)
if all_set:
    print("All three API keys are configured!")
else:
    print("Some API keys are missing.")

print("-" * 50)

# Also test provider instantiation (without making API calls)
print("\nTesting provider instantiation...")
sys_path_added = False
try:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
    sys_path_added = True

    from indian_legal_rag.llm import create_llm_provider

    for provider_name in ["gemini", "nvidia", "groq"]:
        try:
            provider = create_llm_provider(provider_name)
            print(f"✅ {provider_name}: Provider created successfully")
            print(f"   Provider name: {provider.get_provider_name()}")
            print(f"   Model: {provider.get_model_name()}")
        except Exception as e:
            print(f"❌ {provider_name}: Failed - {e}")

except Exception as e:
    print(f"Error testing providers: {e}")

print("\nConfiguration verification complete.")