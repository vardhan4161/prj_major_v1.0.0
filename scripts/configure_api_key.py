#!/usr/bin/env python
"""
Secure API key configuration script.
Prompts for API keys using hidden input and stores them in .env file.
"""

import os
import sys
from pathlib import Path
from getpass import getpass

# Project root
PROJECT_ROOT = Path(__file__).parent.parent
ENV_FILE = PROJECT_ROOT / ".env"
ENV_EXAMPLE = PROJECT_ROOT / ".env.example"

def read_env_file(path: Path) -> dict:
    """Read .env file and return key-value pairs."""
    env_vars = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                env_vars[key.strip()] = value.strip()
    return env_vars

def write_env_file(path: Path, env_vars: dict):
    """Write environment variables to .env file."""
    lines = []
    for key, value in env_vars.items():
        lines.append(f"{key}={value}")
    path.write_text("\n".join(lines) + "\n")

def ensure_env_file():
    """Ensure .env file exists, create from .env.example if needed."""
    if not ENV_FILE.exists():
        if ENV_EXAMPLE.exists():
            print(f"Creating .env from .env.example...")
            env_vars = read_env_file(ENV_EXAMPLE)
            write_env_file(ENV_FILE, env_vars)
            print(f"Created .env")
        else:
            print(f"Creating empty .env...")
            ENV_FILE.write_text("")
    else:
        print(f".env file already exists")

def prompt_for_key(provider: str, env_var: str, current_value: str | None) -> str | None:
    """Prompt user for API key with hidden input."""
    if current_value:
        print(f"\n{provider}: {env_var} is already set (length: {len(current_value)})")
        overwrite = input("Overwrite? [y/N]: ").strip().lower()
        if overwrite != 'y':
            print(f"Keeping existing {env_var}")
            return None

    print(f"\n{provider} API Key Setup")
    print("-" * 40)
    print(f"Enter your {provider} API key (input will be hidden):")

    # Use getpass for hidden input
    key = getpass(f"{env_var}: ").strip()

    if not key:
        print("No key entered. Skipping.")
        return None

    # Confirm by asking to re-enter
    confirm = getpass(f"Confirm {env_var} (re-enter): ").strip()

    if key != confirm:
        print("Keys do not match. Aborting.")
        return None

    return key

def main():
    if len(sys.argv) < 2:
        print("Usage: python configure_api_key.py <provider>")
        print("Providers: gemini, nvidia, groq")
        return 1

    provider = sys.argv[1].lower()

    provider_config = {
        "gemini": {"env_var": "GEMINI_API_KEY", "name": "Google Gemini"},
        "nvidia": {"env_var": "NVIDIA_API_KEY", "name": "NVIDIA NIM"},
        "groq": {"env_var": "GROQ_API_KEY", "name": "Groq"},
    }

    if provider not in provider_config:
        print(f"Unknown provider: {provider}")
        return 1

    config = provider_config[provider]

    print(f"\n{'='*60}")
    print(f"Configuring {config['name']} API Key")
    print(f"{'='*60}")

    # Ensure .env exists
    ensure_env_file()

    # Read current .env
    env_vars = read_env_file(ENV_FILE)
    current = env_vars.get(config['env_var'])

    # Prompt for key
    key = prompt_for_key(config['name'], config['env_var'], current)

    if key:
        env_vars[config['env_var']] = key
        write_env_file(ENV_FILE, env_vars)
        print(f"\n✅ {config['env_var']} saved to .env")

        # Verify
        print(f"Verification: {config['env_var']} is set (length: {len(key)})")
    else:
        print(f"\nNo changes made to {config['env_var']}")

    return 0

if __name__ == "__main__":
    sys.exit(main())