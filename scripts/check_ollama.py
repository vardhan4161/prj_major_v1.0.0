"""Exercise the real local model with synthetic data only. No API key needed."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from indian_legal_rag.llm.ollama import OllamaProvider, readiness
from indian_legal_rag.llm.provider import LLMRequest


def main():
    status = readiness()
    if not status["available"]:
        raise SystemExit(status["message"] + ". Use run-local.cmd for retrieval only.")
    result = OllamaProvider().generate(
        LLMRequest(
            prompt='Return only the JSON object {"status":"ready"}',
            max_tokens=48,
            metadata={
                "schema": {
                    "type": "object",
                    "properties": {"status": {"type": "string", "enum": ["ready"]}},
                    "required": ["status"],
                    "additionalProperties": False,
                }
            },
        )
    )
    import json

    if not result.success:
        raise SystemExit(result.error or "Ollama failed")
    try:
        if json.loads(result.content) != {"status": "ready"}:
            raise ValueError()
    except ValueError:
        raise SystemExit("Ollama did not return the expected JSON. Check your Ollama version.")
    print(f"Local inference passed with {result.model}.")


if __name__ == "__main__":
    main()
