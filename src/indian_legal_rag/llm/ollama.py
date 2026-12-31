"""Local Qwen inference. Never forward documents through environment proxies."""

import httpx

from .provider import LLMProvider, LLMResponse

MODEL = "qwen3:4b"


def client():
    return httpx.Client(
        base_url="http://127.0.0.1:11434",
        trust_env=False,
        follow_redirects=False,
        timeout=httpx.Timeout(90, connect=2),
    )


def readiness():
    try:
        with client() as session:
            tags = session.get("/api/tags", timeout=2).raise_for_status().json()["models"]
        for tag in tags:
            if (
                tag.get("name") == MODEL
                and not tag.get("remote_model")
                and not tag.get("remote_host")
            ):
                return dict(available=True, model=MODEL, message="Ollama ready")
        message = "Install the local model with ollama pull " + MODEL
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
        message = "Start Ollama on this computer"
    return dict(available=False, model=MODEL, message=message)


class OllamaProvider(LLMProvider):
    def get_provider_name(self):
        return "ollama"

    def get_model_name(self):
        return MODEL

    def generate(self, request):
        status = readiness()
        if not status["available"]:
            return LLMResponse("", "ollama", MODEL, success=False, error=status["message"])
        messages = []
        if request.system_prompt:
            messages.append(dict(role="system", content=request.system_prompt))
        messages.append(dict(role="user", content=request.prompt))
        options = dict(
            num_ctx=request.metadata.get("context", 2048 if "schema" in request.metadata else 8192),
            num_predict=request.max_tokens,
            temperature=request.temperature,
        )
        if request.stop_sequences:
            options["stop"] = request.stop_sequences
        payload = dict(
            model=MODEL,
            messages=messages,
            options=options,
            think=False,
            stream=False,
            format=request.metadata.get("schema", "json"),
        )
        try:
            with client() as session:
                data = session.post("/api/chat", json=payload).raise_for_status().json()
            content = data["message"]["content"].strip()
            if not content or not data.get("done"):
                raise ValueError
            prompt = int(data.get("prompt_eval_count", 0))
            output = int(data.get("eval_count", 0))
            return LLMResponse(
                content,
                "ollama",
                MODEL,
                tokens_used=prompt + output,
                metadata=dict(
                    finish_reason=data.get("done_reason"),
                    prompt_tokens=prompt,
                    completion_tokens=output,
                ),
            )
        except httpx.TimeoutException:
            return LLMResponse("", "ollama", MODEL, success=False, error="Ollama timed out")
        except httpx.HTTPStatusError as exc:
            return LLMResponse(
                "",
                "ollama",
                MODEL,
                success=False,
                error=f"Ollama returned HTTP {exc.response.status_code}",
            )
        except (httpx.HTTPError, KeyError, ValueError, TypeError, AttributeError):
            return LLMResponse(
                "",
                "ollama",
                MODEL,
                success=False,
                error="Ollama did not return a complete response",
            )
