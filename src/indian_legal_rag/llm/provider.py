"""
LLM Provider Abstraction for Indian Legal Agentic RAG.

Provides a unified interface for different LLM providers with offline/mock mode support.
"""

import os
import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional
from enum import Enum
from pathlib import Path

from ..config import get_settings
from ..logging_config import get_logger

logger = get_logger(__name__)


class LLMProviderType(Enum):
    """Supported LLM provider types."""
    NONE = "none"
    MOCK = "mock"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"
    NVIDIA = "nvidia"
    GROQ = "groq"


@dataclass
class LLMResponse:
    """Standardized LLM response."""
    content: str
    provider: str
    model: str
    tokens_used: int = 0
    latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    success: bool = True
    error: str | None = None


@dataclass
class LLMRequest:
    """Standardized LLM request."""
    prompt: str
    system_prompt: str | None = None
    temperature: float = 0.0
    max_tokens: int = 2048
    stop_sequences: list[str] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    @abstractmethod
    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a response from the LLM."""
        pass

    @abstractmethod
    def get_provider_name(self) -> str:
        """Get the provider name."""
        pass

    @abstractmethod
    def get_model_name(self) -> str:
        """Get the model name."""
        pass


class MockLLMProvider(LLMProvider):
    """
    Mock LLM provider for testing and offline mode.

    Returns pre-defined responses based on prompt patterns.
    """

    def __init__(self, responses: dict[str, str] | None = None):
        self.responses = responses or self._default_responses()
        self.call_count = 0

    def _default_responses(self) -> dict[str, str]:
        """Default mock responses for common legal queries."""
        return {
            "default": (
                "Based on the provided legal sources, I can provide the following analysis. "
                "However, this is a mock response - please configure a real LLM provider for actual legal analysis."
            ),
            "insufficient_evidence": (
                "INSUFFICIENT_EVIDENCE: The retrieved sources do not contain adequate information "
                "to answer this legal question with confidence. Please consult the relevant statutes "
                "and case law directly."
            ),
            "citation_verification": (
                "CITATION_CHECK: The citations provided appear to reference valid statute provisions. "
                "However, verification against official sources is recommended."
            ),
        }

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a mock response."""
        start_time = time.time()
        self.call_count += 1

        # Simple pattern matching for mock responses
        prompt_lower = request.prompt.lower()

        if "insufficient" in prompt_lower or "not enough" in prompt_lower:
            content = self.responses.get("insufficient_evidence", self.responses["default"])
        elif "citation" in prompt_lower or "verify" in prompt_lower:
            content = self.responses.get("citation_verification", self.responses["default"])
        else:
            content = self.responses.get("default", self.responses["default"])

        # Add a marker that this is a mock response
        content = f"[MOCK RESPONSE - Call #{self.call_count}]\n\n{content}"

        latency_ms = (time.time() - start_time) * 1000

        return LLMResponse(
            content=content,
            provider="mock",
            model="mock-v1",
            tokens_used=len(content.split()),
            latency_ms=latency_ms,
            metadata={"mock_call": self.call_count},
        )

    def get_provider_name(self) -> str:
        return "mock"

    def get_model_name(self) -> str:
        return "mock-v1"


class OpenAIProvider(LLMProvider):
    """OpenAI API provider."""

    def __init__(self, api_key: str | None = None, model: str = "gpt-4o-mini", **kwargs):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model
        self.kwargs = kwargs
        self._client = None

        if not self.api_key:
            raise ValueError("OpenAI API key not provided. Set OPENAI_API_KEY environment variable or pass api_key parameter.")

    def _get_client(self):
        """Lazy load OpenAI client."""
        if self._client is None:
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=self.api_key)
            except ImportError:
                raise ImportError("OpenAI package not installed. Run: pip install openai")
        return self._client

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate response using OpenAI API."""
        start_time = time.time()

        try:
            client = self._get_client()

            messages = []
            if request.system_prompt:
                messages.append({"role": "system", "content": request.system_prompt})
            messages.append({"role": "user", "content": request.prompt})

            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                stop=request.stop_sequences,
                **self.kwargs,
            )

            content = response.choices[0].message.content or ""
            tokens_used = response.usage.total_tokens if response.usage else 0

            latency_ms = (time.time() - start_time) * 1000

            return LLMResponse(
                content=content,
                provider="openai",
                model=self.model,
                tokens_used=tokens_used,
                latency_ms=latency_ms,
                metadata={"finish_reason": response.choices[0].finish_reason},
            )

        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            logger.error("openai_generation_failed", error=str(e))

            return LLMResponse(
                content="",
                provider="openai",
                model=self.model,
                latency_ms=latency_ms,
                success=False,
                error=str(e),
            )

    def get_provider_name(self) -> str:
        return "openai"

    def get_model_name(self) -> str:
        return self.model


class AnthropicProvider(LLMProvider):
    """Anthropic API provider."""

    def __init__(self, api_key: str | None = None, model: str = "claude-3-5-sonnet-20241022", **kwargs):
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.model = model
        self.kwargs = kwargs
        self._client = None

        if not self.api_key:
            raise ValueError("Anthropic API key not provided. Set ANTHROPIC_API_KEY environment variable or pass api_key parameter.")

    def _get_client(self):
        """Lazy load Anthropic client."""
        if self._client is None:
            try:
                import anthropic
                self._client = anthropic.Anthropic(api_key=self.api_key)
            except ImportError:
                raise ImportError("Anthropic package not installed. Run: pip install anthropic")
        return self._client

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate response using Anthropic API."""
        start_time = time.time()

        try:
            client = self._get_client()

            system = request.system_prompt or ""
            messages = [{"role": "user", "content": request.prompt}]

            response = client.messages.create(
                model=self.model,
                system=system,
                messages=messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                stop_sequences=request.stop_sequences,
                **self.kwargs,
            )

            content = response.content[0].text if response.content else ""
            tokens_used = response.usage.input_tokens + response.usage.output_tokens if response.usage else 0

            latency_ms = (time.time() - start_time) * 1000

            return LLMResponse(
                content=content,
                provider="anthropic",
                model=self.model,
                tokens_used=tokens_used,
                latency_ms=latency_ms,
                metadata={"stop_reason": response.stop_reason},
            )

        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            logger.error("anthropic_generation_failed", error=str(e))

            return LLMResponse(
                content="",
                provider="anthropic",
                model=self.model,
                latency_ms=latency_ms,
                success=False,
                error=str(e),
            )

    def get_provider_name(self) -> str:
        return "anthropic"

    def get_model_name(self) -> str:
        return self.model


class ConfigurationError(Exception):
    """Raised when provider configuration is invalid or missing required settings."""
    pass


# Free-tier model allowlist for zero-paid-usage enforcement
FREE_TIER_MODELS: dict[str, list[str]] = {
    "gemini": ["gemini-flash-latest", "gemini-flash-lite-latest", "gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3.8-flash", "gemini-3.8-flash-lite"],
    "nvidia": ["nvidia/nemotron-3-ultra-550b-a55b", "nvidia/nemotron-3-super-120b-a12b", "meta/llama-3.2-11b-vision-instruct", "google/gemma-3-12b-it", "google/gemma-3-4b-it", "mistralai/mistral-7b-instruct-v0.3", "microsoft/phi-3.5-moe-instruct", "nvidia/nemotron-3-ultra"],
    "groq": ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b", "google/gemma-2-9b-it", "meta-llama/llama-3.3-70b-instruct"],
}


def _validate_free_tier_model(provider: str, model: str) -> None:
    """Validate that the model is in the free-tier allowlist for the provider."""
    allowed = FREE_TIER_MODELS.get(provider.lower(), [])
    if model not in allowed:
        raise ConfigurationError(
            f"Model '{model}' is not in the free-tier allowlist for provider '{provider}'. "
            f"Allowed models: {allowed}. Set free_tier_only=False to use other models."
        )


class GeminiProvider(LLMProvider):
    """Google Gemini API provider."""

    def __init__(self, api_key: str | None = None, model: str = "gemini-flash-latest", **kwargs):
        import os
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model = model
        self.kwargs = kwargs
        self._client = None

        if not self.api_key:
            raise ValueError("Gemini API key not provided. Set GEMINI_API_KEY environment variable or pass api_key parameter.")

    def _get_client(self):
        """Lazy load Gemini client."""
        if self._client is None:
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.api_key)
                self._client = genai.GenerativeModel(self.model)
            except ImportError:
                raise ImportError("Google Generative AI package not installed. Run: pip install google-generativeai")
        return self._client

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate response using Gemini API."""
        start_time = time.time()

        try:
            client = self._get_client()

            # Build the prompt with system prompt if provided
            full_prompt = request.prompt
            if request.system_prompt:
                full_prompt = f"{request.system_prompt}\n\n{request.prompt}"

            generation_config = {
                "temperature": request.temperature,
                "max_output_tokens": request.max_tokens,
            }
            if request.stop_sequences:
                generation_config["stop_sequences"] = request.stop_sequences

            response = client.generate_content(
                full_prompt,
                generation_config=generation_config,
            )

            content = response.text or ""
            # Gemini doesn't always return token counts in the same way
            tokens_used = 0
            if hasattr(response, 'usage_metadata') and response.usage_metadata:
                tokens_used = getattr(response.usage_metadata, 'total_token_count', 0)

            latency_ms = (time.time() - start_time) * 1000

            return LLMResponse(
                content=content,
                provider="gemini",
                model=self.model,
                tokens_used=tokens_used,
                latency_ms=latency_ms,
                metadata={
                    "finish_reason": getattr(response.candidates[0], 'finish_reason', None) if response.candidates else None,
                    "safety_ratings": [str(r) for r in response.candidates[0].safety_ratings] if response.candidates and response.candidates[0].safety_ratings else [],
                },
            )

        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            error_str = str(e).lower()
            logger.error("gemini_generation_failed", error=str(e))

            # Check for quota/billing errors - fail fast, no retry
            if any(keyword in error_str for keyword in ["quota", "rate limit", "429", "billing", "payment", "402", "credit card"]):
                return LLMResponse(
                    content="",
                    provider="gemini",
                    model=self.model,
                    latency_ms=latency_ms,
                    success=False,
                    error=f"Quota/billing error: {e}",
                )

            return LLMResponse(
                content="",
                provider="gemini",
                model=self.model,
                latency_ms=latency_ms,
                success=False,
                error=str(e),
            )

    def get_provider_name(self) -> str:
        return "gemini"

    def get_model_name(self) -> str:
        return self.model


class NVIDIAProvider(LLMProvider):
    """NVIDIA NIM API provider."""

    def __init__(self, api_key: str | None = None, model: str = "meta/llama-3.1-8b-instruct", **kwargs):
        import os
        self.api_key = api_key or os.getenv("NVIDIA_API_KEY")
        self.model = model
        self.kwargs = kwargs
        self._client = None
        self.base_url = kwargs.get("base_url", "https://integrate.api.nvidia.com/v1")

        if not self.api_key:
            raise ValueError("NVIDIA API key not provided. Set NVIDIA_API_KEY environment variable or pass api_key parameter.")

    def _get_client(self):
        """Lazy load OpenAI-compatible client for NVIDIA NIM."""
        if self._client is None:
            try:
                from openai import OpenAI
                self._client = OpenAI(
                    api_key=self.api_key,
                    base_url=self.base_url,
                    timeout=60.0,
                    max_retries=0,
                )
            except ImportError:
                raise ImportError("OpenAI package not installed. Run: pip install openai")
        return self._client

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate response using NVIDIA NIM API (OpenAI-compatible)."""
        start_time = time.time()

        try:
            client = self._get_client()

            messages = []
            if request.system_prompt:
                messages.append({"role": "system", "content": request.system_prompt})
            messages.append({"role": "user", "content": request.prompt})

            options = dict(self.kwargs)
            if (request.metadata.get("task") == "excerpt"
                    and self.model == "nvidia/nemotron-3.5-super-vl-120b-a12b"):
                options.setdefault("extra_body", {"chat_template_kwargs": {"enable_thinking": False}})

            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                stop=request.stop_sequences,
                **options,
            )

            content = response.choices[0].message.content or ""
            tokens_used = response.usage.total_tokens if response.usage else 0

            latency_ms = (time.time() - start_time) * 1000

            return LLMResponse(
                content=content,
                provider="nvidia",
                model=self.model,
                tokens_used=tokens_used,
                latency_ms=latency_ms,
                metadata={
                    "prompt_tokens": getattr(response.usage, "prompt_tokens", 0),
                    "completion_tokens": getattr(response.usage, "completion_tokens", 0),
                    "reasoning_tokens": getattr(
                        getattr(response.usage, "completion_tokens_details", None), "reasoning_tokens", 0
                    ),
                    "finish_reason": response.choices[0].finish_reason,
                },
            )

        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            error_str = str(e).lower()
            logger.error("nvidia_generation_failed", error=str(e))

            # Check for quota/billing errors - fail fast, no retry
            if any(keyword in error_str for keyword in ["quota", "rate limit", "429", "billing", "payment", "402", "credit card", "insufficient credits"]):
                return LLMResponse(
                    content="",
                    provider="nvidia",
                    model=self.model,
                    latency_ms=latency_ms,
                    success=False,
                    error=f"Quota/billing error: {e}",
                )

            return LLMResponse(
                content="",
                provider="nvidia",
                model=self.model,
                latency_ms=latency_ms,
                success=False,
                error=str(e),
            )

    def get_provider_name(self) -> str:
        return "nvidia"

    def get_model_name(self) -> str:
        return self.model


class GroqProvider(LLMProvider):
    """Groq API provider."""

    def __init__(self, api_key: str | None = None, model: str = "llama-3.1-8b-instant", **kwargs):
        import os
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.model = model
        self.kwargs = kwargs
        self._client = None

        if not self.api_key:
            raise ValueError("Groq API key not provided. Set GROQ_API_KEY environment variable or pass api_key parameter.")

    def _get_client(self):
        """Lazy load Groq client."""
        if self._client is None:
            try:
                from groq import Groq
                self._client = Groq(api_key=self.api_key)
            except ImportError:
                raise ImportError("Groq package not installed. Run: pip install groq")
        return self._client

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate response using Groq API."""
        start_time = time.time()

        try:
            client = self._get_client()

            messages = []
            if request.system_prompt:
                messages.append({"role": "system", "content": request.system_prompt})
            messages.append({"role": "user", "content": request.prompt})

            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                stop=request.stop_sequences,
                **self.kwargs,
            )

            # Handle reasoning models (e.g., openai/gpt-oss-20b) that output to reasoning field
            content = response.choices[0].message.content or ""
            if not content and hasattr(response.choices[0].message, 'reasoning'):
                content = response.choices[0].message.reasoning or ""

            tokens_used = response.usage.total_tokens if response.usage else 0

            # Extract token breakdown for reasoning models
            metadata = {
                "finish_reason": response.choices[0].finish_reason,
            }
            if response.usage:
                metadata["prompt_tokens"] = response.usage.prompt_tokens
                metadata["completion_tokens"] = response.usage.completion_tokens
                if hasattr(response.usage, 'completion_tokens_details') and response.usage.completion_tokens_details:
                    if hasattr(response.usage.completion_tokens_details, 'reasoning_tokens'):
                        metadata["reasoning_tokens"] = response.usage.completion_tokens_details.reasoning_tokens

            latency_ms = (time.time() - start_time) * 1000

            return LLMResponse(
                content=content,
                provider="groq",
                model=self.model,
                tokens_used=tokens_used,
                latency_ms=latency_ms,
                metadata=metadata,
            )

        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            error_str = str(e).lower()
            logger.error("groq_generation_failed", error=str(e))

            # Check for quota/billing errors - fail fast, no retry
            if any(keyword in error_str for keyword in ["quota", "rate limit", "429", "billing", "payment", "402", "credit card", "insufficient credits"]):
                return LLMResponse(
                    content="",
                    provider="groq",
                    model=self.model,
                    latency_ms=latency_ms,
                    success=False,
                    error=f"Quota/billing error: {e}",
                )

            return LLMResponse(
                content="",
                provider="groq",
                model=self.model,
                latency_ms=latency_ms,
                success=False,
                error=str(e),
            )

    def get_provider_name(self) -> str:
        return "groq"

    def get_model_name(self) -> str:
        return self.model


def create_llm_provider(
    provider_type: str | LLMProviderType = LLMProviderType.NONE,
    **kwargs
) -> LLMProvider:
    """
    Factory function to create LLM provider.

    Args:
        provider_type: Type of provider ("none", "mock", "openai", "anthropic", "gemini", "nvidia", "groq")
        **kwargs: Additional provider-specific arguments

    Returns:
        LLMProvider instance
    """
    if isinstance(provider_type, str):
        provider_type = LLMProviderType(provider_type.lower())

    if provider_type == LLMProviderType.NONE:
        # Return mock provider as fallback
        return MockLLMProvider()
    elif provider_type == LLMProviderType.MOCK:
        return MockLLMProvider(kwargs.get("responses"))
    elif provider_type == LLMProviderType.OPENAI:
        return OpenAIProvider(
            api_key=kwargs.get("api_key"),
            model=kwargs.get("model", "gpt-4o-mini"),
        )
    elif provider_type == LLMProviderType.ANTHROPIC:
        return AnthropicProvider(
            api_key=kwargs.get("api_key"),
            model=kwargs.get("model", "claude-3-5-sonnet-20241022"),
        )
    elif provider_type == LLMProviderType.GEMINI:
        return GeminiProvider(
            api_key=kwargs.get("api_key"),
            model=kwargs.get("model", "gemini-1.5-flash"),
        )
    elif provider_type == LLMProviderType.NVIDIA:
        return NVIDIAProvider(
            api_key=kwargs.get("api_key"),
            model=kwargs.get("model", "meta/llama-3.1-8b-instruct"),
        )
    elif provider_type == LLMProviderType.GROQ:
        return GroqProvider(
            api_key=kwargs.get("api_key"),
            model=kwargs.get("model", "llama-3.1-8b-instant"),
        )
    else:
        raise ValueError(f"Unknown provider type: {provider_type}")


def get_default_provider() -> LLMProvider:
    """Get default provider based on configuration."""
    settings = get_settings()
    provider_type = settings.llm.provider

    # Check if free_tier_only is enabled
    free_tier_only = getattr(settings.llm, 'free_tier_only', True)

    explicit_provider = None
    explicit_model = None

    if free_tier_only:
        # In free-tier-only mode, require explicit provider and model
        explicit_provider = getattr(settings.llm, 'explicit_provider', None)
        explicit_model = getattr(settings.llm, 'explicit_model', None)

        if not explicit_provider:
            raise ConfigurationError(
                "free_tier_only=True requires explicit_provider to be set. "
                "Set LLM_EXPLICIT_PROVIDER environment variable or add explicit_provider to config."
            )
        if not explicit_model:
            raise ConfigurationError(
                "free_tier_only=True requires explicit_model to be set. "
                "Set LLM_EXPLICIT_MODEL environment variable or add explicit_model to config."
            )

        # Validate provider is in free-tier allowlist
        if explicit_provider.lower() not in FREE_TIER_MODELS:
            raise ConfigurationError(
                f"Provider '{explicit_provider}' is not in the free-tier allowlist. "
                f"Allowed providers: {list(FREE_TIER_MODELS.keys())}"
            )

        # Validate model is in free-tier allowlist for this provider
        _validate_free_tier_model(explicit_provider, explicit_model)

        provider_type = explicit_provider.lower()

    if provider_type == "none":
        return MockLLMProvider()
    elif provider_type == "openai":
        return OpenAIProvider(model=settings.llm.model)
    elif provider_type == "anthropic":
        return AnthropicProvider(model=settings.llm.model)
    elif provider_type == "gemini":
        return GeminiProvider(model=explicit_model or settings.llm.model)
    elif provider_type == "nvidia":
        return NVIDIAProvider(model=explicit_model or settings.llm.model)
    elif provider_type == "groq":
        return GroqProvider(model=explicit_model or settings.llm.model)
    else:
        # In free-tier mode, this shouldn't happen due to validation above
        # In non-free-tier mode, fall back to mock
        if free_tier_only:
            raise ConfigurationError(f"Unknown provider type: {provider_type}")
        return MockLLMProvider()


# Convenience function for simple generation
def generate(
    prompt: str,
    system_prompt: str | None = None,
    provider: LLMProvider | None = None,
    **kwargs
) -> LLMResponse:
    """
    Simple generation function.

    Args:
        prompt: User prompt
        system_prompt: Optional system prompt
        provider: LLM provider (uses default if not provided)
        **kwargs: Additional generation parameters

    Returns:
        LLMResponse
    """
    if provider is None:
        provider = get_default_provider()

    request = LLMRequest(
        prompt=prompt,
        system_prompt=system_prompt,
        temperature=kwargs.get("temperature", 0.0),
        max_tokens=kwargs.get("max_tokens", 2048),
        stop_sequences=kwargs.get("stop_sequences"),
    )

    return provider.generate(request)