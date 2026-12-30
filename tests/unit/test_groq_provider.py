#!/usr/bin/env python
"""
Offline unit tests for GroqProvider.

These tests use mocked HTTP responses and do NOT call external APIs.
"""

import sys
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from indian_legal_rag.llm import (
    GroqProvider,
    LLMRequest,
    LLMResponse,
    ConfigurationError,
    FREE_TIER_MODELS,
    create_llm_provider,
)


class TestGroqProvider:
    """Test GroqProvider class."""

    def test_missing_api_key_raises_value_error(self):
        """Test that missing API key raises ValueError."""
        with patch.dict('os.environ', {}, clear=True):
            with pytest.raises(ValueError, match="Groq API key not provided"):
                GroqProvider(api_key=None)

    def test_invalid_api_key_returns_error_response(self):
        """Test that invalid API key returns error response."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = Exception("Invalid API key")

        with patch.object(GroqProvider, '_get_client', return_value=mock_client):
            provider = GroqProvider(api_key="invalid-key")
            request = LLMRequest(prompt="Test", temperature=0.0, max_tokens=100)
            response = provider.generate(request)

            assert response.success is False
            assert "Invalid API key" in response.error
            assert response.provider == "groq"

    def test_quota_exhausted_returns_error_no_retry(self):
        """Test that quota exhausted returns error and doesn't retry."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = Exception("429 Rate limit exceeded")

        with patch.object(GroqProvider, '_get_client', return_value=mock_client):
            provider = GroqProvider(api_key="test-key")
            request = LLMRequest(prompt="Test", temperature=0.0, max_tokens=100)
            response = provider.generate(request)

            assert response.success is False
            assert "Quota/billing error" in response.error
            # Verify create was only called once (no retry)
            assert mock_client.chat.completions.create.call_count == 1

    def test_billing_required_returns_error_no_retry(self):
        """Test that billing required returns error and doesn't retry."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = Exception("402 Payment required - credit card needed")

        with patch.object(GroqProvider, '_get_client', return_value=mock_client):
            provider = GroqProvider(api_key="test-key")
            request = LLMRequest(prompt="Test", temperature=0.0, max_tokens=100)
            response = provider.generate(request)

            assert response.success is False
            assert "Quota/billing error" in response.error

    def test_model_not_available_returns_error(self):
        """Test that model not available returns error."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = Exception("404 Model not found")

        with patch.object(GroqProvider, '_get_client', return_value=mock_client):
            provider = GroqProvider(api_key="test-key")
            request = LLMRequest(prompt="Test", temperature=0.0, max_tokens=100)
            response = provider.generate(request)

            assert response.success is False

    def test_timeout_returns_error(self):
        """Test that timeout returns error."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = TimeoutError("Request timed out")

        with patch.object(GroqProvider, '_get_client', return_value=mock_client):
            provider = GroqProvider(api_key="test-key")
            request = LLMRequest(prompt="Test", temperature=0.0, max_tokens=100)
            response = provider.generate(request)

            assert response.success is False

    def test_valid_response_returns_success(self):
        """Test that valid response returns success."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Test response"
        mock_response.choices[0].finish_reason = "stop"
        mock_response.usage = MagicMock()
        mock_response.usage.total_tokens = 50
        mock_client.chat.completions.create.return_value = mock_response

        with patch.object(GroqProvider, '_get_client', return_value=mock_client):
            provider = GroqProvider(api_key="test-key", model="llama-3.1-8b-instant")
            request = LLMRequest(prompt="Test", temperature=0.0, max_tokens=100)
            response = provider.generate(request)

            assert response.success is True
            assert response.content == "Test response"
            assert response.tokens_used == 50
            assert response.provider == "groq"
            assert response.model == "llama-3.1-8b-instant"

    def test_reasoning_model_content_extraction(self):
        """Test that reasoning models (e.g., openai/gpt-oss-20b) extract content from reasoning field when content is empty."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        # Reasoning model: content is empty, answer is in reasoning field
        mock_response.choices[0].message.content = ""
        mock_response.choices[0].message.reasoning = "Answer: Essential elements of a valid contract under Indian law are offer, acceptance, consideration, capacity, free consent, and lawful object. These are defined in Sections 10-25 of the Indian Contract Act, 1872."
        mock_response.choices[0].finish_reason = "length"
        mock_response.usage = MagicMock()
        mock_response.usage.total_tokens = 2179
        mock_response.usage.prompt_tokens = 131
        mock_response.usage.completion_tokens = 2048
        # Add completion_tokens_details with reasoning_tokens for reasoning models
        mock_response.usage.completion_tokens_details = MagicMock()
        mock_response.usage.completion_tokens_details.reasoning_tokens = 2046
        mock_client.chat.completions.create.return_value = mock_response

        with patch.object(GroqProvider, '_get_client', return_value=mock_client):
            provider = GroqProvider(api_key="test-key", model="openai/gpt-oss-20b")
            request = LLMRequest(prompt="What are essential elements of a valid contract?", temperature=0.0, max_tokens=2048)
            response = provider.generate(request)

            assert response.success is True
            # Content should be extracted from reasoning field
            assert "Essential elements" in response.content
            assert "Indian Contract Act" in response.content
            assert response.tokens_used == 2179
            # Verify reasoning_tokens captured in metadata
            assert "reasoning_tokens" in response.metadata
            assert response.metadata["reasoning_tokens"] == 2046
            assert response.metadata["prompt_tokens"] == 131
            assert response.metadata["completion_tokens"] == 2048
            assert response.metadata["finish_reason"] == "length"

    def test_provider_name_and_model(self):
        """Test provider name and model getters."""
        with patch.object(GroqProvider, '_get_client', return_value=MagicMock()):
            provider = GroqProvider(api_key="test-key", model="llama-3.1-8b-instant")
            assert provider.get_provider_name() == "groq"
            assert provider.get_model_name() == "llama-3.1-8b-instant"


class TestGroqProviderFactory:
    """Test factory function with Groq provider."""

    def test_create_groq_provider(self):
        """Test creating Groq provider via factory."""
        with patch.object(GroqProvider, '_get_client', return_value=MagicMock()):
            provider = create_llm_provider("groq", api_key="test-key", model="llama-3.1-8b-instant")
            assert isinstance(provider, GroqProvider)
            assert provider.get_provider_name() == "groq"

    def test_invalid_provider_name_raises_error(self):
        """Test that invalid provider name raises ValueError."""
        with pytest.raises(ValueError, match="is not a valid LLMProviderType"):
            create_llm_provider("invalid_provider")


class TestFreeTierValidation:
    """Test free-tier validation logic."""

    def test_free_tier_models_allowlist(self):
        """Test that free-tier models are defined."""
        assert "groq" in FREE_TIER_MODELS
        assert "openai/gpt-oss-20b" in FREE_TIER_MODELS["groq"]
        assert "openai/gpt-oss-120b" in FREE_TIER_MODELS["groq"]
        assert "google/gemma-2-9b-it" in FREE_TIER_MODELS["groq"]


class TestSilentMockFallbackPrevention:
    """Test that MockLLMProvider is NOT returned when real provider is configured."""

    def test_groq_provider_not_mock(self):
        """Test that GroqProvider is returned, not MockLLMProvider."""
        with patch.object(GroqProvider, '_get_client', return_value=MagicMock()):
            provider = create_llm_provider("groq", api_key="test-key")
            from indian_legal_rag.llm import MockLLMProvider
            assert not isinstance(provider, MockLLMProvider)
            assert isinstance(provider, GroqProvider)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])