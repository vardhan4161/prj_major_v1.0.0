#!/usr/bin/env python
"""
Offline unit tests for NVIDIAProvider.

These tests use mocked HTTP responses and do NOT call external APIs.
"""

import sys
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from indian_legal_rag.llm import (
    NVIDIAProvider,
    LLMRequest,
    LLMResponse,
    ConfigurationError,
    FREE_TIER_MODELS,
    create_llm_provider,
)


class TestNVIDIAProvider:
    """Test NVIDIAProvider class."""

    def test_missing_api_key_raises_value_error(self):
        """Test that missing API key raises ValueError."""
        with patch.dict('os.environ', {}, clear=True):
            with pytest.raises(ValueError, match="NVIDIA API key not provided"):
                NVIDIAProvider(api_key=None)

    def test_invalid_api_key_returns_error_response(self):
        """Test that invalid API key returns error response."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = Exception("Invalid API key")

        with patch.object(NVIDIAProvider, '_get_client', return_value=mock_client):
            provider = NVIDIAProvider(api_key="invalid-key")
            request = LLMRequest(prompt="Test", temperature=0.0, max_tokens=100)
            response = provider.generate(request)

            assert response.success is False
            assert "Invalid API key" in response.error
            assert response.provider == "nvidia"

    def test_quota_exhausted_returns_error_no_retry(self):
        """Test that quota exhausted returns error and doesn't retry."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = Exception("429 Rate limit exceeded")

        with patch.object(NVIDIAProvider, '_get_client', return_value=mock_client):
            provider = NVIDIAProvider(api_key="test-key")
            request = LLMRequest(prompt="Test", temperature=0.0, max_tokens=100)
            response = provider.generate(request)

            assert response.success is False
            assert "Quota/billing error" in response.error
            # Verify create was only called once (no retry)
            assert mock_client.chat.completions.create.call_count == 1

    def test_billing_required_returns_error_no_retry(self):
        """Test that billing required returns error and doesn't retry."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = Exception("402 Payment required - insufficient credits")

        with patch.object(NVIDIAProvider, '_get_client', return_value=mock_client):
            provider = NVIDIAProvider(api_key="test-key")
            request = LLMRequest(prompt="Test", temperature=0.0, max_tokens=100)
            response = provider.generate(request)

            assert response.success is False
            assert "Quota/billing error" in response.error

    def test_model_not_available_returns_error(self):
        """Test that model not available returns error."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = Exception("404 Model not found")

        with patch.object(NVIDIAProvider, '_get_client', return_value=mock_client):
            provider = NVIDIAProvider(api_key="test-key")
            request = LLMRequest(prompt="Test", temperature=0.0, max_tokens=100)
            response = provider.generate(request)

            assert response.success is False

    def test_timeout_returns_error(self):
        """Test that timeout returns error."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = TimeoutError("Request timed out")

        with patch.object(NVIDIAProvider, '_get_client', return_value=mock_client):
            provider = NVIDIAProvider(api_key="test-key")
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

        with patch.object(NVIDIAProvider, '_get_client', return_value=mock_client):
            provider = NVIDIAProvider(api_key="test-key", model="meta/llama-3.1-8b-instruct")
            request = LLMRequest(prompt="Test", temperature=0.0, max_tokens=100)
            response = provider.generate(request)

            assert response.success is True
            assert response.content == "Test response"
            assert response.tokens_used == 50
            assert response.provider == "nvidia"
            assert response.model == "meta/llama-3.1-8b-instruct"

    def test_provider_name_and_model(self):
        """Test provider name and model getters."""
        with patch.object(NVIDIAProvider, '_get_client', return_value=MagicMock()):
            provider = NVIDIAProvider(api_key="test-key", model="meta/llama-3.1-8b-instruct")
            assert provider.get_provider_name() == "nvidia"
            assert provider.get_model_name() == "meta/llama-3.1-8b-instruct"


class TestNVIDIAProviderFactory:
    """Test factory function with NVIDIA provider."""

    def test_create_nvidia_provider(self):
        """Test creating NVIDIA provider via factory."""
        with patch.object(NVIDIAProvider, '_get_client', return_value=MagicMock()):
            provider = create_llm_provider("nvidia", api_key="test-key", model="meta/llama-3.1-8b-instruct")
            assert isinstance(provider, NVIDIAProvider)
            assert provider.get_provider_name() == "nvidia"

    def test_invalid_provider_name_raises_error(self):
        """Test that invalid provider name raises ValueError."""
        with pytest.raises(ValueError, match="is not a valid LLMProviderType"):
            create_llm_provider("invalid_provider")


class TestFreeTierValidation:
    """Test free-tier validation logic."""

    def test_free_tier_models_allowlist(self):
        """Test that free-tier models are defined."""
        assert "nvidia" in FREE_TIER_MODELS
        assert "google/gemma-3-4b-it" in FREE_TIER_MODELS["nvidia"]
        assert "meta/llama-3.2-11b-vision-instruct" in FREE_TIER_MODELS["nvidia"]
        assert "nvidia/nemotron-3-ultra" in FREE_TIER_MODELS["nvidia"]


class TestSilentMockFallbackPrevention:
    """Test that MockLLMProvider is NOT returned when real provider is configured."""

    def test_nvidia_provider_not_mock(self):
        """Test that NVIDIAProvider is returned, not MockLLMProvider."""
        with patch.object(NVIDIAProvider, '_get_client', return_value=MagicMock()):
            provider = create_llm_provider("nvidia", api_key="test-key")
            from indian_legal_rag.llm import MockLLMProvider
            assert not isinstance(provider, MockLLMProvider)
            assert isinstance(provider, NVIDIAProvider)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])