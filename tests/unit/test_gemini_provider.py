#!/usr/bin/env python
"""
Offline unit tests for GeminiProvider.

These tests use mocked HTTP responses and do NOT call external APIs.
"""

import sys
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock, PropertyMock

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from indian_legal_rag.llm import (
    GeminiProvider,
    LLMRequest,
    LLMResponse,
    ConfigurationError,
    FREE_TIER_MODELS,
    create_llm_provider,
    get_default_provider,
)
from indian_legal_rag.config import Settings


class TestGeminiProvider:
    """Test GeminiProvider class."""

    def test_missing_api_key_raises_value_error(self):
        """Test that missing API key raises ValueError."""
        with patch.dict('os.environ', {}, clear=True):
            with pytest.raises(ValueError, match="Gemini API key not provided"):
                GeminiProvider(api_key=None)

    def test_invalid_api_key_returns_error_response(self):
        """Test that invalid API key returns error response."""
        mock_client = MagicMock()
        mock_client.generate_content.side_effect = Exception("Invalid API key")

        with patch.object(GeminiProvider, '_get_client', return_value=mock_client):
            provider = GeminiProvider(api_key="invalid-key")
            request = LLMRequest(prompt="Test", temperature=0.0, max_tokens=100)
            response = provider.generate(request)

            assert response.success is False
            assert "Invalid API key" in response.error
            assert response.provider == "gemini"

    def test_quota_exhausted_returns_error_no_retry(self):
        """Test that quota exhausted returns error and doesn't retry."""
        mock_client = MagicMock()
        mock_client.generate_content.side_effect = Exception("429 Quota exceeded")

        with patch.object(GeminiProvider, '_get_client', return_value=mock_client):
            provider = GeminiProvider(api_key="test-key")
            request = LLMRequest(prompt="Test", temperature=0.0, max_tokens=100)
            response = provider.generate(request)

            assert response.success is False
            assert "Quota/billing error" in response.error
            # Verify generate_content was only called once (no retry)
            assert mock_client.generate_content.call_count == 1

    def test_billing_required_returns_error_no_retry(self):
        """Test that billing required returns error and doesn't retry."""
        mock_client = MagicMock()
        mock_client.generate_content.side_effect = Exception("402 Payment required - billing account needed")

        with patch.object(GeminiProvider, '_get_client', return_value=mock_client):
            provider = GeminiProvider(api_key="test-key")
            request = LLMRequest(prompt="Test", temperature=0.0, max_tokens=100)
            response = provider.generate(request)

            assert response.success is False
            assert "Quota/billing error" in response.error

    def test_model_not_available_returns_error(self):
        """Test that model not available returns error."""
        mock_client = MagicMock()
        mock_client.generate_content.side_effect = Exception("404 Model not found")

        with patch.object(GeminiProvider, '_get_client', return_value=mock_client):
            provider = GeminiProvider(api_key="test-key")
            request = LLMRequest(prompt="Test", temperature=0.0, max_tokens=100)
            response = provider.generate(request)

            assert response.success is False

    def test_timeout_returns_error(self):
        """Test that timeout returns error."""
        mock_client = MagicMock()
        mock_client.generate_content.side_effect = TimeoutError("Request timed out")

        with patch.object(GeminiProvider, '_get_client', return_value=mock_client):
            provider = GeminiProvider(api_key="test-key")
            request = LLMRequest(prompt="Test", temperature=0.0, max_tokens=100)
            response = provider.generate(request)

            assert response.success is False

    def test_valid_response_returns_success(self):
        """Test that valid response returns success."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.text = "Test response"
        mock_response.usage_metadata = MagicMock()
        mock_response.usage_metadata.total_token_count = 50
        mock_response.candidates = [MagicMock()]
        mock_response.candidates[0].finish_reason = "STOP"
        mock_response.candidates[0].safety_ratings = []
        mock_client.generate_content.return_value = mock_response

        with patch.object(GeminiProvider, '_get_client', return_value=mock_client):
            provider = GeminiProvider(api_key="test-key", model="gemini-1.5-flash")
            request = LLMRequest(prompt="Test", temperature=0.0, max_tokens=100)
            response = provider.generate(request)

            assert response.success is True
            assert response.content == "Test response"
            assert response.tokens_used == 50
            assert response.provider == "gemini"
            assert response.model == "gemini-1.5-flash"

    def test_provider_name_and_model(self):
        """Test provider name and model getters."""
        with patch.object(GeminiProvider, '_get_client', return_value=MagicMock()):
            provider = GeminiProvider(api_key="test-key", model="gemini-1.5-flash")
            assert provider.get_provider_name() == "gemini"
            assert provider.get_model_name() == "gemini-1.5-flash"


class TestGeminiProviderFactory:
    """Test factory function with Gemini provider."""

    def test_create_gemini_provider(self):
        """Test creating Gemini provider via factory."""
        with patch.object(GeminiProvider, '_get_client', return_value=MagicMock()):
            provider = create_llm_provider("gemini", api_key="test-key", model="gemini-1.5-flash")
            assert isinstance(provider, GeminiProvider)
            assert provider.get_provider_name() == "gemini"

    def test_invalid_provider_name_raises_error(self):
        """Test that invalid provider name raises ValueError."""
        with pytest.raises(ValueError, match="is not a valid LLMProviderType"):
            create_llm_provider("invalid_provider")


class TestFreeTierValidation:
    """Test free-tier validation logic."""

    def test_free_tier_models_allowlist(self):
        """Test that free-tier models are defined."""
        assert "gemini" in FREE_TIER_MODELS
        assert "gemini-2.5-flash" in FREE_TIER_MODELS["gemini"]
        assert "gemini-2.5-flash-lite" in FREE_TIER_MODELS["gemini"]

    def test_free_tier_only_requires_explicit_provider(self):
        """Test that free_tier_only=True requires explicit_provider."""
        # This test would require mocking settings - skipping for now
        # as it requires more complex config mocking
        pass


class TestSilentMockFallbackPrevention:
    """Test that MockLLMProvider is NOT returned when real provider is configured."""

    def test_gemini_provider_not_mock(self):
        """Test that GeminiProvider is returned, not MockLLMProvider."""
        with patch.object(GeminiProvider, '_get_client', return_value=MagicMock()):
            provider = create_llm_provider("gemini", api_key="test-key")
            from indian_legal_rag.llm import MockLLMProvider
            assert not isinstance(provider, MockLLMProvider)
            assert isinstance(provider, GeminiProvider)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])