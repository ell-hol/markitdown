#!/usr/bin/env python3 -m pytest
"""Tests for the LLM provider abstraction."""
import os
import pytest
from unittest.mock import MagicMock, patch
import sys

from markitdown._llm_provider import (
    create_llm_client,
    is_llm_available,
    LLMConfig,
    OPENROUTER_BASE_URL,
    DEFAULT_OPENROUTER_MODEL,
)
from markitdown import MarkItDown


# Check if openai is actually installed
try:
    import openai

    _openai_installed = True
except ImportError:
    _openai_installed = False


class TestLLMConfig:
    """Tests for LLMConfig dataclass."""

    def test_default_values(self):
        """LLMConfig should have None defaults."""
        config = LLMConfig()
        assert config.client is None
        assert config.model is None
        assert config.provider is None

    def test_custom_values(self):
        """LLMConfig should accept custom values."""
        mock_client = MagicMock()
        config = LLMConfig(client=mock_client, model="gpt-4o", provider="openai")
        assert config.client is mock_client
        assert config.model == "gpt-4o"
        assert config.provider == "openai"


class TestIsLLMAvailable:
    """Tests for is_llm_available function."""

    @pytest.mark.skipif(not _openai_installed, reason="openai not installed")
    def test_returns_true_when_openai_installed(self):
        """Should return True when openai is installed."""
        assert is_llm_available() is True

    @pytest.mark.skipif(_openai_installed, reason="openai is installed")
    def test_returns_false_when_openai_not_installed(self):
        """Should return False when openai is not installed."""
        assert is_llm_available() is False


class TestCreateLLMClient:
    """Tests for create_llm_client function."""

    def _clear_env_keys(self):
        """Helper to clear and backup env keys."""
        env_backup = {}
        for key in ["OPENROUTER_API_KEY", "OPENAI_API_KEY"]:
            if key in os.environ:
                env_backup[key] = os.environ.pop(key)
        return env_backup

    def _restore_env_keys(self, env_backup):
        """Helper to restore env keys."""
        for key in ["OPENROUTER_API_KEY", "OPENAI_API_KEY"]:
            if key in os.environ:
                del os.environ[key]
        os.environ.update(env_backup)

    def test_no_llm_configured(self):
        """Should return empty config when nothing is configured."""
        env_backup = self._clear_env_keys()
        try:
            config = create_llm_client()
            assert config.client is None
            assert config.model is None
            assert config.provider is None
        finally:
            self._restore_env_keys(env_backup)

    @pytest.mark.skipif(not _openai_installed, reason="openai not installed")
    def test_openrouter_from_env(self):
        """Should create OpenRouter client from environment variable."""
        env_backup = self._clear_env_keys()
        try:
            os.environ["OPENROUTER_API_KEY"] = "test-openrouter-key"

            config = create_llm_client()

            assert config.client is not None
            assert config.model == DEFAULT_OPENROUTER_MODEL
            assert config.provider == "openrouter"
            # Verify the client was configured with OpenRouter base URL
            assert str(config.client.base_url).rstrip("/") == OPENROUTER_BASE_URL
        finally:
            self._restore_env_keys(env_backup)

    @pytest.mark.skipif(not _openai_installed, reason="openai not installed")
    def test_openrouter_from_kwarg(self):
        """Should create OpenRouter client from kwarg."""
        env_backup = self._clear_env_keys()
        try:
            config = create_llm_client(openrouter_api_key="explicit-key")

            assert config.client is not None
            assert config.provider == "openrouter"
            assert str(config.client.base_url).rstrip("/") == OPENROUTER_BASE_URL
        finally:
            self._restore_env_keys(env_backup)

    @pytest.mark.skipif(not _openai_installed, reason="openai not installed")
    def test_openai_from_env(self):
        """Should create OpenAI client from environment variable."""
        env_backup = self._clear_env_keys()
        try:
            os.environ["OPENAI_API_KEY"] = "test-openai-key"

            config = create_llm_client()

            assert config.client is not None
            assert config.model is None  # No default model for OpenAI
            assert config.provider == "openai"
        finally:
            self._restore_env_keys(env_backup)

    @pytest.mark.skipif(not _openai_installed, reason="openai not installed")
    def test_openai_from_kwarg(self):
        """Should create OpenAI client from kwarg."""
        env_backup = self._clear_env_keys()
        try:
            config = create_llm_client(openai_api_key="explicit-openai-key")

            assert config.client is not None
            assert config.provider == "openai"
        finally:
            self._restore_env_keys(env_backup)

    @pytest.mark.skipif(not _openai_installed, reason="openai not installed")
    def test_priority_openrouter_over_openai(self):
        """OpenRouter should be selected when both are configured."""
        env_backup = self._clear_env_keys()
        try:
            os.environ["OPENROUTER_API_KEY"] = "test-openrouter-key"
            os.environ["OPENAI_API_KEY"] = "test-openai-key"

            config = create_llm_client()

            # Should create client with OpenRouter
            assert config.provider == "openrouter"
            assert str(config.client.base_url).rstrip("/") == OPENROUTER_BASE_URL
        finally:
            self._restore_env_keys(env_backup)

    def test_fallback_to_custom_client(self):
        """Custom client should be used when no API keys are configured."""
        env_backup = self._clear_env_keys()
        try:
            mock_client = MagicMock()
            config = create_llm_client(llm_client=mock_client, llm_model="custom-model")

            assert config.client is mock_client
            assert config.model == "custom-model"
            assert config.provider == "custom"
        finally:
            self._restore_env_keys(env_backup)

    @pytest.mark.skipif(not _openai_installed, reason="openai not installed")
    def test_explicit_key_overrides_env(self):
        """Explicit API key should override environment variable."""
        env_backup = self._clear_env_keys()
        try:
            os.environ["OPENROUTER_API_KEY"] = "env-key"

            config = create_llm_client(openrouter_api_key="explicit-key")

            # Should use the explicit key (we can't easily verify the key value,
            # but we can verify the provider was set correctly)
            assert config.provider == "openrouter"
        finally:
            self._restore_env_keys(env_backup)

    @pytest.mark.skipif(not _openai_installed, reason="openai not installed")
    def test_custom_model_with_openrouter(self):
        """Should use custom model instead of default when provided."""
        env_backup = self._clear_env_keys()
        try:
            config = create_llm_client(
                openrouter_api_key="test-key",
                llm_model="anthropic/claude-3-opus",
            )

            assert config.model == "anthropic/claude-3-opus"
            assert config.provider == "openrouter"
        finally:
            self._restore_env_keys(env_backup)


class TestMarkItDownIntegration:
    """Integration tests for MarkItDown with LLM provider."""

    def _clear_env_keys(self):
        """Helper to clear and backup env keys."""
        env_backup = {}
        for key in ["OPENROUTER_API_KEY", "OPENAI_API_KEY"]:
            if key in os.environ:
                env_backup[key] = os.environ.pop(key)
        return env_backup

    def _restore_env_keys(self, env_backup):
        """Helper to restore env keys."""
        for key in ["OPENROUTER_API_KEY", "OPENAI_API_KEY"]:
            if key in os.environ:
                del os.environ[key]
        os.environ.update(env_backup)

    def test_backward_compatibility_llm_client(self):
        """Existing llm_client parameter should still work."""
        env_backup = self._clear_env_keys()
        try:
            mock_client = MagicMock()
            mock_response = MagicMock()
            mock_response.choices = [
                MagicMock(message=MagicMock(content="Test caption"))
            ]
            mock_client.chat.completions.create.return_value = mock_response

            markitdown = MarkItDown(llm_client=mock_client, llm_model="gpt-4o")

            assert markitdown._llm_client is mock_client
            assert markitdown._llm_model == "gpt-4o"
            assert markitdown._llm_provider == "custom"
        finally:
            self._restore_env_keys(env_backup)

    @pytest.mark.skipif(not _openai_installed, reason="openai not installed")
    def test_openrouter_from_kwarg_integration(self):
        """OpenRouter should be configured when kwarg is provided."""
        env_backup = self._clear_env_keys()
        try:
            markitdown = MarkItDown(
                openrouter_api_key="test-key",
                llm_model="openai/gpt-4o-mini",
            )

            assert markitdown._llm_client is not None
            assert markitdown._llm_model == "openai/gpt-4o-mini"
            assert markitdown._llm_provider == "openrouter"
        finally:
            self._restore_env_keys(env_backup)

    @pytest.mark.skipif(not _openai_installed, reason="openai not installed")
    def test_openai_from_kwarg_integration(self):
        """OpenAI should be configured when kwarg is provided."""
        env_backup = self._clear_env_keys()
        try:
            markitdown = MarkItDown(
                openai_api_key="test-key",
                llm_model="gpt-4o",
            )

            assert markitdown._llm_client is not None
            assert markitdown._llm_model == "gpt-4o"
            assert markitdown._llm_provider == "openai"
        finally:
            self._restore_env_keys(env_backup)

    def test_no_llm_when_not_configured(self):
        """No LLM should be configured when no keys are provided."""
        env_backup = self._clear_env_keys()
        try:
            markitdown = MarkItDown()

            assert markitdown._llm_client is None
            assert markitdown._llm_model is None
            assert markitdown._llm_provider is None
        finally:
            self._restore_env_keys(env_backup)


# Skip live tests without API keys
skip_openrouter = not os.environ.get("OPENROUTER_API_KEY")
skip_openai = not os.environ.get("OPENAI_API_KEY")


@pytest.mark.skipif(
    skip_openrouter or not _openai_installed,
    reason="OPENROUTER_API_KEY not set or openai not installed",
)
def test_markitdown_openrouter_live():
    """Live test with OpenRouter (requires API key)."""
    TEST_FILES_DIR = os.path.join(os.path.dirname(__file__), "test_files")

    # Clear OPENAI_API_KEY to ensure OpenRouter is used
    openai_key_backup = os.environ.pop("OPENAI_API_KEY", None)

    try:
        markitdown = MarkItDown(llm_model="openai/gpt-4o-mini")
        result = markitdown.convert(os.path.join(TEST_FILES_DIR, "test_llm.jpg"))

        # Verify image was captioned (test image has red circle and blue square)
        text_lower = result.text_content.lower()
        assert any(
            word in text_lower for word in ["red", "circle", "blue", "square"]
        ), f"Expected color/shape words in caption, got: {result.text_content[:200]}"
    finally:
        if openai_key_backup:
            os.environ["OPENAI_API_KEY"] = openai_key_backup


if __name__ == "__main__":
    """Runs this file's tests from the command line."""
    pytest.main([__file__, "-v"])
