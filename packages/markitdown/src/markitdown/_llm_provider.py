"""
LLM Provider Abstraction for MarkItDown.

This module provides a unified interface for LLM providers (OpenRouter, OpenAI, and custom clients).
OpenRouter is the preferred default when configured.

Priority order:
1. OpenRouter (if OPENROUTER_API_KEY is set or openrouter_api_key is provided)
2. OpenAI (if OPENAI_API_KEY is set or openai_api_key is provided)
3. Custom llm_client (backward compatible fallback)
"""

import os
from dataclasses import dataclass
from typing import Any, Optional


# Constants
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "openai/gpt-4o"


@dataclass
class LLMConfig:
    """Configuration container for LLM settings."""

    client: Any = None
    model: Optional[str] = None
    provider: Optional[str] = None  # 'openrouter', 'openai', or 'custom'


def is_llm_available() -> bool:
    """Check if the openai library is available."""
    try:
        import openai  # noqa: F401

        return True
    except ImportError:
        return False


def create_llm_client(
    *,
    openrouter_api_key: Optional[str] = None,
    openai_api_key: Optional[str] = None,
    llm_client: Any = None,
    llm_model: Optional[str] = None,
) -> LLMConfig:
    """
    Create an LLM client based on configuration priority.

    Priority order:
    1. OpenRouter (if openrouter_api_key provided or OPENROUTER_API_KEY env var set)
    2. OpenAI (if openai_api_key provided or OPENAI_API_KEY env var set)
    3. Custom llm_client (backward compatible fallback)

    Args:
        openrouter_api_key: OpenRouter API key (or use OPENROUTER_API_KEY env var)
        openai_api_key: OpenAI API key (or use OPENAI_API_KEY env var)
        llm_client: Custom OpenAI-compatible client (backward compatible)
        llm_model: Model name to use

    Returns:
        LLMConfig with the configured client, model, and provider info
    """
    # Check for OpenAI library availability
    try:
        import openai

        _openai_available = True
    except ImportError:
        _openai_available = False

    # Try OpenRouter first (highest priority)
    _openrouter_key = openrouter_api_key or os.environ.get("OPENROUTER_API_KEY")
    if _openrouter_key and _openai_available:
        client = openai.OpenAI(
            base_url=OPENROUTER_BASE_URL,
            api_key=_openrouter_key,
        )
        return LLMConfig(
            client=client,
            model=llm_model or DEFAULT_OPENROUTER_MODEL,
            provider="openrouter",
        )

    # Try OpenAI second
    _openai_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
    if _openai_key and _openai_available:
        client = openai.OpenAI(api_key=_openai_key)
        return LLMConfig(
            client=client,
            model=llm_model,
            provider="openai",
        )

    # Fall back to custom client (backward compatibility)
    if llm_client is not None:
        return LLMConfig(
            client=llm_client,
            model=llm_model,
            provider="custom",
        )

    # No LLM configured
    return LLMConfig(client=None, model=None, provider=None)
