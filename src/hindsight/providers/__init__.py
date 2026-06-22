"""Provider registry and factory.

``get_provider("mock")`` is the default and needs no dependencies or network.
The other backends are imported lazily so their optional dependencies are only
required when actually selected.
"""

from __future__ import annotations

from typing import Any

from .base import LLMProvider, LLMResponse, compute_cache_key
from .mock import MockLLM, MockRequest

__all__ = [
    "LLMProvider",
    "LLMResponse",
    "compute_cache_key",
    "MockLLM",
    "MockRequest",
    "get_provider",
]


def get_provider(name: str = "mock", **kwargs: Any) -> LLMProvider:
    """Instantiate a provider by name: mock | anthropic | openai | local."""
    name = (name or "mock").lower()
    if name == "mock":
        return MockLLM(**kwargs)
    if name == "anthropic":
        from .anthropic import AnthropicLLM

        return AnthropicLLM(**kwargs)
    if name == "openai":
        from .openai import OpenAILLM

        return OpenAILLM(**kwargs)
    if name == "local":
        from .local import LocalLLM

        return LocalLLM(**kwargs)
    raise ValueError(f"Unknown provider '{name}'. Choose mock|anthropic|openai|local.")
