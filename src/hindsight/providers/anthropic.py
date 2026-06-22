"""Anthropic (Claude) backend. Optional — requires ``pip install anthropic``.

Never imported at package load time; the dependency is only needed if you
explicitly select this provider.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from .base import LLMProvider, LLMResponse, compute_cache_key


class AnthropicLLM(LLMProvider):
    name = "anthropic"

    def __init__(self, model: str = "claude-sonnet-4-6", api_key: Optional[str] = None):
        try:
            import anthropic  # noqa: F401
        except ImportError as e:  # pragma: no cover - optional dep
            raise ImportError(
                "The Anthropic backend needs the 'anthropic' package. "
                "Install with: pip install 'hindsight-agents[anthropic]'"
            ) from e
        import anthropic

        self.model = model
        self._client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))

    def complete(
        self,
        prompt: str,
        *,
        system: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        seed: Optional[int] = None,
        stop: Optional[List[str]] = None,
        tags: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        cache_key = compute_cache_key(
            model=self.model, prompt=prompt, system=system,
            temperature=temperature, seed=seed, stop=stop, tags=tags,
        )
        msg = self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system or "",
            messages=[{"role": "user", "content": prompt}],
            stop_sequences=stop or [],
        )
        text = "".join(block.text for block in msg.content if getattr(block, "type", "") == "text")
        return LLMResponse(
            text=text,
            model=self.model,
            finish_reason=getattr(msg, "stop_reason", "stop") or "stop",
            prompt_tokens=getattr(msg.usage, "input_tokens", 0),
            completion_tokens=getattr(msg.usage, "output_tokens", 0),
            cache_key=cache_key,
            raw={"backend": "anthropic"},
        )
