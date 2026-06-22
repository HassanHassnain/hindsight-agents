"""OpenAI backend. Optional — requires ``pip install openai``."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from .base import LLMProvider, LLMResponse, compute_cache_key


class OpenAILLM(LLMProvider):
    name = "openai"

    def __init__(self, model: str = "gpt-4o-mini", api_key: Optional[str] = None):
        try:
            import openai  # noqa: F401
        except ImportError as e:  # pragma: no cover - optional dep
            raise ImportError(
                "The OpenAI backend needs the 'openai' package. "
                "Install with: pip install 'hindsight-agents[openai]'"
            ) from e
        import openai

        self.model = model
        self._client = openai.OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))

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
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
            stop=stop,
        )
        choice = resp.choices[0]
        usage = getattr(resp, "usage", None)
        return LLMResponse(
            text=choice.message.content or "",
            model=self.model,
            finish_reason=choice.finish_reason or "stop",
            prompt_tokens=getattr(usage, "prompt_tokens", 0) if usage else 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) if usage else 0,
            cache_key=cache_key,
            raw={"backend": "openai"},
        )
