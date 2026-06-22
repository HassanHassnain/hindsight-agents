"""The determinization layer.

A recorded run pins every model response to a stable ``cache_key``. During replay
we serve responses out of this cache instead of calling the model, which forces
*bit-for-bit determinism even when the underlying provider is stochastic* (real
LLM APIs, sampling temperature > 0, etc.). This is the core mechanism that makes
"time-travel" replay possible, and it is what enables counterfactual root-cause
search (override one cached response and watch the run re-derive).
"""

from __future__ import annotations

from typing import Dict, Optional

from ..providers.base import LLMProvider, LLMResponse, compute_cache_key
from ..schema import EventType, Run


class ResponseCache:
    """Maps ``cache_key -> recorded model output`` (with optional overrides)."""

    def __init__(self, model: str = "mock-llm-v1"):
        self.model = model
        self.responses: Dict[str, str] = {}
        self.overrides: Dict[str, str] = {}

    @classmethod
    def from_run(cls, run: Run) -> "ResponseCache":
        model = "mock-llm-v1"
        cache = cls(model=model)
        for ev in run.ordered():
            if ev.type == EventType.LLM_CALL and ev.cache_key is not None:
                cache.responses[ev.cache_key] = ev.output
                if ev.metadata.get("model"):
                    cache.model = ev.metadata["model"]
        return cache

    def set_override(self, cache_key: str, text: str) -> None:
        self.overrides[cache_key] = text

    def clear_overrides(self) -> None:
        self.overrides = {}


class CachedProvider(LLMProvider):
    """Serves responses from a :class:`ResponseCache`; this guarantees determinism.

    On a cache *miss* (a request never seen during recording — e.g. a branch newly
    taken after a counterfactual edit) it optionally falls back to a live provider
    so the run can continue and re-derive the rest of the trajectory.
    """

    name = "cached"

    def __init__(self, cache: ResponseCache, fallback: Optional[LLMProvider] = None):
        self.cache = cache
        self.fallback = fallback
        self.hits = 0
        self.misses = 0
        self.overridden = 0

    def complete(self, prompt: str, *, system=None, temperature=0.0, max_tokens=512,
                 seed=None, stop=None, tags=None, **kwargs) -> LLMResponse:
        key = compute_cache_key(
            model=self.cache.model, prompt=prompt, system=system,
            temperature=temperature, seed=seed, stop=stop, tags=tags,
        )
        if key in self.cache.overrides:
            self.overridden += 1
            text = self.cache.overrides[key]
            return LLMResponse(text=text, model=self.cache.model, cache_key=key,
                               raw={"backend": "cached", "source": "override"})
        if key in self.cache.responses:
            self.hits += 1
            text = self.cache.responses[key]
            return LLMResponse(text=text, model=self.cache.model, cache_key=key,
                               raw={"backend": "cached", "source": "hit"})
        self.misses += 1
        if self.fallback is not None:
            resp = self.fallback.complete(
                prompt, system=system, temperature=temperature, max_tokens=max_tokens,
                seed=seed, stop=stop, tags=tags, **kwargs,
            )
            self.cache.responses[key] = resp.text  # memoize for subsequent calls
            return resp
        # Deterministic empty response keeps replay total even with no fallback.
        return LLMResponse(text="", model=self.cache.model, cache_key=key,
                           raw={"backend": "cached", "source": "miss"})
