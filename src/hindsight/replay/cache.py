"""Play back recorded model responses in occurrence order for each request."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional

from ..providers.base import LLMProvider, LLMResponse, compute_cache_key
from ..schema import Event, EventType, Run
from .boundary import RecordedBoundary


class ResponseCache:
    """Recorded response sequences and optional request-wide overrides.

    Each provider gets its own playback cursor, so two replays can use the same
    cache independently. The public responses mapping also supports manually
    seeded caches.
    """

    def __init__(self, model: str = "mock-llm-v1"):
        self.model = model
        self.responses: Dict[str, str] = {}
        self.overrides: Dict[str, str] = {}
        self._recorded: Dict[str, List[Event]] = defaultdict(list)
        self._recorded_provider_keys: set = set()
        self._legacy_models: set = set()

    @classmethod
    def from_run(cls, run: Run) -> "ResponseCache":
        cache = cls()
        for event in run.ordered():
            if event.type != EventType.LLM_CALL:
                continue
            request_key = event.metadata.get("request_key")
            model = event.metadata.get("model")
            if model:
                cache.model = model
            if event.cache_key:
                cache.responses[event.cache_key] = event.output
                cache._recorded_provider_keys.add(event.cache_key)
            if request_key:
                cache._recorded[request_key].append(event)
            elif event.cache_key:
                cache._recorded[event.cache_key].append(event)
                cache._legacy_models.add(cache.model)
        return cache

    def set_override(self, cache_key: str, text: str) -> None:
        self.overrides[cache_key] = text

    def clear_overrides(self) -> None:
        self.overrides.clear()


class CachedProvider(LLMProvider):
    """Use recorded completions, optionally delegating unmatched requests."""

    name = "cached"

    def __init__(
        self, cache: ResponseCache, fallback: Optional[LLMProvider] = None, *,
        boundary: Optional[RecordedBoundary] = None,
    ):
        self.cache = cache
        self.fallback = fallback
        self._boundary = boundary
        self.hits = 0
        self.misses = 0
        self.overridden = 0
        self._positions: Dict[str, int] = defaultdict(int)
        self._fallback_responses: Dict[str, LLMResponse] = {}

    def _next_recording(self, keys: List[str]) -> Optional[Event]:
        candidates = []
        for key in keys:
            entries = self.cache._recorded.get(key, [])
            position = self._positions[key]
            if position < len(entries):
                candidates.append((key, entries[position]))
        if not candidates:
            return None
        key, event = min(candidates, key=lambda pair: pair[1].step_index)
        self._positions[key] += 1
        return event

    def complete(self, prompt: str, *, system=None, temperature=0.0, max_tokens=512,
                 seed=None, stop=None, tags=None, **kwargs) -> LLMResponse:
        request = dict(prompt=prompt, system=system, temperature=temperature,
                       seed=seed, stop=stop, tags=tags)
        request_key = compute_cache_key(model="", **request, max_tokens=max_tokens, options=kwargs)
        models = sorted(self.cache._legacy_models | {self.cache.model})
        provider_keys = [compute_cache_key(model=model, **request) for model in models]
        event = self._next_recording([request_key, *provider_keys])
        if self._boundary is not None:
            self._boundary.model(event)
        keys = [request_key, *provider_keys]
        if event is not None and event.cache_key:
            keys.insert(1, event.cache_key)
        for key in keys:
            if key in self.cache.overrides:
                self.overridden += 1
                model = event.metadata.get("model", self.cache.model) if event else self.cache.model
                return LLMResponse(text=self.cache.overrides[key], model=model, cache_key=key,
                                   raw={"backend": "cached", "source": "override"})

        if event is not None:
            self.hits += 1
            metadata = event.metadata
            return LLMResponse(
                text=event.output, model=metadata.get("model", self.cache.model),
                cache_key=event.cache_key, finish_reason=metadata.get("finish_reason", "stop"),
                prompt_tokens=metadata.get("prompt_tokens", 0),
                completion_tokens=metadata.get("completion_tokens", 0),
                raw={"backend": "cached", "source": "hit"},
            )
        for key in keys:
            if key in self.cache.responses and key not in self.cache._recorded_provider_keys:
                self.hits += 1
                return LLMResponse(text=self.cache.responses[key], model=self.cache.model,
                                   cache_key=key, raw={"backend": "cached", "source": "hit"})

        self.misses += 1
        if self.fallback is not None:
            if request_key not in self._fallback_responses:
                self._fallback_responses[request_key] = self.fallback.complete(
                    **request, max_tokens=max_tokens, **kwargs,
                )
            return self._fallback_responses[request_key]
        return LLMResponse(text="", model=self.cache.model, cache_key=provider_keys[0],
                           raw={"backend": "cached", "source": "miss"})
