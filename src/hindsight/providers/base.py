"""LLM provider abstraction.

Every backend (mock, Anthropic, OpenAI, local open-weights) implements the same
small interface so agents, the LLM-judge baselines, and the replay layer are all
provider-agnostic. The default backend is the deterministic :class:`MockLLM`,
which makes the entire pipeline run offline with zero API cost.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# Tag keys that carry per-run bookkeeping (not semantic inputs) and must be kept
# out of the cache key so replay reproduces identical keys.
_VOLATILE_TAG_KEYS = {"consumes"}


def stable_tags(tags: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return {key: value for key, value in (tags or {}).items() if key not in _VOLATILE_TAG_KEYS}


@dataclass
class LLMResponse:
    """A single model completion plus bookkeeping for tracing and replay."""

    text: str
    model: str = "mock"
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_key: Optional[str] = None
    raw: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def compute_cache_key(
    *,
    model: str,
    prompt: str,
    system: Optional[str],
    temperature: float,
    seed: Optional[int],
    stop: Optional[List[str]],
    tags: Optional[Dict[str, Any]],
    max_tokens: Optional[int] = None,
    options: Optional[Dict[str, Any]] = None,
) -> str:
    """Stable key identifying a request. Equal requests -> equal key.

    This is the foundation of the determinization layer: during replay we look up
    a recorded response by this key instead of calling the model again.

    Volatile routing metadata that does not affect the model's output (notably
    ``consumes`` — the ids of upstream events, which are regenerated every run) is
    excluded so that an identical request reproduces an identical key on replay.
    """
    request = {
        "model": model,
        "prompt": prompt,
        "system": system,
        "temperature": round(float(temperature), 4),
        "seed": seed if temperature > 0 else None,
        "stop": stop,
        "tags": stable_tags(tags),
    }
    # Keep the original provider keys readable. The recorder supplies max_tokens
    # to fingerprint the complete request independently of the backend.
    if max_tokens is not None:
        request.update(temperature=float(temperature), seed=seed,
                       max_tokens=max_tokens, options=options or {})
    payload = json.dumps(request, sort_keys=True, default=str)
    return "llm_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


class LLMProvider(ABC):
    """Abstract base class for all LLM backends."""

    name: str = "base"

    @abstractmethod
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
        """Return a completion for ``prompt``.

        ``tags`` is provider-ignored metadata (role, task id, ...) that callers
        can use to route behaviour; the mock backend uses it to implement
        scenario logic deterministically.
        """
        raise NotImplementedError

    def chat(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> LLMResponse:
        """Convenience: flatten a chat transcript into a single prompt.

        Subclasses backed by real chat APIs should override this.
        """
        system = None
        parts: List[str] = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if role == "system":
                system = content
            else:
                parts.append(f"{role.upper()}: {content}")
        prompt = "\n".join(parts)
        return self.complete(prompt, system=system, **kwargs)
