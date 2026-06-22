"""Deterministic mock LLM backend.

This is the default provider. It never makes a network call and is fully
deterministic given its inputs, which gives us three things for free:

1. **Zero API cost** — the whole corpus/eval/demo runs offline.
2. **Reproducibility** — identical inputs always yield identical traces.
3. **A determinization layer** — replay can verify byte-for-byte equality.

The mock can be driven by a ``policy`` callable so that "agent reasoning" is
implemented as a deterministic function of the prompt/role. The demo multi-agent
app (``hindsight.corpus.agents``) installs such a policy; with a real backend the
same prompts drive a real model instead.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from .base import LLMProvider, LLMResponse, compute_cache_key


@dataclass
class MockRequest:
    """Structured view of a request handed to a mock policy."""

    prompt: str
    system: Optional[str]
    tags: Dict[str, Any]
    seed: Optional[int]
    temperature: float


Policy = Callable[[MockRequest], Optional[str]]

_VOCAB = (
    "analysis plan step result value summary context answer evidence source "
    "estimate compute verify draft review final note check data tool query"
).split()


def _stub_text(cache_key: str, n_words: int = 12) -> str:
    """Deterministic, prompt-conditioned filler text (looks plausible in traces)."""
    h = hashlib.sha256(cache_key.encode("utf-8")).digest()
    words = [_VOCAB[b % len(_VOCAB)] for b in h[:n_words]]
    return "[mock] " + " ".join(words)


class MockLLM(LLMProvider):
    """A deterministic, offline language-model stand-in."""

    name = "mock"

    def __init__(self, policy: Optional[Policy] = None, model: str = "mock-llm-v1"):
        self.policy = policy
        self.model = model

    def set_policy(self, policy: Optional[Policy]) -> None:
        self.policy = policy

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
        tags = tags or {}
        cache_key = compute_cache_key(
            model=self.model,
            prompt=prompt,
            system=system,
            temperature=temperature,
            seed=seed,
            stop=stop,
            tags=tags,
        )

        text: Optional[str] = None
        if self.policy is not None:
            text = self.policy(
                MockRequest(
                    prompt=prompt,
                    system=system,
                    tags=tags,
                    seed=seed,
                    temperature=temperature,
                )
            )
        if text is None:
            text = _stub_text(cache_key)

        return LLMResponse(
            text=text,
            model=self.model,
            finish_reason="stop",
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(text.split()),
            cache_key=cache_key,
            raw={"backend": "mock", "tags": tags},
        )
