"""Local open-weights backend — runs on *your own* GPUs, so it is still free.

This talks to any OpenAI-compatible inference server (vLLM, TGI, llama.cpp,
SGLang, ...). The intended setup for the 3-x-RTX-3090 server is vLLM:

    pip install vllm
    python -m vllm.entrypoints.openai.api_server \
        --model Qwen/Qwen2.5-7B-Instruct \
        --tensor-parallel-size 3 \
        --port 8000

Then point Hindsight at it:

    LocalLLM(model="Qwen/Qwen2.5-7B-Instruct", base_url="http://localhost:8000/v1")

This lets the LLM-judge baselines and live agent runs use a real model with zero
API cost.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .base import LLMProvider, LLMResponse, compute_cache_key


class LocalLLM(LLMProvider):
    name = "local"

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-7B-Instruct",
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
    ):
        try:
            import openai  # noqa: F401
        except ImportError as e:  # pragma: no cover - optional dep
            raise ImportError(
                "The local backend uses the OpenAI-compatible client. "
                "Install with: pip install 'hindsight-agents[openai]' and serve a "
                "model with vLLM/TGI."
            ) from e
        import openai

        self.model = model
        self.base_url = base_url
        self._client = openai.OpenAI(base_url=base_url, api_key=api_key)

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
            raw={"backend": "local", "base_url": self.base_url},
        )
