"""Framework-agnostic recorder.

Wrap any :class:`LLMProvider` with :meth:`Recorder.wrap` and every model call is
captured as an :class:`Event`. Tool calls, agent steps, and messages are logged
explicitly. The result is a fully structured :class:`Run` that can be persisted,
replayed deterministically, and handed to the attribution engine.

Design goal: instrumentation should be *non-invasive*. An agent author writes
normal code; they just use the wrapped provider and call ``rec.tool(...)`` /
``rec.message(...)`` at integration points.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from ..providers.base import LLMProvider, LLMResponse, compute_cache_key
from ..schema import Event, EventType, GroundTruth, Outcome, Run, new_id


class Recorder:
    """Collects events into a :class:`Run`."""

    def __init__(
        self,
        task: str = "",
        run_id: Optional[str] = None,
        app: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        seed: int = 0,
        **metadata: Any,
    ):
        self.run = Run.create(task=task, run_id=run_id)
        self.run.metadata.update(metadata)
        if app is not None:
            self.run.metadata["app"] = app
        if params is not None:
            self.run.metadata["params"] = params
        self.run.metadata["seed"] = seed

    # -- context-manager sugar --------------------------------------------------
    def __enter__(self) -> "Recorder":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None and self.run.outcome == Outcome.UNKNOWN:
            self.run.outcome = Outcome.ERROR
            self.run.metadata["exception"] = repr(exc)

    # -- low level --------------------------------------------------------------
    def _add(self, event: Event) -> Event:
        event.step_index = self.run.next_step_index()
        return self.run.add_event(event)

    # -- typed logging helpers --------------------------------------------------
    def log_llm(
        self,
        response: LLMResponse,
        *,
        prompt: str,
        system: Optional[str] = None,
        agent: str = "system",
        name: str = "",
        tags: Optional[Dict[str, Any]] = None,
        consumes: Optional[List[str]] = None,
        error: Optional[str] = None,
        start_ts: Optional[float] = None,
        request_key: Optional[str] = None,
    ) -> Event:
        ev = Event(
            id=new_id("llm"),
            run_id=self.run.run_id,
            step_index=-1,
            type=EventType.LLM_CALL,
            agent=agent,
            name=name or "llm",
            inputs={"prompt": prompt, "system": system, "tags": tags or {}},
            output=response.text,
            consumes=consumes or [],
            cache_key=response.cache_key,
            error=error,
            start_ts=start_ts if start_ts is not None else time.time(),
            end_ts=time.time(),
            metadata={
                "model": response.model,
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "finish_reason": response.finish_reason,
            },
        )
        if request_key is not None:
            ev.metadata["request_key"] = request_key
        return self._add(ev)

    def tool(
        self,
        name: str,
        args: Dict[str, Any],
        result: Any,
        *,
        agent: str = "system",
        consumes: Optional[List[str]] = None,
        error: Optional[str] = None,
    ) -> Event:
        ev = Event(
            id=new_id("tool"),
            run_id=self.run.run_id,
            step_index=-1,
            type=EventType.TOOL_CALL,
            agent=agent,
            name=name,
            inputs={"args": args},
            output=result,
            consumes=consumes or [],
            error=error,
        )
        ev.end_ts = ev.start_ts
        return self._add(ev)

    def step(
        self,
        agent: str,
        name: str,
        inputs: Optional[Dict[str, Any]] = None,
        output: Any = None,
        *,
        consumes: Optional[List[str]] = None,
        error: Optional[str] = None,
    ) -> Event:
        ev = Event(
            id=new_id("step"),
            run_id=self.run.run_id,
            step_index=-1,
            type=EventType.AGENT_STEP,
            agent=agent,
            name=name,
            inputs=inputs or {},
            output=output,
            consumes=consumes or [],
            error=error,
        )
        ev.end_ts = ev.start_ts
        return self._add(ev)

    def message(self, sender: str, recipient: str, content: Any, consumes=None) -> Event:
        ev = Event(
            id=new_id("msg"),
            run_id=self.run.run_id,
            step_index=-1,
            type=EventType.MESSAGE,
            agent=sender,
            name=f"{sender}->{recipient}",
            inputs={"recipient": recipient},
            output=content,
            consumes=consumes or [],
        )
        ev.end_ts = ev.start_ts
        return self._add(ev)

    # -- finalize ---------------------------------------------------------------
    def finish(
        self,
        outcome: Outcome,
        final_output: Any = None,
        expected_output: Any = None,
        ground_truth: Optional[GroundTruth] = None,
    ) -> Run:
        self.run.outcome = outcome
        self.run.final_output = final_output
        self.run.expected_output = expected_output
        if ground_truth is not None:
            self.run.ground_truth = ground_truth
        return self.run

    # -- provider wrapping ------------------------------------------------------
    def wrap(self, provider: LLMProvider) -> "RecordingProvider":
        return RecordingProvider(self, provider)


class RecordingProvider(LLMProvider):
    """Provider decorator that records every completion as an LLM event.

    Routing metadata is read from ``tags``: ``tags['agent']`` (responsible agent),
    ``tags['role']`` (human-readable step name), and ``tags['consumes']`` (ids of
    upstream events this call depends on).
    """

    def __init__(self, recorder: Recorder, inner: LLMProvider):
        self.recorder = recorder
        self.inner = inner
        self.name = f"recording:{inner.name}"

    def complete(self, prompt: str, *, system=None, temperature=0.0, max_tokens=512,
                 seed=None, stop=None, tags=None, **kwargs) -> LLMResponse:
        tags = tags or {}
        start = time.time()
        request_key = compute_cache_key(
            model="", prompt=prompt, system=system, temperature=temperature, seed=seed,
            stop=stop, tags=tags, max_tokens=max_tokens, options=kwargs,
        )
        resp = self.inner.complete(
            prompt, system=system, temperature=temperature, max_tokens=max_tokens,
            seed=seed, stop=stop, tags=tags, **kwargs,
        )
        self.recorder.log_llm(
            resp,
            prompt=prompt,
            system=system,
            agent=tags.get("agent", "system"),
            name=tags.get("role", "llm"),
            tags=tags,
            consumes=tags.get("consumes", []),
            start_ts=start,
            request_key=request_key,
        )
        return resp
