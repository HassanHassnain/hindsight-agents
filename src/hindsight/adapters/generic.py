"""Generic instrumentation helpers for hand-written agents.

The recorder is already framework-agnostic; these are thin conveniences for the
common cases (wrap a provider, auto-trace a tool function).
"""

from __future__ import annotations

import functools
import time
from typing import Any, Callable

from ..providers.base import LLMProvider
from ..recorder.recorder import Recorder, RecordingProvider


def instrument_provider(recorder: Recorder, provider: LLMProvider) -> RecordingProvider:
    """Wrap a provider so every completion is recorded."""
    return recorder.wrap(provider)


def traced_tool(recorder: Recorder, agent: str = "system", name: str = None):
    """Decorator: record each call to a tool function as a TOOL_CALL event."""
    def deco(fn: Callable) -> Callable:
        tool_name = name or fn.__name__

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any):
            t0 = time.time()
            err = None
            result = None
            try:
                result = fn(*args, **kwargs)
                return result
            except Exception as e:  # pragma: no cover - passthrough
                err = repr(e)
                raise
            finally:
                ev = recorder.tool(
                    tool_name, {"args": args, "kwargs": kwargs}, result,
                    agent=agent, error=err,
                )
                ev.metadata["duration_s"] = time.time() - t0
        return wrapper
    return deco
