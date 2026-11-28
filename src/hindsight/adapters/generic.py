"""Provider and tool instrumentation for hand-written workflows."""

from __future__ import annotations

import functools
import inspect
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Optional

from ..providers.base import LLMProvider
from ..recorder.recorder import Recorder, RecordingProvider
from ..replay.boundary import (
    TOOL_CAPTURE,
    TOOL_CAPTURE_VERSION,
    active_boundary,
    capture_error,
    restore_error,
    same_snapshot,
    snapshot,
)


def instrument_provider(recorder: Recorder, provider: LLMProvider) -> RecordingProvider:
    """Wrap a provider so every completion is recorded."""
    return recorder.wrap(provider)


@dataclass
class _ToolCall:
    replayed: bool
    result: Any = None


@contextmanager
def _tool_call(recorder, agent, name, args, kwargs, bound_playback):
    arguments = {"args": list(args), "kwargs": kwargs}
    playback = active_boundary.get() or bound_playback
    if playback is not None:
        recorded = playback.tool(agent, name, arguments)
        capture = recorded.metadata[TOOL_CAPTURE]
        event = recorder.tool(name, snapshot(arguments), snapshot(recorded.output),
                              agent=agent, error=recorded.error)
        event.metadata[TOOL_CAPTURE] = snapshot(capture)
        if recorded.error is not None:
            raise restore_error(capture["error"])
        yield _ToolCall(True, snapshot(recorded.output))
        return

    started_at = time.time()
    first_step = recorder.run.next_step_index()
    capture = {"version": TOOL_CAPTURE_VERSION}
    try:
        arguments = snapshot(arguments)
    except (TypeError, RecursionError) as error:
        capture["unsupported"] = str(error)

    call = _ToolCall(False)
    failure = None
    try:
        yield call
    except Exception as error:
        failure = repr(error)
        try:
            capture["error"] = capture_error(error)
        except (TypeError, RecursionError) as unsupported:
            capture["unsupported"] = str(unsupported)
        raise
    except BaseException:
        # Cancellation and process-control exceptions are recorded as observation only.
        capture["unsupported"] = "tool did not complete normally"
        raise
    finally:
        output = call.result
        try:
            output = snapshot(output)
            if not same_snapshot(arguments, snapshot({"args": list(args), "kwargs": kwargs})):
                capture["unsupported"] = "tool mutated its input arguments"
        except (TypeError, ValueError, RecursionError) as error:
            capture["unsupported"] = str(error)
        if recorder.run.next_step_index() != first_step:
            capture["unsupported"] = "tool execution overlapped other recorded events"
        event = recorder.tool(name, arguments, output, agent=agent, error=failure)
        event.metadata[TOOL_CAPTURE] = capture
        event.metadata["duration_s"] = time.time() - started_at


def traced_tool(recorder: Recorder, agent: str = "system", name: Optional[str] = None):
    """Capture a synchronous or asynchronous tool call for recording and replay."""

    def decorate(fn: Callable) -> Callable:
        tool_name = name or fn.__name__
        playback = active_boundary.get()

        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any):
                with _tool_call(recorder, agent, tool_name, args, kwargs, playback) as call:
                    if not call.replayed:
                        call.result = await fn(*args, **kwargs)
                    return call.result

            return async_wrapper

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any):
            with _tool_call(recorder, agent, tool_name, args, kwargs, playback) as call:
                if not call.replayed:
                    call.result = fn(*args, **kwargs)
                return call.result

        return wrapper

    return decorate
