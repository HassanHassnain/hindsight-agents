"""Ordered model and tool evidence for replay without instrumented side effects."""

from __future__ import annotations

import json
import math
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, Iterator, NoReturn, Optional

from ..schema import Event, EventType, Run

TOOL_CAPTURE = "tool_replay"
TOOL_CAPTURE_VERSION = 1
_ERRORS = {
    cls.__name__: cls for cls in (KeyError, LookupError, RuntimeError, TimeoutError,
                                  TypeError, ValueError)
}


def snapshot(value: Any) -> Any:
    """Copy a JSON-native value without coercions that would change its behavior."""
    kind = type(value)
    if value is None or kind in (str, int, bool):
        return value
    if kind is float and math.isfinite(value):
        return value
    if kind is list:
        return [snapshot(item) for item in value]
    if kind is dict and all(type(key) is str for key in value):
        return {key: snapshot(item) for key, item in value.items()}
    raise TypeError(f"Unsupported tool value type: {kind.__name__}")


def same_snapshot(left: Any, right: Any) -> bool:
    # Argument order is observable by tools that accept **kwargs.
    return json.dumps(left, ensure_ascii=True) == json.dumps(right, ensure_ascii=True)


def capture_error(error: Exception) -> Dict[str, Any]:
    name = type(error).__name__
    if _ERRORS.get(name) is not type(error) or vars(error):
        raise TypeError(f"Unsupported tool exception type: {name}")
    evidence = {"type": name, "args": snapshot(list(error.args))}
    restored = restore_error(evidence)
    # Reconstruction arguments can include fields such as an OSError filename.
    if restored.__reduce__()[:2] != error.__reduce__()[:2]:
        raise TypeError(f"Cannot restore tool exception: {name}")
    return evidence


def restore_error(evidence: Dict[str, Any]) -> Exception:
    return _ERRORS[evidence["type"]](*snapshot(evidence["args"]))


class ReplayBoundaryError(RuntimeError):
    """The first unavailable or divergent model or tool boundary."""

    def __init__(self, kind: str, expected: Optional[Event], actual: str):
        self.kind = kind
        self.recorded_step = expected.step_index if expected else None
        self.expected = f"{expected.type.value} {expected.agent}/{expected.name}" if expected else None
        self.actual = actual
        location = f"at recorded step {self.recorded_step}" if expected else "after recorded I/O"
        super().__init__(f"{kind} {location}. Expected {self.expected or 'end of trace'}. "
                         f"Observed {actual}.")

    def summary(self) -> Dict[str, Any]:
        return {"kind": self.kind, "recorded_step": self.recorded_step,
                "expected": self.expected, "actual": self.actual}


active_boundary: ContextVar[Optional[RecordedBoundary]] = ContextVar(
    "hindsight_recorded_boundary", default=None,
)


class RecordedBoundary:
    def __init__(self, run: Run):
        self.events = [event for event in run.ordered()
                       if event.type in (EventType.LLM_CALL, EventType.TOOL_CALL)]
        self.cursor = 0
        self.tool_hits = 0
        self.failure: Optional[ReplayBoundaryError] = None
        for event in self.events:
            if event.type == EventType.LLM_CALL:
                if event.error is not None or not (event.metadata.get("request_key") or event.cache_key):
                    self.fail("unsupported_model", event, "missing successful model recording")
            else:
                self._validate_tool(event)

    def _validate_tool(self, event: Event) -> None:
        capture = event.metadata.get(TOOL_CAPTURE)
        if not isinstance(capture, dict) or capture.get("version") != TOOL_CAPTURE_VERSION:
            self.fail("unsupported_tool", event, "missing replayable tool recording")
        if "unsupported" in capture:
            self.fail("unsupported_tool", event, capture["unsupported"])
        try:
            arguments = snapshot(event.inputs["args"])
            if (set(arguments) != {"args", "kwargs"} or type(arguments["args"]) is not list
                    or type(arguments["kwargs"]) is not dict):
                raise TypeError("invalid argument shape")
            snapshot(event.output)
            error = capture.get("error")
            if error is not None and (type(error["args"]) is not list
                                      or repr(restore_error(error)) != event.error):
                raise TypeError("invalid exception evidence")
            if (error is None) != (event.error is None):
                raise TypeError("missing exception evidence")
        except (KeyError, TypeError, ValueError, RecursionError):
            self.fail("invalid_tool_recording", event, "invalid tool input, output, or error data")

    @contextmanager
    def activate(self) -> Iterator[None]:
        token = active_boundary.set(self)
        try:
            yield
        finally:
            active_boundary.reset(token)

    def fail(self, kind: str, expected: Optional[Event], actual: str) -> NoReturn:
        if self.failure is None:
            self.failure = ReplayBoundaryError(kind, expected, actual)
        raise self.failure

    def _next(self) -> Optional[Event]:
        if self.failure is not None:
            raise self.failure
        return self.events[self.cursor] if self.cursor < len(self.events) else None

    def model(self, event: Optional[Event]) -> None:
        expected = self._next()
        if expected is None or expected.type != EventType.LLM_CALL or event is not expected:
            self.fail("model_request_mismatch", expected, "different model request or occurrence")
        self.cursor += 1

    def tool(self, agent: str, name: str, arguments: Dict[str, Any]) -> Event:
        expected = self._next()
        actual = f"tool_call {agent}/{name}"
        if (expected is None or expected.type != EventType.TOOL_CALL
                or (expected.agent, expected.name) != (agent, name)):
            self.fail("tool_call_mismatch", expected, actual)
        try:
            matches = same_snapshot(expected.inputs["args"], snapshot(arguments))
        except (TypeError, ValueError, RecursionError):
            matches = False
        if not matches:
            self.fail("tool_arguments_mismatch", expected, f"{actual} with different arguments")
        self.cursor += 1
        self.tool_hits += 1
        return expected

    def finish(self) -> None:
        expected = self._next()
        if expected is not None:
            self.fail("missing_call", expected, "end of workflow")
