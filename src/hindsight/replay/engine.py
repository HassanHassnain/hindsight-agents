"""Replay recorded model calls and compare the resulting execution trace."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from itertools import zip_longest
from typing import Any, Callable, Dict, List, Optional

from ..providers.base import LLMProvider, stable_tags
from ..schema import Event, EventType, Run
from .boundary import RecordedBoundary, ReplayBoundaryError
from .cache import CachedProvider, ResponseCache

ReplayRunner = Callable[[Run, LLMProvider], Run]


@dataclass
class ReplayDifference:
    """A differing event pair or an event present on just one side."""

    recorded_step: Optional[int]
    replayed_step: Optional[int]
    fields: List[str]


@dataclass
class ReplayResult:
    """Replay evidence, including model agreement and semantic trace differences."""

    replayed_run: Run
    n_llm_calls: int
    matches: int
    hits: Optional[int]
    misses: Optional[int]
    outcome_match: bool
    mismatched_steps: List[int] = field(default_factory=list)
    n_replayed_llm_calls: Optional[int] = None
    final_output_match: bool = True
    expected_output_match: bool = True
    event_differences: List[ReplayDifference] = field(default_factory=list)
    recorded_tool_hits: Optional[int] = None

    @property
    def determinism(self) -> float:
        """Fraction of model calls with matching output, including extra calls."""
        count = max(self.n_llm_calls, self.n_replayed_llm_calls or 0)
        return self.matches / count if count else 1.0

    @property
    def trace_match(self) -> bool:
        return (self.outcome_match and self.final_output_match and self.expected_output_match
                and not self.event_differences)

    @property
    def is_deterministic(self) -> bool:
        if self.hits is None:
            return self.trace_match
        return (self.trace_match and self.determinism == 1.0
                and self.hits == self.n_llm_calls and self.misses == 0)

    def summary(self) -> Dict[str, Any]:
        return {
            "deterministic": self.is_deterministic,
            "determinism": self.determinism,
            "trace_match": self.trace_match,
            "outcome_match": self.outcome_match,
            "final_output_match": self.final_output_match,
            "expected_output_match": self.expected_output_match,
            "model_calls": self.n_llm_calls,
            "replayed_model_calls": self.n_replayed_llm_calls,
            "cache_hits": self.hits,
            "cache_misses": self.misses,
            "recorded_tool_hits": self.recorded_tool_hits,
            "event_differences": [asdict(difference) for difference in self.event_differences],
        }


def _same(left: Any, right: Any) -> bool:
    # Compare values as represented in the trace format, where tuples become
    # arrays and object key order is immaterial. Preserve JSON scalar types.
    if left is right:
        return True
    before, after = json.dumps(left, default=str), json.dumps(right, default=str)
    if before == after:
        return True
    return json.dumps(json.loads(before), sort_keys=True) == json.dumps(
        json.loads(after), sort_keys=True,
    )


def _event_fields(event: Event, steps: Dict[str, int]) -> Dict[str, Any]:
    inputs = dict(event.inputs or {})
    if event.type == EventType.LLM_CALL and "tags" in inputs:
        inputs["tags"] = stable_tags(inputs["tags"])
    return {
        "step_index": event.step_index,
        "type": event.type,
        "agent": event.agent,
        "name": event.name,
        "inputs": inputs,
        "output": event.output,
        "parent": steps.get(event.parent_id, event.parent_id),
        "consumes": [steps.get(event_id, event_id) for event_id in event.consumes],
        "error": event.error,
        "call_id": event.metadata.get("call_id") or (inputs.get("tags") or {}).get("call_id"),
        "model": event.metadata.get("model"),
        "finish_reason": event.metadata.get("finish_reason"),
    }


def _event_differences(recorded: List[Event], replayed: List[Event]) -> List[ReplayDifference]:
    recorded_steps = {event.id: event.step_index for event in recorded}
    replayed_steps = {event.id: event.step_index for event in replayed}
    differences = []
    for original, current in zip_longest(recorded, replayed):
        if original is None:
            differences.append(ReplayDifference(None, current.step_index, ["extra_event"]))
        elif current is None:
            differences.append(ReplayDifference(original.step_index, None, ["missing_event"]))
        else:
            before = _event_fields(original, recorded_steps)
            after = _event_fields(current, replayed_steps)
            fields = [field for field, value in before.items() if not _same(value, after[field])]
            request_key = original.metadata.get("request_key")
            if request_key and request_key != current.metadata.get("request_key"):
                fields.append("model_request")
            if fields:
                differences.append(ReplayDifference(original.step_index, current.step_index, fields))
    return differences


def replay(
    run: Run,
    fallback: Optional[LLMProvider] = None,
    *,
    runner: Optional[ReplayRunner] = None,
    recorded_tools: bool = False,
) -> ReplayResult:
    """Replay a recorded run using a built-in app or a caller-supplied workflow.

    A custom runner receives the recorded run and the replay provider. It must
    execute the workflow with that provider wrapped in a fresh recorder and
    return the resulting run. Set recorded_tools=True to replay calls made with
    traced_tool from captured evidence, in model/tool order.
    """
    if recorded_tools and fallback is not None:
        raise ValueError("Recorded-tool replay requires recorded model responses")
    if runner is None:
        from ..corpus.agents import rerun_app

        def runner(source, provider):
            return rerun_app(source, provider=provider)

    boundary = RecordedBoundary(run) if recorded_tools else None
    cached = CachedProvider(ResponseCache.from_run(run), fallback=fallback, boundary=boundary)
    if boundary is None:
        replayed = runner(run, cached)
    else:
        with boundary.activate():
            try:
                replayed = runner(run, cached)
            except Exception:
                if boundary.failure is not None:
                    raise boundary.failure from None
                raise
        boundary.finish()
    result = compare_runs(run, replayed, hits=cached.hits, misses=cached.misses)
    if boundary is not None:
        result.recorded_tool_hits = boundary.tool_hits
    return result


def compare_runs(
    run: Run, replayed: Run, *, hits: Optional[int] = None, misses: Optional[int] = None,
) -> ReplayResult:
    """Compare two executions, ignoring generated IDs and timing."""
    original_events, replayed_events = run.ordered(), replayed.ordered()
    original_calls = [event for event in original_events if event.type == EventType.LLM_CALL]
    replayed_calls = [event for event in replayed_events if event.type == EventType.LLM_CALL]
    mismatched = []
    matches = 0
    for original, current in zip_longest(original_calls, replayed_calls):
        if original is not None and current is not None and _same(original.output, current.output):
            matches += 1
        else:
            mismatched.append((original if original is not None else current).step_index)

    return ReplayResult(
        replayed_run=replayed,
        n_llm_calls=len(original_calls),
        n_replayed_llm_calls=len(replayed_calls),
        matches=matches,
        hits=hits,
        misses=misses,
        outcome_match=replayed.outcome == run.outcome,
        final_output_match=_same(run.final_output, replayed.final_output),
        expected_output_match=_same(run.expected_output, replayed.expected_output),
        event_differences=_event_differences(original_events, replayed_events),
        mismatched_steps=mismatched,
    )


def replay_check(
    run: Run, *, runner: Optional[ReplayRunner] = None, recorded_tools: bool = False,
) -> Dict[str, Any]:
    """Return serializable evidence, including workflow execution errors."""
    try:
        return replay(run, runner=runner, recorded_tools=recorded_tools).summary()
    except ReplayBoundaryError as error:
        return {"deterministic": False, "error": str(error), "boundary_error": error.summary()}
    except Exception as error:
        return {"deterministic": False, "error": f"{type(error).__name__}: {error}"}
