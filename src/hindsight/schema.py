"""Core trace data model for Hindsight.

This module defines the framework-agnostic, OpenTelemetry-inspired schema used to
record, replay, and attribute failures in multi-agent LLM systems. It is
deliberately dependency-free (standard-library ``dataclasses`` only) so the core
can be imported anywhere with zero install friction.

The unit of analysis is a :class:`Run`: a single end-to-end execution of a
(multi-)agent system on one task. A run is an ordered list of :class:`Event`
objects. Each event captures one LLM call, tool call, agent step, or message,
including its inputs, outputs, the agent responsible, timing, and an optional
``cache_key`` that makes deterministic replay possible.

When a run is a *labeled* failure (as in our seeded-bug corpus or external
benchmarks such as Who&When), it also carries a :class:`GroundTruth` record
identifying the culprit agent and the *decisive error step* — defined, following
Zhang et al. (Who&When, ICML 2025), as "the earliest mistake whose correction
would change failure into success." That definition is exactly what Hindsight's
counterfactual root-cause search operationalizes.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional, Iterable


def new_id(prefix: str = "ev") -> str:
    """Short, unique, human-readable id."""
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


class EventType(str, Enum):
    """Kinds of events that can appear in a trace."""

    LLM_CALL = "llm_call"      # a call to a language model
    TOOL_CALL = "tool_call"    # a call to an external tool / function
    AGENT_STEP = "agent_step"  # a logical step taken by a named agent
    MESSAGE = "message"        # a message passed between agents
    RETRIEVE = "retrieve"      # a retrieval / memory lookup
    SYSTEM = "system"          # framework/orchestrator bookkeeping
    FINAL = "final"            # the final answer / terminal output


class Outcome(str, Enum):
    """Terminal outcome of a run."""

    SUCCESS = "success"
    FAILURE = "failure"   # ran to completion but produced the wrong result
    ERROR = "error"       # crashed / raised before completion
    UNKNOWN = "unknown"


@dataclass
class Event:
    """A single recorded step in an execution trace (an OTel-style span).

    Attributes
    ----------
    id:           Unique event id.
    run_id:       Id of the run this event belongs to.
    step_index:   Monotonic 0-based position of the event within the run.
    type:         The :class:`EventType`.
    agent:        Name of the agent responsible for this event (e.g. "researcher").
    name:         Short label (e.g. the tool name or step name).
    inputs:       Structured inputs (prompt, args, messages, ...).
    output:       Structured output (completion, tool result, ...).
    parent_id:    Id of the enclosing event (call hierarchy), if any.
    consumes:     Ids of earlier events whose outputs feed this event.
                  These define the data-flow edges of the execution graph.
    cache_key:    Deterministic key for the replay cache (see replay.cache).
    seed:         RNG seed used to produce ``output`` (for determinism).
    error:        Error string if this event failed.
    start_ts/end_ts: Wall-clock timestamps (seconds).
    metadata:     Arbitrary extra fields (token counts, model name, cost, ...).
    """

    id: str
    run_id: str
    step_index: int
    type: EventType
    agent: str = "system"
    name: str = ""
    inputs: Dict[str, Any] = field(default_factory=dict)
    output: Any = None
    parent_id: Optional[str] = None
    consumes: List[str] = field(default_factory=list)
    cache_key: Optional[str] = None
    seed: Optional[int] = None
    error: Optional[str] = None
    start_ts: float = field(default_factory=time.time)
    end_ts: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        if self.end_ts is None:
            return 0.0
        return max(0.0, self.end_ts - self.start_ts)

    @property
    def failed(self) -> bool:
        return self.error is not None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["type"] = self.type.value
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Event":
        d = dict(d)
        d["type"] = EventType(d["type"])
        return cls(**d)


@dataclass
class GroundTruth:
    """Reference labels for a failure (corpus / benchmark annotations).

    ``decisive_event_id`` / ``decisive_step_index`` mark the earliest event whose
    correction flips the outcome from failure to success — the "decisive error
    step" in Who&When terminology.
    """

    culprit_agent: Optional[str] = None
    decisive_event_id: Optional[str] = None
    decisive_step_index: Optional[int] = None
    fault_type: Optional[str] = None      # e.g. "hallucinated_fact", "dropped_step"
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GroundTruth":
        return cls(**d)


@dataclass
class Run:
    """A single end-to-end execution of a (multi-)agent system on one task."""

    run_id: str
    task: str = ""
    events: List[Event] = field(default_factory=list)
    outcome: Outcome = Outcome.UNKNOWN
    final_output: Any = None
    expected_output: Any = None
    agents: List[str] = field(default_factory=list)
    ground_truth: Optional[GroundTruth] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    # ---- construction helpers -------------------------------------------------
    @classmethod
    def create(cls, task: str = "", run_id: Optional[str] = None, **metadata: Any) -> "Run":
        return cls(run_id=run_id or new_id("run"), task=task, metadata=metadata)

    def add_event(self, event: Event) -> Event:
        event.run_id = self.run_id
        if event.step_index is None:  # type: ignore[comparison-overlap]
            event.step_index = len(self.events)
        self.events.append(event)
        if event.agent and event.agent not in self.agents:
            self.agents.append(event.agent)
        return event

    def next_step_index(self) -> int:
        return len(self.events)

    # ---- queries --------------------------------------------------------------
    @property
    def failed(self) -> bool:
        return self.outcome in (Outcome.FAILURE, Outcome.ERROR)

    def event_by_id(self, event_id: str) -> Optional[Event]:
        for ev in self.events:
            if ev.id == event_id:
                return ev
        return None

    def events_for_agent(self, agent: str) -> List[Event]:
        return [ev for ev in self.events if ev.agent == agent]

    def ordered(self) -> List[Event]:
        return sorted(self.events, key=lambda e: e.step_index)

    # ---- serialization --------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "task": self.task,
            "outcome": self.outcome.value,
            "final_output": self.final_output,
            "expected_output": self.expected_output,
            "agents": self.agents,
            "ground_truth": self.ground_truth.to_dict() if self.ground_truth else None,
            "metadata": self.metadata,
            "events": [e.to_dict() for e in self.ordered()],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Run":
        gt = d.get("ground_truth")
        return cls(
            run_id=d["run_id"],
            task=d.get("task", ""),
            outcome=Outcome(d.get("outcome", "unknown")),
            final_output=d.get("final_output"),
            expected_output=d.get("expected_output"),
            agents=d.get("agents", []),
            ground_truth=GroundTruth.from_dict(gt) if gt else None,
            metadata=d.get("metadata", {}),
            events=[Event.from_dict(e) for e in d.get("events", [])],
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=_json_default)

    @classmethod
    def from_json(cls, s: str) -> "Run":
        return cls.from_dict(json.loads(s))


def _json_default(o: Any) -> Any:
    if isinstance(o, Enum):
        return o.value
    return str(o)


# ---- JSONL corpus helpers -----------------------------------------------------
def dump_runs(runs: Iterable[Run], path: str) -> int:
    """Write runs to a JSONL file (one run per line). Returns count written."""
    import os

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for run in runs:
            f.write(run.to_json() + "\n")
            n += 1
    return n


def load_runs(path: str) -> List[Run]:
    """Read runs from a JSONL file."""
    runs: List[Run] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                runs.append(Run.from_json(line))
    return runs
