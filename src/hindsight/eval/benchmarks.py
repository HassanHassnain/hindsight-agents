"""Loaders for external failure-attribution benchmarks.

The seeded-bug corpus is self-contained, but the *same* attributors (heuristic,
LLM-judge, learned) can be evaluated on real published benchmarks. The
counterfactual attributor needs a replayable app, so it does not apply to static
logs — that is the trade-off between the two halves of the project.

``load_whoandwhen`` reads the Who&When dataset
(https://github.com/ag2ai/Agents_Failure_Attribution) and maps each annotated
failure log into a Hindsight :class:`Run`. The parser is intentionally tolerant of
key naming because the public files mix several conventions.
"""

from __future__ import annotations

import glob
import json
import os
from typing import Any, Dict, List, Optional

from ..schema import Event, EventType, GroundTruth, Outcome, Run, new_id


def _coerce_history(item: Dict[str, Any]) -> List[Dict[str, Any]]:
    for key in ("history", "messages", "conversation", "trace", "steps"):
        if isinstance(item.get(key), list):
            return item[key]
    return []


def _agent_of(turn: Dict[str, Any]) -> str:
    for key in ("name", "agent", "role", "speaker"):
        if turn.get(key):
            return str(turn[key])
    return "agent"


def _content_of(turn: Dict[str, Any]) -> str:
    for key in ("content", "text", "message", "output"):
        if turn.get(key) is not None:
            return str(turn[key])
    return ""


def _gt_agent(item: Dict[str, Any]) -> Optional[str]:
    for key in ("mistake_agent", "culprit_agent", "faulty_agent", "agent_name", "answer_agent"):
        if item.get(key) is not None:
            return str(item[key])
    return None


def _gt_step(item: Dict[str, Any]) -> Optional[int]:
    for key in ("mistake_step", "decisive_step", "error_step", "step", "answer_step"):
        v = item.get(key)
        if isinstance(v, int):
            return v
        if isinstance(v, str) and v.lstrip("-").isdigit():
            return int(v)
    return None


def _item_to_run(item: Dict[str, Any], idx: int) -> Run:
    run = Run.create(task=str(item.get("question", item.get("task", f"whoandwhen_{idx}"))),
                     run_id=f"whoandwhen_{idx}")
    history = _coerce_history(item)
    events: List[Event] = []
    for i, turn in enumerate(history):
        ev = Event(
            id=new_id("ev"),
            run_id=run.run_id,
            step_index=i,
            type=EventType.AGENT_STEP,
            agent=_agent_of(turn),
            name="message",
            inputs={},
            output=_content_of(turn),
            consumes=[events[-1].id] if events else [],
        )
        events.append(ev)
        run.add_event(ev)
    run.outcome = Outcome.FAILURE

    gt_agent = _gt_agent(item)
    gt_step = _gt_step(item)
    decisive_id = None
    if gt_step is not None and 0 <= gt_step < len(events):
        decisive_id = events[gt_step].id
    run.ground_truth = GroundTruth(
        culprit_agent=gt_agent,
        decisive_event_id=decisive_id,
        decisive_step_index=gt_step,
        fault_type="whoandwhen",
    )
    return run


def load_whoandwhen(path: str) -> List[Run]:
    """Load Who&When-style annotated logs from a JSON file or a directory of them."""
    files: List[str] = []
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "**", "*.json"), recursive=True))
    else:
        files = [path]

    runs: List[Run] = []
    idx = 0
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)
        items = data if isinstance(data, list) else data.get("data", [data])
        for item in items:
            if isinstance(item, dict):
                runs.append(_item_to_run(item, idx))
                idx += 1
    return runs
