"""Per-event features for the learned attributors.

All features are *observable at inference time* — they use only the structure of
the execution graph and the surface form of inputs/outputs, never the ground-truth
label or an oracle. That is what makes the learned attributor a deployable
predictor rather than a post-hoc oracle.

Two feature families:

* **structural / positional** — agent, role, position, graph degree, etc.
* **graph-consistency** — cheap cross-step checks a careful debugger would make:
  is this value an outlier among its siblings? does it match a value it consumed
  (a broken "copy")? does it match an aggregation of what it consumed (a broken
  computation)? These carry the causal signal that lets the model localize *which*
  step failed, and they are computed purely from trace contents.
"""

from __future__ import annotations

import json
import re
from statistics import mean, pstdev
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

from ..schema import Event, EventType, Run
from .build import build_graph

CANDIDATE_TYPES = (EventType.LLM_CALL, EventType.TOOL_CALL, EventType.AGENT_STEP)
_EPS = 1e-6


def _looks_numeric(s: str) -> bool:
    return any(ch.isdigit() for ch in s)


def _parse_value(output: Any) -> Optional[float]:
    """Extract a representative number from an event output (generic, app-agnostic)."""
    if isinstance(output, (int, float)):
        return float(output)
    if not isinstance(output, str):
        return None
    # Prefer structured fields if the output is JSON.
    try:
        obj = json.loads(output)
        if isinstance(obj, dict):
            for key in ("final_number", "number", "value", "result"):
                if isinstance(obj.get(key), (int, float)):
                    return float(obj[key])
    except Exception:
        pass
    m = re.findall(r"-?\d+\.?\d*", output)
    return float(m[-1]) if m else None


def _aggregations(vals: List[float]) -> List[float]:
    if not vals:
        return []
    return [sum(vals), mean(vals), max(vals), min(vals)]


def featurize_run(run: Run) -> Tuple[List[Dict[str, Any]], List[Event]]:
    """Return (feature_dicts, events) for every candidate event in a run."""
    g = build_graph(run)
    ordered = run.ordered()
    events = [ev for ev in ordered if ev.type in CANDIDATE_TYPES]
    n = max(1, len(run.events))

    # Pass 1: parse a value per event and group siblings by role name.
    val_by_id: Dict[str, Optional[float]] = {ev.id: _parse_value(ev.output) for ev in ordered}
    siblings: Dict[str, List[float]] = {}
    for ev in events:
        v = val_by_id[ev.id]
        if v is not None:
            siblings.setdefault(ev.name, []).append(v)

    feats: List[Dict[str, Any]] = []
    for ev in events:
        out_str = "" if ev.output is None else str(ev.output)
        try:
            n_down = len(nx.descendants(g, ev.id))
        except Exception:
            n_down = 0

        val = val_by_id[ev.id]
        consumed_vals = [val_by_id[c] for c in ev.consumes if val_by_id.get(c) is not None]

        # sibling outlier (e.g. a hallucinated number among peer lookups)
        group = siblings.get(ev.name, [])
        sib_z = 0.0
        if val is not None and len(group) >= 3:
            sd = pstdev(group)
            if sd > _EPS:
                sib_z = min(abs(val - mean(group)) / sd, 10.0) / 10.0

        # broken copy: should this value have matched something it consumed?
        copy_match = 0.0
        if val is not None and consumed_vals:
            copy_match = 1.0 if any(abs(val - cv) < _EPS for cv in consumed_vals) else 0.0
        # broken computation: does it match an aggregation of consumed values?
        agg_match = 0.0
        if val is not None and consumed_vals:
            agg_match = 1.0 if any(abs(val - a) < _EPS for a in _aggregations(consumed_vals)) else 0.0

        feats.append({
            # structural / positional
            "agent": ev.agent,
            "type": ev.type.value,
            "role": ev.name,
            "pos": ev.step_index / (n - 1) if n > 1 else 0.0,
            "is_first": 1.0 if ev.step_index == 0 else 0.0,
            "is_last": 1.0 if ev.step_index == n - 1 else 0.0,
            "in_degree": float(g.in_degree(ev.id)),
            "out_degree": float(g.out_degree(ev.id)),
            "n_downstream": float(n_down),
            "out_len": float(len(out_str)),
            "out_numeric": 1.0 if _looks_numeric(out_str) else 0.0,
            "has_error": 1.0 if ev.error else 0.0,
            "completion_tokens": float(ev.metadata.get("completion_tokens", 0) or 0),
            # graph-consistency
            "has_value": 1.0 if val is not None else 0.0,
            "sibling_outlier": sib_z,
            "n_consumed_numeric": float(len(consumed_vals)),
            "copy_break": (1.0 - copy_match) if consumed_vals else 0.0,
            "agg_break": (1.0 - agg_match) if consumed_vals else 0.0,
        })
    return feats, events


def event_features(run: Run, ev: Event, g: "nx.DiGraph") -> Dict[str, Any]:
    """Single-event features (kept for convenience; mirrors a row of featurize_run)."""
    feats, events = featurize_run(run)
    for f, e in zip(feats, events):
        if e.id == ev.id:
            return f
    return {}


def candidate_events(run: Run) -> List[Event]:
    return [ev for ev in run.ordered() if ev.type in CANDIDATE_TYPES]
