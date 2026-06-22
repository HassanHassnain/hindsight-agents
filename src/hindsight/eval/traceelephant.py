"""Loader for the public TraceElephant benchmark (HF ``TraceElephant/TraceElephant``).

220 real agent failure traces across 5 collections (SWE-agent / Captain / Magentic on
SWE-bench / GAIA / AssistantBench), each with full step records and ground-truth
``mistake_agent`` / ``mistake_step`` labels (same schema as Who&When) plus ``tests_status``.

This is the *ideal* setting for Hindsight's distinctive modes — the agents call real,
deterministic tools and (for SWE-bench) a test suite is the checkable invariant. The
SWE-bench replay harness lives in :mod:`hindsight.eval.swebench_harness`: it reconstructs
raw editor actions into real ``model_patch`` records and can hand them to the official
Docker evaluator.
"""

from __future__ import annotations

import json
import zipfile
from typing import List, Optional

from ..schema import Event, EventType, GroundTruth, Outcome, Run

_REPO = "TraceElephant/TraceElephant"
COLLECTIONS = {
    "swe-agent": "swe-agent-runs-swe-bench",
    "captain-gaia": "captain-runs-gaia",
    "captain-ab": "captain-runs-assistantbench",
    "magentic-gaia": "magentic-runs-gaia",
    "magentic-ab": "magentic-runs-assistant-bench",
}


def _extract_output(out) -> str:
    if isinstance(out, dict):
        try:
            msg = out.get("choices", [{}])[0].get("message", {})
        except Exception:
            return json.dumps(out, default=str)[:600]
        content = msg.get("content") or ""
        tcs = msg.get("tool_calls") or []
        if tcs:
            fns = [t.get("function", {}) for t in tcs]
            content = (content + " | tool_calls: " + json.dumps(fns, default=str))[:600]
        return content[:600]
    return str(out)[:600]


def _te_to_run(md: dict, steps: list, run_id: str) -> Optional[Run]:
    if not steps:
        return None
    run = Run.create(task=str(md.get("task_instruction", ""))[:500], run_id=run_id)
    agents, by_stepid = [], {}
    for i, st in enumerate(steps):
        agent = st.get("agent_name") or f"agent_{st.get('agent_id', i)}"
        agents.append(agent)
        ev = Event(id=f"{run_id}#{i}", run_id=run_id, step_index=i, type=EventType.AGENT_STEP,
                   agent=agent, name=str(st.get("agent_name", "")), inputs={},
                   output=_extract_output(st.get("output", "")), consumes=[])
        ev.metadata["orig_step_id"] = st.get("step_id", i + 1)
        by_stepid[str(st.get("step_id", i + 1))] = i
        run.add_event(ev)
    run.agents = sorted(set(agents))
    run.outcome = Outcome.FAILURE
    ts = md.get("tests_status")
    run.metadata["tests_status"] = ts
    run.metadata["benchmark"] = "trace_elephant"
    run.metadata["system_name"] = md.get("system_name")
    is_swebench = "swe-bench" in run_id or "swe-agent" in str(md.get("system_name", "")).lower()
    if is_swebench:
        run.metadata["app"] = "swebench"
        run.metadata["tool_io_present"] = True
        run.metadata["checkable_invariant"] = "swebench_tests"
    # mistake_step refers to the original step_id; map to 0-based position
    raw_step = str(md.get("mistake_step", ""))
    idx = by_stepid.get(raw_step)
    if idx is None:
        try:
            idx = int(raw_step) - 1
        except (TypeError, ValueError):
            idx = None
    dec_id = f"{run_id}#{idx}" if idx is not None and 0 <= idx < len(steps) else None
    run.ground_truth = GroundTruth(
        culprit_agent=md.get("mistake_agent"),
        decisive_event_id=dec_id, decisive_step_index=idx,
        fault_type="trace_elephant", description=str(md.get("mistake_reason", ""))[:200])
    return run


def load_traceelephant(collection: str = "swe-agent", limit: Optional[int] = None) -> List[Run]:
    """Load a TraceElephant collection as Hindsight Runs.

    collection: one of COLLECTIONS keys ('swe-agent', 'captain-gaia', ...) or 'all'.
    """
    from huggingface_hub import hf_hub_download
    z = hf_hub_download(_REPO, "data.zip", repo_type="dataset")
    wanted = list(COLLECTIONS.values()) if collection == "all" else [COLLECTIONS.get(collection, collection)]
    runs: List[Run] = []
    with zipfile.ZipFile(z) as zf:
        metas = sorted(n for n in zf.namelist()
                       if n.endswith("trace_metadata.json") and any(w in n for w in wanted))
        for m in metas:
            try:
                md = json.load(zf.open(m))
                steps = json.load(zf.open(m.replace("trace_metadata.json", "step_records.json")))
            except Exception:
                continue
            rid = f"{m.split('/')[1]}:{md.get('task_id', m.split('/')[2])}"
            r = _te_to_run(md, steps, rid)
            if r is not None and r.ground_truth.culprit_agent:
                runs.append(r)
            if limit and len(runs) >= limit:
                break
    return runs
