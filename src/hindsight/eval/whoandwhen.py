"""Loader for the public Who&When failure-attribution benchmark (Zhang et al., ICML 2025).

Dataset: HuggingFace ``Kevin355/Who_and_When`` — 126 Algorithm-Generated + 58 Hand-Crafted
annotated multi-agent failure traces, each with a ground-truth ``mistake_agent`` and
``mistake_step``. Converts each instance into a Hindsight :class:`Run`.

IMPORTANT scope (reported honestly in RESULTS Part V): these are *logged natural-language
conversations*. There is **no replayable environment/tool** and **no checkable numeric
invariant**, so Hindsight's non-oracle modes (consistency / tool-verified) and the
replay/counterfactual mode **cannot fairly run** here — only the heuristic, LLM-judge, and
(weak) learned-feature baselines apply. The recorder/replay/report/viewer infrastructure
still works on the imported traces.
"""

from __future__ import annotations

import glob
import json
import os
from typing import List, Optional

from ..schema import Event, EventType, GroundTruth, Outcome, Run

_REPO = "Kevin355/Who_and_When"


def _norm(s: str) -> str:
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def _normalize_agent(culprit, agents):
    """Map a ground-truth agent label to the closest actual turn-taker (substring match)."""
    if culprit in agents or not culprit:
        return culprit
    nc = _norm(culprit)
    for a in agents:
        na = _norm(a)
        if nc and (nc in na or na in nc):
            return a
    return culprit  # unmappable -> left as-is (counted as a miss, reported honestly)


def _instance_to_run(inst: dict, run_id: str) -> Optional[Run]:
    history = inst.get("history") or []
    if not history:
        return None
    run = Run.create(task=inst.get("question", ""), run_id=run_id)
    agents = []
    for i, msg in enumerate(history):
        agent = msg.get("name") or msg.get("role") or "agent"
        agents.append(agent)
        run.add_event(Event(
            id=f"{run_id}#{i}", run_id=run_id, step_index=i,
            type=EventType.AGENT_STEP, agent=agent, name=str(msg.get("role", "")),
            inputs={}, output=msg.get("content", ""), consumes=[],
        ))
    run.agents = sorted(set(agents))
    run.outcome = Outcome.FAILURE  # the benchmark contains only failures
    # robust agent-name normalization: the hand-crafted split labels e.g. "WebSurfer"
    # while turns are tagged "Orchestrator (-> WebSurfer)"; map the label to the closest
    # actual turn-taker so scoring is fair.
    inst["mistake_agent"] = _normalize_agent(inst.get("mistake_agent"), run.agents)
    run.final_output = {"answer": history[-1].get("content", "")[:200]}
    run.expected_output = {"answer": inst.get("ground_truth")}
    # ground truth: mistake_agent + mistake_step (index into history)
    try:
        step = int(inst.get("mistake_step"))
    except (TypeError, ValueError):
        step = None
    dec_id = f"{run_id}#{step}" if step is not None and 0 <= step < len(history) else None
    run.ground_truth = GroundTruth(
        culprit_agent=inst.get("mistake_agent"),
        decisive_event_id=dec_id, decisive_step_index=step,
        fault_type="who_and_when", description=str(inst.get("mistake_reason", ""))[:200])
    run.metadata["benchmark"] = "who_and_when"
    run.metadata["split"] = inst.get("_split", "")
    # NOTE: no "app" in metadata -> replay()/counterfactual cannot run (correctly)
    return run


def load_whoandwhen(split: str = "algorithm", limit: Optional[int] = None) -> List[Run]:
    """Download (cached) and load Who&When as Hindsight Runs.

    split: 'algorithm' (126 Algorithm-Generated) or 'handcrafted' (58 Hand-Crafted).
    """
    from huggingface_hub import snapshot_download
    sub = "Algorithm-Generated" if split.startswith("alg") else "Hand-Crafted"
    d = snapshot_download(_REPO, repo_type="dataset", allow_patterns=["Who&When/**/*.json"])
    paths = sorted(glob.glob(os.path.join(d, "Who&When", sub, "*.json")),
                   key=lambda p: int(os.path.splitext(os.path.basename(p))[0])
                   if os.path.splitext(os.path.basename(p))[0].isdigit() else 0)
    runs: List[Run] = []
    for p in paths:
        try:
            inst = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        inst["_split"] = sub
        r = _instance_to_run(inst, run_id=f"{sub}:{os.path.splitext(os.path.basename(p))[0]}")
        if r is not None and r.ground_truth.culprit_agent:
            runs.append(r)
        if limit and len(runs) >= limit:
            break
    return runs
