"""Harder, distribution-shift splits for credibility testing.

The default eval uses a *random* stratified split (every fault type in both train
and test), which lets learned attributors memorize per-type patterns. These splits
forbid that by holding out whole fault types / task families at test time.
"""
from __future__ import annotations

import copy
import random
import re
from typing import Iterable, List, Tuple

from ..schema import Event, EventType, Run


def fault_type_holdout(runs: List[Run], holdout: Iterable[str]) -> Tuple[List[Run], List[Run]]:
    """Train = runs whose fault_type is NOT in `holdout`; test = the held-out types."""
    hold = set(holdout)
    train = [r for r in runs if r.ground_truth and r.ground_truth.fault_type not in hold]
    test = [r for r in runs if r.ground_truth and r.ground_truth.fault_type in hold]
    return train, test


def _op_of(run: Run) -> str:
    m = re.search(r"Compute the (\w+) of", run.task or "")
    return m.group(1) if m else "?"


def task_family_holdout(runs: List[Run], holdout_ops: Iterable[str]) -> Tuple[List[Run], List[Run]]:
    """Train = runs whose aggregation op is NOT held out; test = the held-out ops."""
    hold = set(holdout_ops)
    train = [r for r in runs if _op_of(r) not in hold]
    test = [r for r in runs if _op_of(r) in hold]
    return train, test


def scenario_holdout(runs: List[Run], holdout_entities: Iterable[str]) -> Tuple[List[Run], List[Run]]:
    """Scenario/template shift: test = runs that mention any held-out entity; train = rest.
    Tests generalization to unseen task instances (different entities in the question)."""
    hold = set(holdout_entities)
    test = [r for r in runs if hold & set(re.findall(r"\bE\d{2}\b", r.task or ""))]
    train = [r for r in runs if not (hold & set(re.findall(r"\bE\d{2}\b", r.task or "")))]
    return train, test


def tool_holdout(runs: List[Run], holdout_tool: str) -> Tuple[List[Run], List[Run]]:
    """Unseen-tool split: test = runs that USE the held-out tool; train = the rest.
    (Uses run.metadata['tools_used'], set by the multi-tool benchmark generator.)"""
    def uses(r):
        return holdout_tool in (r.metadata.get("tools_used") or [])
    return [r for r in runs if not uses(r)], [r for r in runs if uses(r)]


def inject_distractors(run: Run, k: int = 3, seed: int = 0) -> Run:
    """Return a copy of ``run`` with ``k`` benign, *consistent* 'observer' steps
    interleaved into the trace — irrelevant successful steps that a good attributor
    must ignore. Original event ids are preserved (so event-id-based scoring and the
    ground-truth label remain valid); only step_index is renumbered."""
    rng = random.Random(seed * 1009 + len(run.events) + k)
    new = copy.deepcopy(run)
    events = new.ordered()
    benign_val = next((e.output for e in events if e.name == "research"), '{"note": "ok"}')
    distractors = [
        Event(id=f"noise_{j}_{rng.randint(0, 10**6)}", run_id=new.run_id, step_index=-1,
              type=EventType.AGENT_STEP, agent="observer", name="observe",
              output=benign_val, consumes=[])
        for j in range(k)
    ]
    insert_at = sorted(rng.randint(0, len(events)) for _ in range(k))
    merged, di = [], 0
    for i, e in enumerate(events):
        while di < k and insert_at[di] == i:
            merged.append(distractors[di])
            di += 1
        merged.append(e)
    merged.extend(distractors[di:])
    for idx, e in enumerate(merged):
        e.step_index = idx
    new.events = merged
    return new
