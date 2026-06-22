"""Attribution metrics.

Following Who&When / AgenTracer we report two headline numbers:

* **agent-level accuracy** — did we name the right culprit agent?
* **step-level accuracy** — did we pinpoint the exact decisive step?
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from ..schema import Run
from ..attribution.base import Attribution


def _step_correct(attr: Attribution, run: Run) -> bool:
    gt = run.ground_truth
    if gt is None:
        return False
    if attr.predicted_event_id is not None and gt.decisive_event_id is not None:
        return attr.predicted_event_id == gt.decisive_event_id
    return attr.predicted_step_index == gt.decisive_step_index


def _agent_correct(attr: Attribution, run: Run) -> bool:
    gt = run.ground_truth
    return gt is not None and attr.predicted_agent == gt.culprit_agent


@dataclass
class MethodScore:
    method: str
    n: int
    agent_acc: float
    step_acc: float
    avg_overhead_ms: float
    avg_extra_runs: float


def score(method: str, attributions: List[Attribution], runs: List[Run]) -> MethodScore:
    by_id = {r.run_id: r for r in runs}
    n = len(attributions)
    agent_hits = step_hits = 0
    overhead = extra = 0.0
    for a in attributions:
        run = by_id[a.run_id]
        agent_hits += int(_agent_correct(a, run))
        step_hits += int(_step_correct(a, run))
        overhead += a.overhead_s
        extra += a.extra_runs
    return MethodScore(
        method=method,
        n=n,
        agent_acc=agent_hits / n if n else 0.0,
        step_acc=step_hits / n if n else 0.0,
        avg_overhead_ms=1000.0 * overhead / n if n else 0.0,
        avg_extra_runs=extra / n if n else 0.0,
    )


def by_fault_type(attributions: List[Attribution], runs: List[Run]) -> Dict[str, Dict[str, float]]:
    by_id = {r.run_id: r for r in runs}
    buckets: Dict[str, List[Attribution]] = {}
    for a in attributions:
        ft = by_id[a.run_id].ground_truth.fault_type
        buckets.setdefault(ft, []).append(a)
    out: Dict[str, Dict[str, float]] = {}
    for ft, attrs in buckets.items():
        sub = [by_id[a.run_id] for a in attrs]
        s = score("", attrs, sub)
        out[ft] = {"n": s.n, "agent_acc": s.agent_acc, "step_acc": s.step_acc}
    return out
