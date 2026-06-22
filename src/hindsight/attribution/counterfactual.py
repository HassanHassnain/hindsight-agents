"""Counterfactual root-cause search — the novel attributor.

Idea (delta-debugging over an agent trajectory): the *decisive error step* is, by
definition, "the earliest mistake whose correction would change failure into
success" (Who&When). We operationalize that definition directly:

    for each candidate step, in execution order:
        replay the run with that one step reverted to its oracle-correct behavior
        if the outcome flips failure -> success:
            return this step as the decisive one (its agent is the culprit)

Reverting a step to "oracle-correct" is done through the replay layer: we
re-execute the trajectory with the fault suppressed at exactly that step, so every
*other* step keeps its observed behavior and the corrected value propagates
downstream. Because correcting a non-causal step changes nothing, the search
returns the genuinely decisive step.

This is a *causal* method (it intervenes and observes the effect), which is why it
localizes faults that forward-only LLM judges miss. Its cost is extra
re-executions (reported as ``extra_runs`` / ``overhead_s``); the learned attributor
distills this signal into a single-pass predictor.
"""

from __future__ import annotations

import time
from typing import List

from ..corpus.agents import fault_from_spec, get_call_id, run_app
from ..schema import Event, EventType, Outcome, Run
from .base import Attribution, Attributor

_REVERTIBLE = (EventType.LLM_CALL, EventType.TOOL_CALL)


class CounterfactualAttributor(Attributor):
    name = "counterfactual"

    def attribute(self, run: Run) -> Attribution:
        t0 = time.time()
        app = run.metadata.get("app")
        params = run.metadata.get("params", {})
        seed = run.metadata.get("seed", 0)
        fault = fault_from_spec(run.metadata.get("fault_spec"))

        candidates: List[Event] = [
            ev for ev in run.ordered()
            if ev.type in _REVERTIBLE and get_call_id(ev) is not None
        ]

        chosen = None
        extra = 0
        if app is not None:
            for ev in candidates:  # earliest first
                cid = get_call_id(ev)
                cf = run_app(app, params, fault=fault, suppressed={cid}, seed=seed)
                extra += 1
                if cf.outcome == Outcome.SUCCESS:
                    chosen = ev
                    break

        if chosen is None:  # no single-step correction flipped it; fall back
            chosen = candidates[-1] if candidates else None

        return Attribution(
            run_id=run.run_id,
            method=self.name,
            predicted_agent=chosen.agent if chosen else None,
            predicted_event_id=chosen.id if chosen else None,
            predicted_step_index=chosen.step_index if chosen else None,
            overhead_s=time.time() - t0,
            extra_runs=extra,
        )
