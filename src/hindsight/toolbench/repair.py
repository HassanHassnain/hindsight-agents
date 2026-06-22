"""Local-LLM repair counterfactual (mode D).

For each step the non-oracle detector flags, ask a LOCAL model to propose the corrected
output, then **verify the proposal by replay** (does injecting it flip the outcome?).
Unlike the rule/tool-verified modes (which re-derive an *exact* fix for deterministic
steps), this is the fallback for steps whose correct value isn't deterministically
re-derivable (free-text synthesis, judgement calls). It is honest by construction: a
proposed fix only counts if replay confirms it repairs the run.

``propose`` is any callable ``str -> str`` (a local model's completion), so this stays
provider-agnostic and testable without a GPU.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional

from ..attribution.base import Attribution, Attributor
from ..attribution.nonoracle import verify_fix
from ..corpus.agents import get_call_id, parse_json
from ..schema import Run
from .attribution import HybridAttributor


def _candidates(raw: str):
    """All plausible typed interpretations of one completion (a dict and/or a number),
    so a numeric step still gets a bare number even when the model wraps it in JSON."""
    out = []
    obj = parse_json(raw)
    if isinstance(obj, dict) and obj:
        out.append(obj)
        for k in ("number", "value", "result", "final_number"):
            if isinstance(obj.get(k), (int, float)):
                out.append(float(obj[k]))
    import re
    m = re.findall(r"-?\d+\.?\d*", raw or "")
    if m:
        out.append(float(m[-1]))
    return out


class LocalRepairAttributor(Attributor):
    name = "local_repair"

    def __init__(self, propose: Callable[[str], Any], detector: Optional[Attributor] = None,
                 max_candidates: int = 3):
        # ``propose`` may return a single completion or a LIST of N candidate completions;
        # every candidate is replay-verified and the first that flips the outcome wins.
        self.propose = propose
        self.detector = detector or HybridAttributor(verify=False)
        self.max_candidates = max_candidates

    def _prompt(self, run: Run, ev, reason: str, consumed) -> str:
        shape = ('a JSON object exactly like the shown output' if isinstance(ev.output, (dict, str))
                 and str(ev.output).strip().startswith("{") else "a single bare number")
        return (
            "A step in a multi-agent tool pipeline produced a wrong result. Fix ONLY this step.\n"
            f"Task: {run.task}\n"
            f"Step: agent={ev.agent} role={ev.name}\n"
            f"Upstream values it consumed: {consumed}\n"
            f"Its (suspected-wrong) output: {ev.output}\n"
            f"Evidence it is wrong: {reason}\n"
            f"Output format MUST match the step's output ({shape}). "
            "Reply with ONLY the corrected output (a number, or a JSON object with the same "
            'keys, e.g. {"number": 42.0} or {"entities": ["E01"], "op": "sum"}). No prose.'
        )

    def repair(self, run: Run) -> Dict[str, Any]:
        by_id = {e.id: e for e in run.ordered()}
        for r in self.detector._ranked(run)[: self.max_candidates]:
            ev = r["event"]
            cid = get_call_id(ev)
            if cid is None:
                continue
            consumed = [by_id[c].output for c in ev.consumes if c in by_id]
            raw = self.propose(self._prompt(run, ev, r.get("reason", ""), consumed))
            cands = raw if isinstance(raw, (list, tuple)) else [raw]
            for cand in cands:                      # replay-verify each candidate; first to flip wins
                for fix in _candidates(cand):       # try each typed interpretation
                    if verify_fix(run, cid, fix):
                        return {"culprit_agent": ev.agent, "decisive_event_id": ev.id,
                                "decisive_step_index": ev.step_index, "repaired_value": fix,
                                "verified": True, "n_candidates": len(cands)}
        return {"culprit_agent": None, "repaired_value": None, "verified": False}

    def attribute(self, run: Run) -> Attribution:
        t0 = time.time()
        r = self.repair(run)
        return Attribution(run_id=run.run_id, method=self.name,
                           predicted_agent=r.get("culprit_agent"),
                           predicted_event_id=r.get("decisive_event_id"),
                           predicted_step_index=r.get("decisive_step_index"),
                           overhead_s=time.time() - t0)
