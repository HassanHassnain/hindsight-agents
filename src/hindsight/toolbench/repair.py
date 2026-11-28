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
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional

from ..attribution.base import Attribution, Attributor
from ..attribution.nonoracle import verify_fix
from ..corpus.agents import get_call_id, has_applied_patch, parse_json, rerun_app
from ..replay.engine import compare_runs
from ..schema import Outcome, Run
from .attribution import HybridAttributor


@dataclass
class RepairAttempt:
    call_id: str
    step_index: int
    agent: str
    reason: str
    replacement: Any
    outcome: str
    applied: bool
    error: Optional[str] = None


@dataclass
class RepairResult:
    status: str
    attempts: List[RepairAttempt]
    error: Optional[str] = None

    @property
    def verified(self) -> bool:
        return self.status == "verified"

    def summary(self) -> Dict[str, Any]:
        return {"status": self.status, "verified": self.verified,
                "attempts": [asdict(attempt) for attempt in self.attempts], "error": self.error}


def repair_tool_run(run: Run, *, max_attempts: int = 4) -> RepairResult:
    """Re-derive tool-agent patches one at a time on fresh counterfactual traces."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    if run.metadata.get("app") != "tool_agent" or not run.failed:
        return RepairResult("not_applicable", [])

    overrides: Dict[str, Any] = {}
    attempts: List[RepairAttempt] = []
    detector = HybridAttributor(verify=False)
    violations = detector.rank(run)
    if not violations:
        return RepairResult("unresolved", attempts)
    try:
        baseline = rerun_app(run)
    except Exception as error:
        return RepairResult("replay_error", attempts, f"{type(error).__name__}: {error}")
    if not compare_runs(run, baseline).trace_match:
        return RepairResult("baseline_diverged", attempts)

    while len(attempts) < max_attempts:
        candidates = [(get_call_id(item["event"]), item) for item in violations]
        candidate = next(((cid, item) for cid, item in candidates
                          if cid and item["expected"] is not None
                          and overrides.get(cid) != item["expected"]), None)
        if candidate is None:
            return RepairResult("unresolved", attempts)

        call_id, pattern = candidate
        event = pattern["event"]
        replacement = pattern["expected"]
        overrides[call_id] = replacement
        try:
            current = rerun_app(run, overrides=overrides)
        except Exception as error:
            attempts.append(RepairAttempt(
                call_id, event.step_index, event.agent, pattern["reason"], replacement,
                Outcome.ERROR.value, False, f"{type(error).__name__}: {error}",
            ))
            return RepairResult("replay_error", attempts)
        applied = has_applied_patch(current, call_id, replacement)
        attempts.append(RepairAttempt(
            call_id, event.step_index, event.agent, pattern["reason"], replacement,
            current.outcome.value, applied,
        ))
        violations = detector.rank(current)
        if (current.outcome == Outcome.SUCCESS and not violations
                and all(has_applied_patch(current, cid, value) for cid, value in overrides.items())):
            return RepairResult("verified", attempts)
    return RepairResult("budget_exhausted", attempts)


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
        for r in self.detector.rank(run)[: self.max_candidates]:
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
