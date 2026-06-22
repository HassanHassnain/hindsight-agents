"""Non-oracle root-cause attribution (the practical debugging workflow).

The oracle counterfactual (:mod:`counterfactual`) re-executes the run with the fault
suppressed — it *knows* each step's correct value. In production you don't have that
oracle. But for most faults you don't need it: a step's correct output is *re-derivable
from its own inputs* (the outputs of the steps it consumed) plus the task spec. So we
can localize the culprit by **trace-internal consistency** — no oracle, no training:

    decisive step := the earliest step whose output does NOT follow from its inputs.

This is training-free, so (unlike learned attributors) it does not degrade under
fault-type / unseen-agent shift. It also yields a **suggested fix** (the re-derived
value) which the counterfactual mode can *verify* by replaying it forward.

Principled limit: a fault in a *source* step (e.g. a fabricated research value) has no
in-trace contradiction, so no forward/consistency method can catch it — only the oracle
(or an external knowledge base) can. We report that honestly.
"""

from __future__ import annotations

import time
from statistics import mean
from typing import Any, Dict, List, Optional

from ..graph.features import _parse_value
from ..schema import Event, EventType, Run
from .base import Attribution, Attributor

_EPS = 1e-4
_CANDIDATE = (EventType.LLM_CALL, EventType.TOOL_CALL, EventType.AGENT_STEP)


def _structured(ev: Event) -> Dict[str, Any]:
    import json
    out = ev.output
    if isinstance(out, dict):
        return out
    if isinstance(out, str):
        try:
            obj = json.loads(out)
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}
    return {}


def _aggs(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {}
    return {"sum": float(sum(vals)), "avg": round(sum(vals) / len(vals), 4),
            "max": float(max(vals)), "min": float(min(vals))}


def parse_task(task: str):
    """Recover (op, entities) from 'Compute the <op> of the metric across E.., E..'."""
    import re
    op = None
    m = re.search(r"Compute the (\w+) of", task or "")
    if m:
        op = m.group(1)
    ents = re.findall(r"\bE\d{2}\b", task or "")
    return op, ents


class ConsistencyChecker:
    """Re-derives each step's expected output from upstream OUTPUTS + the task.

    App-aware (knows the research_pipeline invariants) but uses only trace-observable
    information — never the ground-truth label or the clean payload. Returns, for every
    checkable event, whether it is consistent and what its corrected output should be.
    """

    def __init__(self, use_outlier: bool = True, outlier_z: float = 4.0):
        self.use_outlier = use_outlier
        self.outlier_z = outlier_z

    def violations(self, run: Run) -> List[Dict[str, Any]]:
        ordered = run.ordered()
        val = {ev.id: _parse_value(ev.output) for ev in ordered}
        task_op, task_ents = parse_task(run.task)

        # plan op flows to the calculator (it applies the op it was told to)
        plan_ev = next((e for e in ordered if e.name == "plan"), None)
        plan = _structured(plan_ev) if plan_ev else {}
        plan_op = plan.get("op", task_op)

        # sibling groups for the optional outlier check (e.g. a hallucinated lookup)
        sib: Dict[str, List[float]] = {}
        for ev in ordered:
            if ev.type in _CANDIDATE and val[ev.id] is not None:
                sib.setdefault(ev.name, []).append(val[ev.id])

        out: List[Dict[str, Any]] = []
        for ev in ordered:
            if ev.type not in _CANDIDATE:
                continue
            rec = self._check_event(ev, val, plan_op, task_op, task_ents, sib)
            out.append(rec)
        return out

    def _check_event(self, ev, val, plan_op, task_op, task_ents, sib) -> Dict[str, Any]:
        rec = {"event": ev, "checkable": False, "consistent": True,
               "expected": None, "reason": ""}
        consumed = [val[c] for c in ev.consumes if val.get(c) is not None]
        v = val[ev.id]

        if ev.name == "plan":
            rec["checkable"] = True
            p = _structured(ev)
            p_op, p_ents = p.get("op"), p.get("entities")
            if task_op and p_op and p_op != task_op:
                rec.update(consistent=False, reason=f"plan op '{p_op}' != task op '{task_op}'",
                           expected={"entities": task_ents or p_ents, "op": task_op})
            elif task_ents and p_ents is not None and set(p_ents) != set(task_ents):
                rec.update(consistent=False,
                           reason=f"plan entities {p_ents} != task entities {task_ents}",
                           expected={"entities": task_ents, "op": p_op or task_op})
            return rec

        if ev.name == "calculator":
            if consumed and v is not None:
                rec["checkable"] = True
                aggs = _aggs(consumed)
                exp = aggs.get(plan_op)
                if exp is not None and abs(v - exp) > _EPS:
                    rec.update(consistent=False, expected=exp,
                               reason=f"calc output {v} != {plan_op}(inputs)={exp}")
            return rec

        if ev.name in ("write", "critique"):
            # should faithfully carry the single upstream number forward (a "copy")
            if consumed and v is not None:
                rec["checkable"] = True
                src = consumed[-1]
                if abs(v - src) > _EPS:
                    exp = ({"answer": f"The result is {src}.", "number": src}
                           if ev.name == "write"
                           else {"verdict": "accept", "final_number": src,
                                 "final_answer": f"The result is {src}."})
                    rec.update(consistent=False, expected=exp,
                               reason=f"{ev.name} carried {v} but upstream value is {src}")
            return rec

        if ev.name == "research" and self.use_outlier:
            # source lookup: no input to re-derive from. Optional statistical flag:
            group = sib.get("research", [])
            if v is not None and len(group) >= 3:
                others = [x for x in group if x != v] or group
                mu, lo, hi = mean(others), min(others), max(others)
                spread = max(hi - lo, abs(mu)) or 1.0
                if abs(v - mu) > self.outlier_z * spread:
                    rec.update(checkable=True, consistent=False, expected=None,
                               reason=f"research value {v} is an implausible outlier (heuristic)")
            return rec
        return rec


class ConsistencyAttributor(Attributor):
    """Non-oracle detector: earliest step whose output doesn't follow from its inputs.

    Training-free and single-pass (no replay) -> near-zero overhead. ``strict=True``
    disables the source-outlier heuristic (then researcher_hallucination is, correctly,
    undetectable).
    """
    name = "consistency"

    def __init__(self, strict: bool = False):
        self.checker = ConsistencyChecker(use_outlier=not strict)
        if strict:
            self.name = "consistency_strict"

    def attribute(self, run: Run) -> Attribution:
        t0 = time.time()
        chosen = None
        for rec in self.checker.violations(run):
            if rec["checkable"] and not rec["consistent"]:
                chosen = rec
                break
        ev: Optional[Event] = chosen["event"] if chosen else None
        return Attribution(
            run_id=run.run_id, method=self.name,
            predicted_agent=ev.agent if ev else None,
            predicted_event_id=ev.id if ev else None,
            predicted_step_index=ev.step_index if ev else None,
            overhead_s=time.time() - t0, extra_runs=0,
        )

    def diagnose(self, run: Run) -> Dict[str, Any]:
        """Rich explanation for a failure report: culprit, reason, suggested fix."""
        for rec in self.checker.violations(run):
            if rec["checkable"] and not rec["consistent"]:
                ev = rec["event"]
                return {"culprit_agent": ev.agent, "decisive_step_index": ev.step_index,
                        "decisive_event_id": ev.id, "reason": rec["reason"],
                        "observed_output": ev.output, "suggested_fix": rec["expected"]}
        return {"culprit_agent": None, "reason": "no in-trace inconsistency found "
                "(may be a source-value fault; needs the oracle)", "suggested_fix": None}


def verify_fix(run: Run, call_id: str, fix_value: Any) -> bool:
    """Counterfactual check: re-run the app with ``fix_value`` injected at ``call_id``
    and report whether the outcome flips to SUCCESS. Non-oracle — the fix comes from
    the consistency checker, not from ground truth."""
    from ..corpus.agents import run_app, fault_from_spec
    from ..schema import Outcome
    app = run.metadata.get("app")
    if app is None or fix_value is None or call_id is None:
        return False
    try:  # a malformed (e.g. wrong-typed) proposed fix that breaks the replay is simply not a valid fix
        cf = run_app(app, run.metadata.get("params", {}),
                     fault=fault_from_spec(run.metadata.get("fault_spec")),
                     overrides={call_id: fix_value}, seed=run.metadata.get("seed", 0))
    except Exception:
        return False
    return cf.outcome == Outcome.SUCCESS


class NonOracleCounterfactualAttributor(Attributor):
    """Practical, non-oracle counterfactual: detect inconsistent steps, then *verify*
    each (earliest first) by injecting its re-derived fix and replaying. Returns the
    earliest step whose fix flips failure->success. No oracle, no training; the only
    cost is a few replays for the candidates the detector flags."""
    name = "nonoracle_cf"

    def __init__(self, strict: bool = False):
        self.checker = ConsistencyChecker(use_outlier=not strict)

    def attribute(self, run: Run) -> Attribution:
        from ..corpus.agents import get_call_id
        t0 = time.time()
        flagged = [r for r in self.checker.violations(run)
                   if r["checkable"] and not r["consistent"]]
        chosen, extra = None, 0
        for rec in flagged:  # earliest first
            ev = rec["event"]
            cid, fix = get_call_id(ev), rec["expected"]
            if fix is not None and cid is not None:
                extra += 1
                if verify_fix(run, cid, fix):
                    chosen = ev
                    break
            elif chosen is None:
                chosen = ev  # unverifiable (e.g. outlier w/o a re-derived fix); trust detector
        if chosen is None and flagged:
            chosen = flagged[0]["event"]
        return Attribution(
            run_id=run.run_id, method=self.name,
            predicted_agent=chosen.agent if chosen else None,
            predicted_event_id=chosen.id if chosen else None,
            predicted_step_index=chosen.step_index if chosen else None,
            overhead_s=time.time() - t0, extra_runs=extra,
        )
