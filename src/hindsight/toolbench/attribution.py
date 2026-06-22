"""Non-oracle attribution for the multi-tool benchmark.

Modes (kept clearly separate — see RESULTS.md):
* **B. ToolConsistencyAttributor** — re-derives each step from upstream OUTPUTS + the
  task (plan vs task, compute vs its inputs, synthesis vs computed). Catches reasoning
  faults (wrong op, dropped step, malformed args, bad synthesis).
* **C. ToolVerifiedAttributor** — RE-RUNS each tool on its recorded inputs and flags any
  whose output differs (stale retrieval, wrong search, bad calc/code, corrupt file/mem).
  This is the key non-oracle lever: the real tool is the verifier, so it is immune to
  fault-type / unseen-tool shift.
* **HybridAttributor** — runs both, takes the earliest flagged step, and (optionally)
  verifies the proposed fix by replay. Catches all 10 fault families, training-free.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from ..attribution.base import Attribution, Attributor
from ..attribution.nonoracle import verify_fix
from ..corpus.agents import compute_aggregate, get_call_id
from ..schema import Event, EventType, Run
from .app import TOOLS, _parse

_EPS = 1e-4


def _num(x) -> Optional[float]:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _task(run: Run):
    import re
    op = None
    m = re.search(r"Compute the (\w+) of", run.task or "")
    if m:
        op = m.group(1)
    ents = re.findall(r"\bE\d{2}\b", run.task or "")
    return op, ents


class ToolConsistencyAttributor(Attributor):
    name = "tool_consistency"

    def _violations(self, run: Run) -> List[Dict[str, Any]]:
        task_op, task_ents = _task(run)
        ordered = run.ordered()
        by_id = {e.id: e for e in ordered}
        plan_ev = next((e for e in ordered if e.name == "plan"), None)
        plan = _parse(plan_ev.output) if plan_ev else {}
        plan_op = plan.get("op", task_op)
        out = []
        for ev in ordered:
            rec = {"event": ev, "checkable": False, "consistent": True, "expected": None, "reason": ""}
            if ev.name == "plan":
                rec["checkable"] = True
                if task_op and plan.get("op") and plan["op"] != task_op:
                    rec.update(consistent=False, expected={**plan, "op": task_op},
                               reason=f"plan op '{plan['op']}' != task op '{task_op}'")
                elif task_ents and plan.get("entities") is not None and \
                        set(plan["entities"]) != set(task_ents):
                    rec.update(consistent=False,
                               expected={**plan, "entities": task_ents},
                               reason=f"plan entities {plan.get('entities')} != task {task_ents}")
            elif ev.name in ("calc", "code"):
                consumed = [_num(by_id[c].output) for c in ev.consumes if c in by_id]
                consumed = [c for c in consumed if c is not None]
                # memory:read output is a list -> pull it directly
                src = next((by_id[c].output for c in ev.consumes if c in by_id), None)
                vals = src if isinstance(src, list) else consumed
                v = _num(ev.output)
                if vals and v is not None:
                    rec["checkable"] = True
                    exp = compute_aggregate(plan_op, [float(x) for x in vals])
                    if abs(v - exp) > _EPS:
                        rec.update(consistent=False, expected=exp,
                                   reason=f"{ev.name} output {v} != {plan_op}(inputs)={exp}")
            elif ev.name == "synth" or ev.agent == "writer":
                consumed = [by_id[c].output for c in ev.consumes if c in by_id]
                src = _num(consumed[-1]) if consumed else None
                synth = _parse(ev.output) if isinstance(ev.output, str) else (ev.output or {})
                v = _num(synth.get("number")) if isinstance(synth, dict) else _num(ev.output)
                if src is not None and v is not None:
                    rec["checkable"] = True
                    if abs(v - src) > _EPS:
                        rec.update(consistent=False,
                                   expected={"number": src, "answer": f"The result is {src}."},
                                   reason=f"synthesis reported {v} but computed value is {src}")
            out.append(rec)
        return out

    def rank(self, run: Run) -> List[Dict[str, Any]]:
        return [r for r in self._violations(run) if r["checkable"] and not r["consistent"]]

    def attribute(self, run: Run) -> Attribution:
        t0 = time.time()
        flagged = self.rank(run)
        ev = flagged[0]["event"] if flagged else None
        return Attribution(run_id=run.run_id, method=self.name,
                           predicted_agent=ev.agent if ev else None,
                           predicted_event_id=ev.id if ev else None,
                           predicted_step_index=ev.step_index if ev else None,
                           overhead_s=time.time() - t0)


class ToolVerifiedAttributor(Attributor):
    """Re-run each tool on its recorded inputs; flag the earliest whose output differs."""
    name = "tool_verified"

    def _violations(self, run: Run) -> List[Dict[str, Any]]:
        params = run.metadata.get("params", {})
        doc, sdb = params.get("doc_store", {}), params.get("search_db", {})
        ordered = run.ordered()
        by_id = {e.id: e for e in ordered}
        out = []
        for ev in ordered:
            rec = {"event": ev, "checkable": False, "consistent": True, "expected": None, "reason": ""}
            if ev.type == EventType.TOOL_CALL:
                args = (ev.inputs or {}).get("args", {})
                name = ev.name
                expected = None
                if name in ("retrieve", "search"):
                    db = doc if name == "retrieve" else sdb
                    expected = db.get(args.get("key"))
                    expected = float(expected) if expected is not None else None
                elif name in ("calc", "code"):
                    vals = args.get("values") or []
                    expected = TOOLS[name](args.get("op"), [float(x) for x in vals]) if vals else None
                elif name == "memory" and args.get("op") == "read":
                    w = next((e for e in ordered if get_call_id(e) == "memory:write:0"), None)
                    expected = (w.inputs.get("args", {}).get("values") if w else None)
                elif name == "file" and args.get("op") == "read":
                    w = next((e for e in ordered if get_call_id(e) == "file:write:0"), None)
                    expected = _num(w.inputs.get("args", {}).get("value")) if w else None
                if expected is not None:
                    rec["checkable"] = True
                    obs = ev.output
                    same = (expected == obs if isinstance(expected, list)
                            else (_num(obs) is not None and abs(_num(obs) - float(expected)) < _EPS))
                    if not same:
                        rec.update(consistent=False, expected=expected,
                                   reason=f"tool '{name}' returned {obs}; re-run gives {expected}")
            out.append(rec)
            _ = by_id  # (kept for symmetry / future cross-checks)
        return out

    def rank(self, run: Run) -> List[Dict[str, Any]]:
        return [r for r in self._violations(run) if r["checkable"] and not r["consistent"]]

    def attribute(self, run: Run) -> Attribution:
        t0 = time.time()
        flagged = self.rank(run)
        ev = flagged[0]["event"] if flagged else None
        return Attribution(run_id=run.run_id, method=self.name,
                           predicted_agent=ev.agent if ev else None,
                           predicted_event_id=ev.id if ev else None,
                           predicted_step_index=ev.step_index if ev else None,
                           overhead_s=time.time() - t0)


class HybridAttributor(Attributor):
    """Consistency + tool-verification; earliest flagged step, with optional replay
    verification of the proposed fix. Training-free; covers all fault families."""
    name = "hybrid_nonoracle"

    def __init__(self, verify: bool = True):
        self.verify = verify
        self.cons = ToolConsistencyAttributor()
        self.tv = ToolVerifiedAttributor()

    def _ranked(self, run: Run) -> List[Dict[str, Any]]:
        flagged = self.cons.rank(run) + self.tv.rank(run)
        # earliest by step_index, dedup by event id
        seen, ranked = set(), []
        for r in sorted(flagged, key=lambda r: r["event"].step_index):
            if r["event"].id not in seen:
                seen.add(r["event"].id)
                ranked.append(r)
        return ranked

    def rank_events(self, run: Run) -> List[Event]:
        return [r["event"] for r in self._ranked(run)]

    def attribute(self, run: Run) -> Attribution:
        t0 = time.time()
        ranked = self._ranked(run)
        chosen, extra = None, 0
        if self.verify:
            for r in ranked:
                ev, fix = r["event"], r["expected"]
                cid = get_call_id(ev)
                if fix is not None and cid is not None:
                    extra += 1
                    if verify_fix(run, cid, fix):
                        chosen = r
                        break
            if chosen is None and ranked:
                chosen = ranked[0]
        else:
            chosen = ranked[0] if ranked else None
        ev = chosen["event"] if chosen else None
        return Attribution(run_id=run.run_id, method=self.name,
                           predicted_agent=ev.agent if ev else None,
                           predicted_event_id=ev.id if ev else None,
                           predicted_step_index=ev.step_index if ev else None,
                           overhead_s=time.time() - t0, extra_runs=extra)

    def diagnose(self, run: Run) -> Dict[str, Any]:
        ranked = self._ranked(run)
        if not ranked:
            return {"culprit_agent": None, "reason": "no inconsistency / tool mismatch found",
                    "suggested_fix": None}
        r = ranked[0]
        ev = r["event"]
        verified = None
        if r["expected"] is not None and get_call_id(ev) is not None:
            verified = verify_fix(run, get_call_id(ev), r["expected"])
        return {"culprit_agent": ev.agent, "decisive_step_index": ev.step_index,
                "decisive_event_id": ev.id, "reason": r["reason"],
                "observed_output": ev.output, "suggested_fix": r["expected"],
                "fix_flips_outcome": verified}
