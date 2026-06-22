"""Applicability detector — which Hindsight modes can run on a given trace?

The Who&When/TraceElephant work surfaced the central scoping rule: Hindsight's
distinctive non-oracle modes need either a **replayable environment/tools** or a
**checkable invariant**. This module inspects a recorded :class:`Run` and reports, as
JSON + Markdown, which modes apply and why — so a user can tell, before debugging,
whether they get the full counterfactual workflow or only the trace-only baselines.
"""

from __future__ import annotations

from typing import Any, Dict

from .graph.features import _parse_value
from .schema import EventType, Run

# apps the deterministic replay/counterfactual machinery can re-execute
_REPLAYABLE_APPS = {"research_pipeline", "tool_agent", "swebench"}


def applicability(run: Run) -> Dict[str, Any]:
    app = run.metadata.get("app")
    events = run.ordered()
    tool_events = [e for e in events if e.type == EventType.TOOL_CALL]
    has_tool_io = (
        bool(tool_events) and any((e.inputs or {}).get("args") for e in tool_events)
    ) or bool(run.metadata.get("tool_io_present"))

    val = {e.id: _parse_value(e.output) for e in events}
    numeric_outputs = sum(1 for v in val.values() if v is not None)
    has_dataflow = any(any(val.get(c) is not None for c in e.consumes)
                       for e in events if e.consumes)

    replayable = app in _REPLAYABLE_APPS
    checkable = has_dataflow or app in _REPLAYABLE_APPS or bool(run.metadata.get("checkable_invariant"))
    # source/env fault is *suspected* when the final output is wrong but no step is
    # internally inconsistent — only knowable after attribution, so we flag "possible".
    source_fault_possible = (not checkable) and run.outcome.value == "failure"

    def st(ok, why_no):
        return "applicable" if ok else f"N/A — {why_no}"

    modes = {
        "heuristic": "applicable (trace-only)",
        "llm_judge": "applicable (trace-only)",
        "learned": "applicable if a labeled train split exists (trace features)",
        "consistency": st(checkable, "no checkable invariant in this trace"),
        "tool_verified": st(replayable and has_tool_io, "tools not re-runnable from the trace"),
        "counterfactual_replay": st(replayable, "no replayable environment/tools"),
        "verified_fix": st(replayable, "cannot replay a patched step"),
        "human_in_loop_patch": "recommended (manual patch + replay)" if replayable
        else "advisory only (cannot auto-replay the patch)",
    }
    full = replayable and checkable
    rec = ("Full counterfactual + verified-fix workflow available."
           if full else
           "Trace-only attribution (heuristic / LLM-judge / learned). The distinctive "
           "non-oracle modes need replayable tools or a checkable invariant"
           + (" — and this looks like it could be a source/environment fault that no "
              "trace-based method can localize." if source_fault_possible else "."))
    return {
        "run_id": run.run_id, "app": app, "n_events": len(events), "outcome": run.outcome.value,
        "signals": {"tool_io_present": has_tool_io, "tools_replayable": replayable,
                    "checkable_invariants": checkable, "numeric_outputs": numeric_outputs,
                    "data_flow_present": has_dataflow,
                    "source_or_env_fault_possible": source_fault_possible},
        "modes": modes, "recommendation": rec,
    }


def render_markdown(report: Dict[str, Any]) -> str:
    s = report["signals"]
    lines = [f"# Applicability — `{report['run_id']}`  (app=`{report['app']}`, "
             f"{report['n_events']} events, outcome=`{report['outcome']}`)", "",
             "## Signals",
             f"- tool I/O present: **{s['tool_io_present']}**",
             f"- tools replayable: **{s['tools_replayable']}**",
             f"- checkable invariants: **{s['checkable_invariants']}**",
             f"- numeric outputs: {s['numeric_outputs']}  · data-flow: {s['data_flow_present']}",
             f"- source/env fault possible: **{s['source_or_env_fault_possible']}**", "",
             "## Modes", "| mode | status |", "|---|---|"]
    for m, status in report["modes"].items():
        lines.append(f"| `{m}` | {status} |")
    lines += ["", f"**Recommendation:** {report['recommendation']}"]
    return "\n".join(lines)
