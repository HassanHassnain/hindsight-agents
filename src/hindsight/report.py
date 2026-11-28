"""Reproducible failure reports — the user-facing debugging artifact.

For a recorded failing run, produce a structured report (JSON + Markdown) that a
developer can act on:

* deterministic-replay verification (did the run reproduce bit-for-bit?),
* non-oracle root-cause: culprit agent + decisive step + *why* (the violated
  invariant) + a **suggested fix**,
* counterfactual verification: does injecting the suggested fix flip the outcome?,
* the trace timeline,
* (when available) the ground-truth label, for evaluation.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from .attribution.nonoracle import ConsistencyAttributor, verify_fix
from .corpus.agents import get_call_id
from .replay import replay_check
from .schema import Outcome, Run


def failure_report(run: Run, verify: bool = True) -> Dict[str, Any]:
    method = "non-oracle consistency + counterfactual verification"
    repair = None
    verified = None
    if run.metadata.get("app") == "tool_agent":
        from .toolbench import HybridAttributor
        from .toolbench.repair import repair_tool_run

        method = "consistency + tool verification"
        diag = HybridAttributor(verify=False).diagnose(run)
        if verify:
            result = repair_tool_run(run)
            repair = result.summary()
            if result.attempts and result.attempts[0].step_index == diag.get("decisive_step_index"):
                first = result.attempts[0]
                verified = first.outcome == Outcome.SUCCESS.value and first.applied
    else:
        diag = ConsistencyAttributor().diagnose(run)
        if verify and diag.get("suggested_fix") is not None and diag.get("decisive_event_id"):
            event = run.event_by_id(diag["decisive_event_id"])
            if event is not None:
                verified = verify_fix(run, get_call_id(event), diag["suggested_fix"])

    rep = replay_check(run)
    if "outcome_match" in rep:
        rep["outcome_reproduced"] = rep["outcome_match"]

    report = {
        "run_id": run.run_id,
        "task": run.task,
        "outcome": run.outcome.value,
        "final_output": run.final_output,
        "expected_output": run.expected_output,
        "replay": rep,
        "root_cause": {
            "method": method,
            "culprit_agent": diag.get("culprit_agent"),
            "decisive_event_id": diag.get("decisive_event_id"),
            "decisive_step_index": diag.get("decisive_step_index"),
            "reason": diag.get("reason"),
            "observed_output": diag.get("observed_output"),
            "suggested_fix": diag.get("suggested_fix"),
            "fix_flips_outcome": verified,
        },
        "trace": [
            {"step": ev.step_index, "agent": ev.agent, "role": ev.name,
             "type": ev.type.value, "output": ev.output}
            for ev in run.ordered()
        ],
    }
    if repair is not None:
        report["repair"] = repair
    if run.ground_truth is not None:
        gt = run.ground_truth
        report["ground_truth"] = {
            "culprit_agent": gt.culprit_agent, "decisive_step_index": gt.decisive_step_index,
            "fault_type": gt.fault_type,
            "agent_correct": gt.culprit_agent == diag.get("culprit_agent"),
            "step_correct": gt.decisive_step_index == diag.get("decisive_step_index"),
        }
    return report


def render_markdown(report: Dict[str, Any]) -> str:
    rc = report["root_cause"]
    rep = report.get("replay", {})
    lines = [
        f"# Failure report — `{report['run_id']}`",
        f"**Task:** {report['task']}",
        f"**Outcome:** `{report['outcome']}`  (final={report['final_output']}, "
        f"expected={report['expected_output']})",
        "",
        "## Replay",
    ]
    if "error" in rep:
        lines.append(f"- Replay could not complete. {rep['error']}")
    else:
        calls = f"{rep.get('model_calls', '?')} recorded calls"
        if rep.get("cache_hits") is not None:
            calls += f", {rep['cache_hits']} cache hits"
        if rep.get("cache_misses") is not None:
            calls += f", {rep['cache_misses']} misses"
        outcome_match = rep.get("outcome_match", rep.get("outcome_reproduced", "n/a"))
        lines += [
            f"- Full trace reproduced **{rep.get('deterministic', 'n/a')}**",
            f"- Model output agreement **{rep.get('determinism', 'n/a')}** ({calls})",
            f"- Outcome reproduced **{outcome_match}**",
            f"- Final output reproduced **{rep.get('final_output_match', 'n/a')}**",
        ]
        if rep.get("expected_output_match") is False:
            lines.append("- The expected output changed.")
        for diff in rep.get("event_differences", [])[:10]:
            fields = ", ".join(diff["fields"])
            lines.append(f"- Recorded step {diff['recorded_step']}, "
                         f"replayed step {diff['replayed_step']} ({fields})")
    lines += [
        "", "## Root cause (non-oracle)",
        f"- **culprit agent:** `{rc['culprit_agent']}`  (step {rc['decisive_step_index']})",
        f"- **why:** {rc['reason']}",
        f"- **observed output:** `{rc['observed_output']}`",
        f"- **suggested fix:** `{rc['suggested_fix']}`",
        f"- First proposed patch flipped the outcome on its own **{rc['fix_flips_outcome']}**",
    ]
    repair = report.get("repair")
    if repair:
        lines += ["", "## Iterative repair", f"**{repair['status'].replace('_', ' ')}**"]
        if repair.get("error"):
            lines.append(repair["error"])
        for attempt in repair["attempts"]:
            lines.append(f"- `{attempt['call_id']}` → `{attempt['replacement']}` "
                         f"(replay outcome `{attempt['outcome']}`)")
            if attempt.get("error"):
                lines.append(f"  {attempt['error']}")
    lines += [
        "",
        "## Trace",
        "| step | agent | role | output |",
        "|---:|---|---|---|",
    ]
    for ev in report["trace"]:
        out = str(ev["output"])
        out = out[:80] + "…" if len(out) > 80 else out
        lines.append(f"| {ev['step']} | {ev['agent']} | {ev['role']} | `{out}` |")
    if "ground_truth" in report:
        gt = report["ground_truth"]
        verdict = "✅ MATCH" if gt["agent_correct"] and gt["step_correct"] else "❌ mismatch"
        lines += ["", "## Ground truth (evaluation only)",
                  f"- label: culprit=`{gt['culprit_agent']}` step={gt['decisive_step_index']} "
                  f"fault=`{gt['fault_type']}` → {verdict}"]
    return "\n".join(lines)


def write_report(run: Run, out_dir: str, verify: bool = True) -> Dict[str, str]:
    return write_report_files(failure_report(run, verify=verify), out_dir)


def write_report_files(
    report: Dict[str, Any], out_dir: str, *, stem: Optional[str] = None,
) -> Dict[str, str]:
    import os
    stem = report["run_id"] if stem is None else stem
    if stem in {"", ".", ".."} or os.path.basename(stem) != stem:
        raise ValueError("Report filename must be a single path component")
    os.makedirs(out_dir, exist_ok=True)
    jpath = os.path.join(out_dir, f"{stem}.report.json")
    mpath = os.path.join(out_dir, f"{stem}.report.md")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    with open(mpath, "w", encoding="utf-8") as f:
        f.write(render_markdown(report))
    return {"json": jpath, "markdown": mpath}
