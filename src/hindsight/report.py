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
from typing import Any, Dict

from .attribution.nonoracle import ConsistencyAttributor, verify_fix
from .corpus.agents import get_call_id
from .replay import replay
from .schema import Run


def failure_report(run: Run, verify: bool = True) -> Dict[str, Any]:
    diag = ConsistencyAttributor().diagnose(run)

    # deterministic replay
    rep: Dict[str, Any] = {}
    try:
        rr = replay(run)
        rep = {"determinism": round(rr.determinism, 4), "outcome_reproduced": rr.outcome_match,
               "model_calls": rr.n_llm_calls, "cache_hits": rr.hits}
    except Exception as e:  # pragma: no cover - replay needs app metadata
        rep = {"error": str(e)}

    # counterfactual verification of the suggested fix
    verified = None
    if verify and diag.get("suggested_fix") is not None and diag.get("decisive_event_id"):
        ev = next((e for e in run.ordered() if e.id == diag["decisive_event_id"]), None)
        if ev is not None:
            verified = verify_fix(run, get_call_id(ev), diag["suggested_fix"])

    report = {
        "run_id": run.run_id,
        "task": run.task,
        "outcome": run.outcome.value,
        "final_output": run.final_output,
        "expected_output": run.expected_output,
        "replay": rep,
        "root_cause": {
            "method": "non-oracle consistency + counterfactual verification",
            "culprit_agent": diag.get("culprit_agent"),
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
        "## Deterministic replay",
        f"- determinism: **{rep.get('determinism', 'n/a')}** "
        f"({rep.get('model_calls', '?')} model calls, {rep.get('cache_hits', '?')} cache hits)",
        f"- outcome reproduced: **{rep.get('outcome_reproduced', 'n/a')}**",
        "",
        "## Root cause (non-oracle)",
        f"- **culprit agent:** `{rc['culprit_agent']}`  (step {rc['decisive_step_index']})",
        f"- **why:** {rc['reason']}",
        f"- **observed output:** `{rc['observed_output']}`",
        f"- **suggested fix:** `{rc['suggested_fix']}`",
        f"- **fix verified by counterfactual replay:** **{rc['fix_flips_outcome']}**",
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
    import os
    os.makedirs(out_dir, exist_ok=True)
    report = failure_report(run, verify=verify)
    jpath = os.path.join(out_dir, f"{run.run_id}.report.json")
    mpath = os.path.join(out_dir, f"{run.run_id}.report.md")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    with open(mpath, "w", encoding="utf-8") as f:
        f.write(render_markdown(report))
    return {"json": jpath, "markdown": mpath}
