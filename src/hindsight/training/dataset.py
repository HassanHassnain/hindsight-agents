"""Dataset builders for the GPU-tier models.

* GNN: just the labeled runs (the GNN featurizes graphs itself).
* LM tracer: serialize each trace into a (prompt, completion) pair so a small
  instruction model can be fine-tuned to emit the culprit agent + decisive step.
"""

from __future__ import annotations

import json
from typing import Dict, List

from ..schema import Run, load_runs


def load_corpus(path: str) -> List[Run]:
    return load_runs(path)


def trace_to_text(run: Run, max_chars: int = 6000) -> str:
    lines = [f"TASK: {run.task}", f"AGENTS: {', '.join(run.agents)}",
             f"FINAL: {run.final_output}", "TRACE:"]
    for ev in run.ordered():
        out = str(ev.output)
        if len(out) > 240:
            out = out[:240] + "..."
        lines.append(f"[{ev.step_index}] {ev.agent}/{ev.name} ({ev.type.value}): {out}")
    text = "\n".join(lines)[:max_chars]
    return (
        "You are a failure attributor for multi-agent systems. Given the trace, "
        "identify the culprit agent and the decisive error step.\n\n"
        f"{text}\n\n"
        'Answer ONLY as JSON: {"culprit_agent": "<agent>", "decisive_step_index": <int>}'
    )


def target_text(run: Run) -> str:
    gt = run.ground_truth
    return json.dumps({
        "culprit_agent": gt.culprit_agent if gt else None,
        "decisive_step_index": gt.decisive_step_index if gt else None,
    })


def build_tracer_jsonl(runs: List[Run], out_path: str) -> int:
    n = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for run in runs:
            if not run.ground_truth:
                continue
            rec: Dict[str, str] = {"prompt": trace_to_text(run), "completion": target_text(run)}
            f.write(json.dumps(rec) + "\n")
            n += 1
    return n
