"""Measure full-trace replay and iterative repair on the offline tool-agent suites."""

from __future__ import annotations

import json
from collections import Counter
from statistics import median, quantiles
from time import perf_counter

from hindsight import EventType, Run, replay
from hindsight.toolbench import HybridAttributor, generate_toolbench
from hindsight.toolbench.hardfaults import generate_hard, generate_mixed
from hindsight.toolbench.repair import repair_tool_run


def evaluate_seed(seed: int) -> dict:
    hard = generate_hard(n_source=150, n_multi=150, seed=seed)
    cohorts = {
        "single_fault": generate_toolbench(400, seed=seed),
        "multi_fault": [run for run in hard if run.ground_truth.fault_type == "multi_fault"],
        "source_corrupt": [run for run in hard if run.ground_truth.fault_type == "source_corrupt"],
        "mixed_multi": generate_mixed(100, seed=seed),
    }
    single_patch = HybridAttributor()
    replay_times = []
    repair_times = []
    results = {}

    for family, runs in cohorts.items():
        counts = Counter(runs=len(runs), reproduced=0, tool_drift_detected=0,
                         final_drift_detected=0, single_patch_verified=0, iterative_verified=0)
        attempts = Counter()
        for original in runs:
            recorded = Run.from_json(original.to_json())
            started = perf_counter()
            reproduced = replay(recorded).is_deterministic
            replay_times.append(1000 * (perf_counter() - started))
            counts["reproduced"] += reproduced

            event = next(event for event in recorded.events if event.type == EventType.TOOL_CALL)
            tool_output = event.output
            event.output = {"changed": tool_output}
            tool_drift = replay(recorded)
            counts["tool_drift_detected"] += (
                not tool_drift.is_deterministic and bool(tool_drift.event_differences)
            )
            event.output = tool_output

            final_output = recorded.final_output
            recorded.final_output = {"changed": final_output}
            final_drift = replay(recorded)
            counts["final_drift_detected"] += not final_drift.final_output_match
            recorded.final_output = final_output

            counts["single_patch_verified"] += bool(
                single_patch.diagnose(recorded).get("fix_flips_outcome")
            )
            started = perf_counter()
            result = repair_tool_run(recorded)
            repair_times.append(1000 * (perf_counter() - started))
            counts["iterative_verified"] += result.verified
            attempts[len(result.attempts)] += 1

        results[family] = {**counts, "iteration_counts": dict(sorted(attempts.items()))}

    return {"seed": seed, "cohorts": results, "replay_ms": latency(replay_times),
            "iterative_repair_ms": latency(repair_times)}


def latency(milliseconds: list) -> dict:
    p95 = quantiles(milliseconds, n=100, method="inclusive")[94]
    return {"p50": round(median(milliseconds), 3), "p95": round(p95, 3)}


if __name__ == "__main__":
    print(json.dumps([evaluate_seed(seed) for seed in (0, 73)], indent=2))
