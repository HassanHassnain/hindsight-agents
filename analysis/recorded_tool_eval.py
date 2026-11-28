"""Paired V1/V2 replay on 300 stateful SQLite-backed workflows."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import median, quantiles
from tempfile import TemporaryDirectory
from time import perf_counter

from examples.ledger_replay import initialize_ledger, review_claim, sample_source, write_count
from hindsight import EventType, MockLLM, dump_runs, load_runs
from hindsight.replay import replay_check

_DRIFT = {
    "arguments": "tool_arguments_mismatch",
    "extra_tool": "tool_call_mismatch",
    "model": "model_request_mismatch",
    "missing_tool": "missing_call",
}


def run_benchmark(count: int = 300) -> dict:
    with TemporaryDirectory(prefix="hindsight-tool-eval-") as directory:
        ledger = Path(directory) / "ledger.sqlite"
        unavailable = Path(directory) / "no-service" / "ledger.sqlite"
        trace_file = Path(directory) / "runs.jsonl"
        initialize_ledger(ledger)
        dump_runs(
            (review_claim(sample_source(i), MockLLM(), ledger=ledger) for i in range(count)),
            trace_file,
        )
        runs = load_runs(trace_file)

        def replay_batch(path, *, recorded_tools):
            writes_before = write_count(ledger)
            durations, reproduced = [], 0
            for run in runs:
                started = perf_counter()
                result = replay_check(
                    run, runner=lambda source, provider: review_claim(source, provider, ledger=path),
                    recorded_tools=recorded_tools,
                )
                durations.append(1000 * (perf_counter() - started))
                reproduced += result["deterministic"]
            return {
                "reproduced": reproduced, "writes": write_count(ledger) - writes_before,
                "p50_ms": round(median(durations), 3),
                "p95_ms": round(quantiles(durations, n=100, method="inclusive")[94], 3),
            }

        results = {
            "runs": len(runs),
            "recorded_boundaries": sum(
                event.type == EventType.TOOL_CALL for run in runs for event in run.events
            ),
            "recorded_tool_errors": sum(
                event.type == EventType.TOOL_CALL and event.failed
                for run in runs for event in run.events
            ),
            "v1_live_backend": replay_batch(ledger, recorded_tools=False),
            "v1_unavailable_backend": replay_batch(unavailable, recorded_tools=False),
            "v2_live_backend": replay_batch(ledger, recorded_tools=True),
            "v2_unavailable_backend": replay_batch(unavailable, recorded_tools=True),
        }

        writes_before = write_count(ledger)
        detected = Counter()
        for run in runs:
            for change, expected in _DRIFT.items():
                if change == "arguments" and run.metadata["params"]["team"] == "research":
                    continue
                result = replay_check(
                    run, recorded_tools=True,
                    runner=lambda source, provider: review_claim(
                        source, provider, ledger=ledger, change=change,
                    ),
                )
                detected[f"{change}_cases"] += 1
                detected[f"{change}_detected"] += result.get("boundary_error", {}).get("kind") == expected
        results["drift"] = dict(detected)
        results["drift_writes"] = write_count(ledger) - writes_before
        return results


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
