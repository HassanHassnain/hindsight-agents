import asyncio
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from examples.ledger_replay import initialize_ledger, review_claim, sample_source, write_count
from hindsight import MockLLM, Outcome, Recorder, Run, dump_runs, replay
from hindsight.adapters import traced_tool
from hindsight.otel import otel_to_run, run_to_otel
from hindsight.replay import ReplayBoundaryError, replay_check


@pytest.fixture
def ledger_trace(tmp_path):
    ledger = tmp_path / "ledger.sqlite"
    initialize_ledger(ledger)
    run = review_claim(sample_source(3), MockLLM(), ledger=ledger)
    return ledger, Run.from_json(run.to_json())


def test_recorded_retry_works_with_the_database_gone(tmp_path, ledger_trace):
    ledger, trace = ledger_trace
    ledger.unlink()
    unavailable = tmp_path / "offline" / "ledger.sqlite"
    trace = otel_to_run(json.loads(json.dumps(run_to_otel(trace))))

    result = replay(trace, recorded_tools=True, runner=lambda run, provider: review_claim(
        run, provider, ledger=unavailable,
    ))

    assert result.is_deterministic
    assert result.recorded_tool_hits == 4
    assert result.replayed_run.events[3].error == "TimeoutError('writer temporarily unavailable')"
    assert not unavailable.exists()


@pytest.mark.parametrize(("change", "expected_step", "kind"), [
    ("arguments", 0, "tool_arguments_mismatch"),
    ("extra_tool", 2, "tool_call_mismatch"),
    ("model", 2, "model_request_mismatch"),
    ("missing_tool", 3, "missing_call"),
])
def test_replay_drift_points_to_first_boundary_without_writing(
    ledger_trace, change, expected_step, kind,
):
    ledger, trace = ledger_trace
    result = replay_check(trace, recorded_tools=True, runner=lambda run, provider: review_claim(
        run, provider, ledger=ledger, change=change,
    ))

    assert not result["deterministic"]
    assert result["boundary_error"]["kind"] == kind
    assert result["boundary_error"]["recorded_step"] == expected_step
    assert write_count(ledger) == 1


def test_unrecorded_tool_evidence_fails_before_invoking_runner(ledger_trace):
    _, trace = ledger_trace
    trace.events[0].metadata.clear()
    with pytest.raises(ReplayBoundaryError, match="unsupported_tool"):
        replay(trace, recorded_tools=True, runner=lambda *_: pytest.fail("runner was called"))


def test_live_model_fallback_is_rejected_before_invoking_runner(ledger_trace):
    _, trace = ledger_trace
    with pytest.raises(ValueError, match="requires recorded model responses"):
        replay(trace, fallback=MockLLM(), recorded_tools=True,
               runner=lambda *_: pytest.fail("runner was called"))


def test_even_a_swallowed_boundary_error_fails_the_check():
    trace = Run.create()
    trace.outcome = Outcome.SUCCESS

    def runner(_, provider):
        recorder = Recorder()

        @traced_tool(recorder)
        def new_tool():
            pytest.fail("unexpected tool body ran")

        try:
            new_tool()
        except RuntimeError:
            pass
        return recorder.finish(Outcome.SUCCESS)

    assert replay_check(trace, runner=runner, recorded_tools=True)["boundary_error"]["kind"] == (
        "tool_call_mismatch"
    )


def test_replay_preserves_repeated_values_and_isolates_mutable_results():
    effects = []

    def runner(_, provider):
        recorder = Recorder()

        @traced_tool(recorder)
        def next_result():
            effects.append(len(effects) + 1)
            return [effects[-1]]

        first = next_result()
        first.append(10)
        second = next_result()
        return recorder.finish(Outcome.SUCCESS, [first, second])

    trace = Run.from_json(runner(None, MockLLM()).to_json())
    for _ in range(2):
        result = replay(trace, recorded_tools=True, runner=runner)
        assert result.is_deterministic
        assert result.replayed_run.final_output == [[1, 10], [2]]
        assert trace.events[0].output == [1]
    assert effects == [1, 2]


def test_mutating_tools_keep_live_behavior_and_require_fresh_evidence():
    def runner(_, provider):
        recorder = Recorder()

        @traced_tool(recorder)
        def mutate(data):
            data.append(1)

        output = []
        mutate(output)
        return recorder.finish(Outcome.SUCCESS, output)

    trace = runner(None, MockLLM())
    assert trace.final_output == [1]
    with pytest.raises(ReplayBoundaryError, match="mutated"):
        replay(trace, recorded_tools=True, runner=runner)


def test_async_and_worker_thread_tools_can_use_the_same_recorded_boundary():
    effects = []

    def runner(_, provider):
        recorder = Recorder()

        @traced_tool(recorder)
        async def async_read():
            await asyncio.sleep(0)
            effects.append("async")
            return 10

        @traced_tool(recorder)
        def worker_read():
            effects.append("worker")
            return 20

        first = asyncio.run(async_read())
        with ThreadPoolExecutor(max_workers=1) as executor:
            second = executor.submit(worker_read).result()
        return recorder.finish(Outcome.SUCCESS, first + second)

    trace = runner(None, MockLLM())
    assert replay(trace, recorded_tools=True, runner=runner).is_deterministic
    assert effects == ["async", "worker"]


def test_recorded_tool_gate_runs_through_cli_and_exits_on_invalid_evidence(
    tmp_path, ledger_trace, monkeypatch,
):
    ledger, trace = ledger_trace
    fixture = tmp_path / "ledger.jsonl"
    dump_runs([trace], fixture)
    monkeypatch.setenv("HINDSIGHT_LEDGER_DB", str(tmp_path / "missing" / "ledger.sqlite"))
    root = Path(__file__).resolve().parents[1]
    command = [sys.executable, "-m", "hindsight.cli", "replay", "--recorded-tools", "--check",
               "--json", "--runner", "examples.ledger_replay:replay_workflow", "--run", str(fixture)]

    result = subprocess.run(command, cwd=root, capture_output=True, text=True, check=True)
    assert json.loads(result.stdout)[0]["recorded_tool_hits"] == 4
    trace.events[-1].metadata["tool_replay"]["error"] = {"type": "unavailable", "args": []}
    dump_runs([trace], fixture)

    result = subprocess.run(command, cwd=root, capture_output=True, text=True)
    assert result.returncode == 1
    assert json.loads(result.stdout)[0]["boundary_error"]["kind"] == "invalid_tool_recording"
    assert write_count(ledger) == 1
