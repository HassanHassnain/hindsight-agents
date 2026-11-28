import json
import os
import subprocess
import sys
from pathlib import Path

from hindsight import EventType, Outcome, Recorder, Run, dump_runs
from hindsight.corpus import generate
from hindsight.providers.base import LLMProvider, LLMResponse
from hindsight.replay import replay


def test_replay_is_deterministic():
    runs = generate(24, seed=2)
    det = sum(1 for r in runs if replay(r).is_deterministic)
    assert det == len(runs)  # 100% reproduction on recorded runs


def test_replay_report_fields():
    run = generate(6, seed=3)[0]
    res = replay(run)
    assert res.determinism >= 0.999
    assert res.misses == 0
    assert res.outcome_match


class _Flaky(LLMProvider):
    """Stochastic provider: proves the cache (not the model) provides determinism."""
    name = "flaky"

    def __init__(self):
        self.calls = 0

    def complete(self, prompt, **kw):
        self.calls += 1
        return LLMResponse(text=f"noise-{self.calls}", model="flaky")


def test_determinization_layer_pins_responses():
    # Even with a flaky fallback, replay serves recorded outputs from the cache,
    # so the run reproduces exactly and the fallback is never consulted.
    run = generate(6, seed=4)[0]
    flaky = _Flaky()
    res = replay(run, fallback=flaky)
    assert res.is_deterministic
    assert flaky.calls == 0


def _workflow(recorded, provider, *, count=2, limit=64, surcharge=0):
    recorder = Recorder(recorded.task)
    model = recorder.wrap(provider)
    invoice_lines = [
        model.complete("Summarize the invoice line.", max_tokens=limit).text
        for _ in range(count)
    ]
    model_steps = [event.id for event in recorder.run.events]
    amount = 30 + surcharge
    recorder.tool("invoice_total", {"prices": (10, 20)}, amount, consumes=model_steps)
    return recorder.finish(Outcome.SUCCESS, {"lines": invoice_lines, "total": amount})


def test_custom_workflow_replays_repeated_requests_without_backend_keys():
    provider = _Flaky()
    recorded = Run.from_json(_workflow(Run.create("Review an invoice"), provider).to_json())
    result = replay(recorded, fallback=provider, runner=_workflow)

    assert result.is_deterministic
    assert result.replayed_run.final_output == {"lines": ["noise-1", "noise-2"], "total": 30}
    assert (result.hits, result.misses, provider.calls) == (2, 0, 2)


def test_replay_reads_legacy_provider_keys():
    recorded = generate(6, seed=12)[0]
    for event in recorded.events:
        event.metadata.pop("request_key", None)

    assert replay(Run.from_json(recorded.to_json())).is_deterministic


def test_replay_detects_tool_and_final_output_drift_with_perfect_model_agreement():
    recorded = _workflow(Run.create(), _Flaky())
    result = replay(recorded, runner=lambda run, model: _workflow(run, model, surcharge=5))

    assert result.determinism == 1.0
    assert result.outcome_match
    assert not result.final_output_match
    assert not result.is_deterministic
    assert result.event_differences[0].fields == ["output"]
    assert recorded.events[result.event_differences[0].recorded_step].type == EventType.TOOL_CALL


def test_replay_detects_changed_model_request_options_and_extra_occurrence():
    recorded = _workflow(Run.create(), _Flaky())
    changed = replay(recorded, runner=lambda run, model: _workflow(run, model, limit=128))
    extra = replay(recorded, runner=lambda run, model: _workflow(run, model, count=3))

    assert changed.misses == 2
    assert "model_request" in changed.event_differences[0].fields
    assert not changed.is_deterministic
    assert extra.misses == 1
    assert extra.n_replayed_llm_calls == 3
    assert extra.determinism == 2 / 3
    assert not extra.is_deterministic


def test_cli_checks_all_traces_and_supports_custom_runner(tmp_path):
    saved = tmp_path / "invoice.jsonl"
    drifted = tmp_path / "drifted.jsonl"
    original = _workflow(Run.create("Review invoices"), _Flaky())
    dump_runs([original], saved)
    modified = Run.from_json(original.to_json())
    modified.final_output["total"] += 5
    dump_runs([original, modified], drifted)
    tests_path = str(Path(__file__).resolve().parent)
    python_path = os.environ.get("PYTHONPATH")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (tests_path, python_path)))}
    command = [sys.executable, "-m", "hindsight.cli", "replay", "--check", "--json",
               "--runner", "test_replay:_workflow", "--run", str(saved)]

    passed = subprocess.run(command, env=env, capture_output=True, text=True, check=True)
    assert json.loads(passed.stdout)[0]["deterministic"]

    failed = subprocess.run(
        [*command, "--run", str(drifted)], env=env, capture_output=True, text=True,
    )
    assert failed.returncode == 1
    assert [row["deterministic"] for row in json.loads(failed.stdout)] == [True, True, False]
