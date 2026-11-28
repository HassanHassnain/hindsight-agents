"""Tests for the realistic case-study suite and the OpenTelemetry round-trip."""

import json

import hindsight.toolbench  # noqa: F401
from hindsight import replay
from hindsight.casestudies import SUITE, run_case
from hindsight.otel import otel_to_run, run_to_otel
from hindsight.toolbench import HybridAttributor, generate_toolbench


def test_case_studies_full_loop():
    assert len(SUITE) >= 3
    for cs in SUITE:
        r = run_case(cs)
        assert r["outcome"] == "failure"            # the injected fault breaks the run
        assert r["determinism"] == 1.0              # replay reproduces the run
        assert r["localized"] is True               # root cause = the true culprit step
        assert r["fix_verified"] is True            # the proposed fix repairs it (verified by replay)


def test_otel_roundtrip_preserves_attribution():
    for ft in ("calc_error", "memory_stale", "synthesis_error"):
        r = next(x for x in generate_toolbench(60, seed=3) if x.ground_truth.fault_type == ft)
        doc = run_to_otel(r)
        r2 = otel_to_run(json.loads(json.dumps(doc)))   # serialize + import
        assert len(r2.events) == len(r.events)
        assert r2.metadata.get("app") == "tool_agent"
        a = HybridAttributor().attribute(r2)
        assert a.predicted_agent == r.ground_truth.culprit_agent


def test_otel_roundtrip_retains_strict_replay_evidence():
    for original in generate_toolbench(10, seed=7):
        restored = otel_to_run(json.loads(json.dumps(run_to_otel(original))))
        result = replay(restored)
        assert result.is_deterministic, result.summary()
