"""Tests for the applicability detector and the TraceElephant loader (no network)."""

import hindsight.toolbench  # noqa: F401
from hindsight.applicability import applicability, render_markdown
from hindsight.eval.traceelephant import _te_to_run
from hindsight.eval.whoandwhen import _instance_to_run
from hindsight.toolbench import generate_toolbench

_WW = {
    "question": "q", "ground_truth": "4", "mistake_agent": "Solver", "mistake_step": "1",
    "history": [{"role": "user", "name": "Planner", "content": "go"},
                {"role": "user", "name": "Solver", "content": "2+2=5"}],
}
_TE_MD = {"task_id": "t1", "task_instruction": "fix bug", "mistake_agent": "bash",
          "mistake_step": "2", "tests_status": {"FAIL_TO_PASS": []}}
_TE_STEPS = [{"step_id": 1, "agent_name": "str_replace_editor", "output": {"choices": [
                {"message": {"content": "viewing file"}}]}},
             {"step_id": 2, "agent_name": "bash", "output": {"choices": [
                {"message": {"content": "ran tests: 1 failed"}}]}}]


def test_applicability_distinguishes_replayable_vs_logged():
    tb = next(r for r in generate_toolbench(20, seed=1) if r.ground_truth.fault_type == "calc_error")
    a = applicability(tb)
    assert a["signals"]["tools_replayable"] and a["signals"]["checkable_invariants"]
    assert a["modes"]["counterfactual_replay"] == "applicable"
    assert "Full counterfactual" in a["recommendation"]
    assert isinstance(render_markdown(a), str)

    ww = _instance_to_run(_WW, "ww:1")
    b = applicability(ww)
    assert not b["signals"]["tools_replayable"]
    assert b["modes"]["consistency"].startswith("N/A")
    assert b["modes"]["counterfactual_replay"].startswith("N/A")
    assert b["modes"]["llm_judge"] == "applicable (trace-only)"


def test_traceelephant_loader_maps_schema():
    r = _te_to_run(_TE_MD, _TE_STEPS, "te:1")
    assert len(r.events) == 2
    assert r.agents == ["bash", "str_replace_editor"]
    assert r.ground_truth.culprit_agent == "bash"
    assert r.ground_truth.decisive_step_index == 1            # step_id 2 -> 0-based index 1
    assert r.ground_truth.decisive_event_id == "te:1#1"
    assert r.metadata["benchmark"] == "trace_elephant"
    assert "app" not in r.metadata                            # not replayable here
