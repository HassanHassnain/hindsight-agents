"""Loader tests for the public Who&When benchmark (fixture-backed; no network needed)."""

import pytest

from hindsight.eval.metrics import score
from hindsight.eval.whoandwhen import _instance_to_run
from hindsight.attribution import HeuristicAttributor

# minimal fixture mirroring the real Who&When schema (both message styles)
_FIXTURE = {
    "question": "What is 2+2?",
    "ground_truth": "4",
    "is_correct": False,
    "mistake_agent": "Math_Expert",
    "mistake_step": "1",
    "mistake_reason": "added wrong",
    "history": [
        {"role": "assistant", "name": "Planner", "content": "delegate to Math_Expert"},
        {"role": "user", "name": "Math_Expert", "content": "2+2 = 5"},
        {"role": "user", "name": "Verifier", "content": "looks fine"},
    ],
}


def test_instance_to_run_maps_schema():
    r = _instance_to_run(_FIXTURE, "fix:1")
    assert len(r.events) == 3
    assert r.agents == ["Math_Expert", "Planner", "Verifier"]
    assert r.outcome.value == "failure"
    assert r.ground_truth.culprit_agent == "Math_Expert"
    assert r.ground_truth.decisive_step_index == 1
    assert r.ground_truth.decisive_event_id == "fix:1#1"
    # the decisive event really is the Math_Expert turn
    dec = next(e for e in r.ordered() if e.id == r.ground_truth.decisive_event_id)
    assert dec.agent == "Math_Expert"
    # no 'app' => replay/counterfactual correctly cannot run on it
    assert "app" not in r.metadata


def test_attribution_runs_on_imported_trace():
    r = _instance_to_run(_FIXTURE, "fix:2")
    a = HeuristicAttributor("first").attribute(r)   # a fair mode for logged traces
    assert a.predicted_agent in r.agents
    s = score("heuristic_first", [a], [r])
    assert 0.0 <= s.agent_acc <= 1.0


@pytest.mark.skipif(True, reason="network/dataset download — run manually: see analysis/whoandwhen_eval.py")
def test_load_real_whoandwhen():  # pragma: no cover
    from hindsight.eval.whoandwhen import load_whoandwhen
    runs = load_whoandwhen("algorithm", limit=5)
    assert runs and all(r.ground_truth.culprit_agent for r in runs)
