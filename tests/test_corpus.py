
from hindsight.corpus import FAULT_TYPES, generate, run_app
from hindsight.schema import Outcome


def test_generate_balanced_and_labeled():
    runs = generate(24, seed=1)
    assert len(runs) == 24
    for r in runs:
        assert r.outcome == Outcome.FAILURE
        assert r.ground_truth is not None
        assert r.ground_truth.culprit_agent
        assert r.ground_truth.decisive_event_id
    # all fault types represented
    seen = set(r.ground_truth.fault_type for r in runs)
    assert seen == set(FAULT_TYPES)


def test_clean_run_succeeds():
    # a run with no fault must succeed (task is well-posed)
    params = {"entities": ["E00", "E01", "E02"],
              "kb": {"E00": 10.0, "E01": 20.0, "E02": 30.0},
              "op": "sum", "question": "q"}
    run = run_app("research_pipeline", params, fault=None, seed=0)
    assert run.outcome == Outcome.SUCCESS
    assert run.final_output["number"] == 60.0
