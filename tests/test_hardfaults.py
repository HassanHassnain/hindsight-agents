"""Tests that the system HONESTLY fails where it should (no suspicious perfection)."""

import hindsight.toolbench  # noqa: F401
from hindsight.attribution import CounterfactualAttributor
from hindsight.toolbench import HybridAttributor
from hindsight.toolbench.hardfaults import DataOracleAttributor, generate_hard


def _runs():
    rs = generate_hard(n_source=15, n_multi=15, seed=0)
    return ([r for r in rs if r.ground_truth.fault_type == "source_corrupt"],
            [r for r in rs if r.ground_truth.fault_type == "multi_fault"])


def _agent_acc(attr, rs):
    return sum(attr.attribute(r).predicted_agent == r.ground_truth.culprit_agent for r in rs) / len(rs)


def test_source_corrupt_defeats_all_trace_methods():
    src, _ = _runs()
    assert src
    # the trace is internally consistent -> non-oracle AND the oracle counterfactual both fail
    assert _agent_acc(HybridAttributor(), src) == 0.0
    assert _agent_acc(CounterfactualAttributor(), src) == 0.0
    # only a data oracle (holding ground-truth data) can catch it
    assert _agent_acc(DataOracleAttributor(), src) >= 0.9


def test_multifault_detection_recall_high_but_single_fix_fails():
    _, mf = _runs()
    assert mf
    hyb = HybridAttributor()
    # detection: both faults should appear in the top-3 ranked candidates
    recall = 0.0
    for r in mf:
        true_ids = {c["event_id"] for c in r.metadata["all_culprits"]}
        ranked = {e.id for e in hyb.rank_events(r)[:3]}
        recall += len(ranked & true_ids) / len(true_ids)
    assert recall / len(mf) >= 0.9
    # but a SINGLE verified fix cannot repair a two-fault run
    flipped = sum(1 for r in mf if hyb.diagnose(r).get("fix_flips_outcome"))
    assert flipped / len(mf) <= 0.2
