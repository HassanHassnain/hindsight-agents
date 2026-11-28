"""Tests that the system HONESTLY fails where it should (no suspicious perfection)."""

import hindsight.toolbench  # noqa: F401
from hindsight.attribution import CounterfactualAttributor
from hindsight.report import failure_report, render_markdown
from hindsight.toolbench import HybridAttributor
from hindsight.toolbench.hardfaults import DataOracleAttributor, generate_hard, generate_mixed
from hindsight.toolbench.repair import repair_tool_run
from hindsight.viewer import build_trace_viewer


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


def test_iterative_repair_without_labels_and_with_bounded_attempts():
    _, multifault = _runs()
    for run in multifault:
        run.ground_truth = None
        for key in ("all_culprits", "fault_type", "fault_pair"):
            run.metadata.pop(key)
        limited = repair_tool_run(run, max_attempts=1)
        result = repair_tool_run(run)

        assert limited.status == "budget_exhausted"
        assert result.verified
        assert all(attempt.applied for attempt in result.attempts)
        assert [attempt.outcome for attempt in result.attempts] == ["failure", "success"]


def test_iterative_repair_abstains_on_corrupt_sources_and_drifted_baselines():
    source, multifault = _runs()
    for run in source + generate_mixed(15, seed=73):
        result = repair_tool_run(run)
        assert result.status == "unresolved"
        assert not result.verified

    drifted = multifault[0]
    drifted.final_output = {"number": -999}
    assert repair_tool_run(drifted).status == "baseline_diverged"


def test_report_and_viewer_show_iterative_verification():
    _, multifault = _runs()
    run = multifault[0]
    report = failure_report(run)
    assert report["replay"]["deterministic"]
    assert report["root_cause"]["fix_flips_outcome"] is False
    assert report["repair"]["verified"]
    assert "## Iterative repair" in render_markdown(report)
    html = build_trace_viewer(run, report["root_cause"], replay=report["replay"],
                              repair=report["repair"])
    assert "Trace reproduced" in html
    assert "Repair verified in 2 patch attempts" in html
