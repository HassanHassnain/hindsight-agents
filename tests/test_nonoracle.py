"""Tests for the non-oracle (consistency) attribution + failure reports."""

from hindsight.attribution import ConsistencyAttributor, NonOracleCounterfactualAttributor
from hindsight.attribution.nonoracle import verify_fix
from hindsight.corpus import generate
from hindsight.corpus.agents import get_call_id
from hindsight.eval.splits import fault_type_holdout
from hindsight.report import failure_report, render_markdown


def _agent_acc(attr, runs):
    return sum(attr.attribute(r).predicted_agent == r.ground_truth.culprit_agent
               for r in runs) / len(runs)


def test_consistency_localizes_without_training():
    runs = generate(60, seed=3)
    # consistency (with outlier heuristic) catches all 6 fault types reasonably well
    assert _agent_acc(ConsistencyAttributor(), runs) >= 0.9


def test_strict_consistency_is_perfect_on_detectable_and_blind_on_source():
    runs = generate(120, seed=4)
    strict = ConsistencyAttributor(strict=True)
    detectable = [r for r in runs
                  if r.ground_truth.fault_type != "researcher_hallucination"]
    source = [r for r in runs
              if r.ground_truth.fault_type == "researcher_hallucination"]
    # in-trace contradictions are caught exactly; source-value faults are not (by design)
    assert _agent_acc(strict, detectable) == 1.0
    assert _agent_acc(strict, source) == 0.0


def test_consistency_robust_under_fault_type_holdout():
    """The headline: training-free consistency does NOT degrade on unseen agents."""
    runs = generate(300, seed=8)
    _, test = fault_type_holdout(runs, {"writer_misreport", "critic_overcorrect"})
    assert test  # the held-out set is non-empty
    assert _agent_acc(ConsistencyAttributor(strict=True), test) >= 0.95


def test_suggested_fix_is_verifiable():
    runs = generate(60, seed=2)
    diag = ConsistencyAttributor()
    checked = 0
    for r in runs:
        if r.ground_truth.fault_type == "researcher_hallucination":
            continue  # source fault: no re-derived fix
        d = diag.diagnose(r)
        if d.get("suggested_fix") is None:
            continue
        ev = next(e for e in r.ordered() if e.id == d["decisive_event_id"])
        assert verify_fix(r, get_call_id(ev), d["suggested_fix"]) is True
        checked += 1
    assert checked >= 5  # actually exercised the verification path


def test_nonoracle_cf_searches_and_localizes():
    runs = generate(24, seed=9)
    nocf = NonOracleCounterfactualAttributor()
    hits = 0
    for r in runs:
        a = nocf.attribute(r)
        hits += a.predicted_agent == r.ground_truth.culprit_agent
    assert hits >= int(0.9 * len(runs))


def test_failure_report_shape_and_match():
    runs = generate(12, seed=1)
    r = next(x for x in runs if x.ground_truth.fault_type == "calculator_error")
    rep = failure_report(r)
    assert rep["replay"]["determinism"] == 1.0
    assert rep["root_cause"]["culprit_agent"] == "calculator"
    assert rep["root_cause"]["fix_flips_outcome"] is True
    assert rep["ground_truth"]["agent_correct"] is True
    assert isinstance(render_markdown(rep), str) and "Failure report" in render_markdown(rep)
