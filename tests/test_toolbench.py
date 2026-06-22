"""Tests for the multi-tool benchmark + tool-verified / hybrid attribution."""

from collections import Counter

import hindsight.toolbench  # noqa: F401  (registers the tool_agent app)
from hindsight.attribution import LearnedAttributor
from hindsight.eval.splits import tool_holdout
from hindsight.replay import replay
from hindsight.toolbench import HybridAttributor, generate_toolbench, TB_FAULT_TYPES


def _agent_acc(attr, runs):
    return sum(attr.attribute(r).predicted_agent == r.ground_truth.culprit_agent
               for r in runs) / len(runs)


def test_generates_balanced_multifault_corpus():
    runs = generate_toolbench(60, seed=0)
    counts = Counter(r.ground_truth.fault_type for r in runs)
    assert set(counts) == set(TB_FAULT_TYPES)        # all 10 fault families present
    assert min(counts.values()) >= 4
    assert sum(len(r.events) for r in runs) / len(runs) > 8  # multi-step traces


def test_replay_is_deterministic():
    runs = generate_toolbench(20, seed=1)
    for r in runs[:8]:
        rr = replay(r)
        assert rr.determinism == 1.0 and rr.outcome_match


def test_hybrid_localizes_every_fault_family():
    runs = generate_toolbench(60, seed=2)
    hyb = HybridAttributor()
    assert _agent_acc(hyb, runs) == 1.0          # non-oracle covers all 10 families


def test_unseen_tool_robustness_beats_learned():
    """Non-oracle hybrid is robust to an unseen tool; the learned GBM is not."""
    runs = generate_toolbench(300, seed=3)
    train, test = tool_holdout(runs, "code")
    assert test and train
    gbm = LearnedAttributor(model="gbm", feature_set="all").fit(train)
    assert _agent_acc(HybridAttributor(), test) >= 0.95
    assert _agent_acc(gbm, test) < _agent_acc(HybridAttributor(), test)  # learned collapses


def test_verified_fix_flips_outcome():
    runs = generate_toolbench(30, seed=4)
    hyb = HybridAttributor()
    verified = sum(1 for r in runs if hyb.diagnose(r).get("fix_flips_outcome"))
    assert verified >= int(0.9 * len(runs))      # proposed fixes actually repair the run
