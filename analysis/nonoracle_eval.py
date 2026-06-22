"""The headline comparison: non-oracle consistency vs learned vs oracle, across splits.

Shows that the training-free consistency-counterfactual stays strong under
distribution shift (it doesn't train, so it can't overfit fault types), while the
learned GBM collapses on unseen fault mechanisms/agents. The oracle counterfactual
is the upper bound; consistency is the practical, deployable non-oracle method.
"""
from __future__ import annotations

import sys

from hindsight.attribution import (
    ConsistencyAttributor, CounterfactualAttributor, LearnedAttributor)
from hindsight.eval.harness import stratified_split
from hindsight.eval.metrics import by_fault_type, score
from hindsight.eval.splits import fault_type_holdout, task_family_holdout
from hindsight.training.dataset import load_corpus

FAULTS = ['researcher_hallucination', 'planner_drop_step', 'planner_wrong_op',
          'calculator_error', 'writer_misreport', 'critic_overcorrect']
CORPUS = sys.argv[1] if len(sys.argv) > 1 else "data/corpus/corpus_5k.jsonl"
runs = load_corpus(CORPUS)


def methods():
    return [
        ("counterfactual(oracle)", CounterfactualAttributor()),
        ("consistency(non-oracle)", ConsistencyAttributor()),
        ("consistency_strict", ConsistencyAttributor(strict=True)),
        ("learned_gbm", LearnedAttributor(model="gbm", feature_set="all")),
    ]


def run(name, train, test, agent_only=False):
    print(f"\n--- {name}  (train={len(train)} test={len(test)}) ---")
    print(f"  {'method':<26}{'agent':>8}{'step':>8}{'extra/run':>11}")
    for mname, m in methods():
        if m.requires_training:
            m.fit(train)
        preds = m.attribute_many(test)
        s = score(mname, preds, test)
        print(f"  {mname:<26}{s.agent_acc:>8.3f}{s.step_acc:>8.3f}{s.avg_extra_runs:>11.2f}")


print(f"corpus={CORPUS} n={len(runs)}")

print("\n================= RANDOM split (in-distribution) =================")
tr, te = stratified_split(runs, train_frac=0.6, seed=0)
run("random 60/40", tr, te)
# per-fault-type accuracy of the non-oracle detector (shows the 5/6 + outlier story)
cons = ConsistencyAttributor()
print("\n  consistency per-fault-type (agent_acc):")
bf = by_fault_type(cons.attribute_many(te), te)
for ft in FAULTS:
    if ft in bf:
        print(f"    {ft:<26}{bf[ft]['agent_acc']:>7.3f}  (n={bf[ft]['n']})")

print("\n================= LOFO: leave-one-fault-type-out =================")
for ft in FAULTS:
    tr, te = fault_type_holdout(runs, {ft})
    run(f"holdout={ft}", tr, te)

print("\n================= 4->2: unseen culprit AGENTS (writer+critic) =================")
tr, te = fault_type_holdout(runs, {"writer_misreport", "critic_overcorrect"})
run("test={writer,critic}", tr, te)

print("\n================= task-family holdout: op=min =================")
tr, te = task_family_holdout(runs, {"min"})
run("test_op=min", tr, te)
