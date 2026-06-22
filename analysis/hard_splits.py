"""Harder generalization splits (CPU methods).

Random stratified split puts every fault type in both train and test, so a model
can memorize per-type patterns. These splits forbid that:

* LOFO  - leave-one-fault-type-out: train on 5 types, test on the unseen 6th.
* 4->2  - train on {researcher, planner_drop, planner_wrong, calculator},
          test on {writer, critic} (unseen culprit AGENTS too).
* op    - task-family holdout: train on ops {sum,avg,max}, test on op {min}.

counterfactual is an oracle (no training) -> it's the control: if it stays ~1.0,
the task is solvable on the held-out set and any LEARNED drop is a generalization
gap, not an unsolvable test.
"""
from __future__ import annotations
import sys
import collections
import re
from hindsight.training.dataset import load_corpus
from hindsight.eval.metrics import score
from hindsight.attribution import LearnedAttributor, CounterfactualAttributor, HeuristicAttributor

FAULTS = ['researcher_hallucination', 'planner_drop_step', 'planner_wrong_op',
          'calculator_error', 'writer_misreport', 'critic_overcorrect']
CORPUS = sys.argv[1] if len(sys.argv) > 1 else "data/corpus/corpus_5k.jsonl"
runs = load_corpus(CORPUS)

def op_of(r):
    m = re.search(r"Compute the (\w+) of", r.task)
    return m.group(1) if m else "?"

def by_faults(test_faults):
    tr = [r for r in runs if r.ground_truth.fault_type not in test_faults]
    te = [r for r in runs if r.ground_truth.fault_type in test_faults]
    return tr, te

def by_ops(test_ops):
    tr = [r for r in runs if op_of(r) not in test_ops]
    te = [r for r in runs if op_of(r) in test_ops]
    return tr, te

def methods():
    return [("counterfactual", CounterfactualAttributor()),
            ("learned_gbm", LearnedAttributor(model="gbm", feature_set="all")),
            ("gbm_structural", LearnedAttributor(model="gbm", feature_set="structural")),
            ("heuristic_first", HeuristicAttributor("first"))]

def run_split(name, train, test):
    comp = collections.Counter(r.ground_truth.culprit_agent for r in test)
    print(f"\n--- {name}  (train={len(train)} test={len(test)}; test culprits={dict(comp)}) ---")
    print(f"  {'method':<18}{'agent':>8}{'step':>8}")
    for mname, m in methods():
        if m.requires_training:
            m.fit(train)
        preds = m.attribute_many(test)
        s = score(mname, preds, test)
        print(f"  {mname:<18}{s.agent_acc:>8.3f}{s.step_acc:>8.3f}")

print(f"corpus={CORPUS} n={len(runs)}")
print("\n========== LOFO: leave-one-fault-type-out ==========")
for ft in FAULTS:
    tr, te = by_faults({ft})
    run_split(f"holdout={ft}", tr, te)

print("\n========== 4->2: train A/B/C/D, test on UNSEEN E/F (writer+critic) ==========")
tr, te = by_faults({"writer_misreport", "critic_overcorrect"})
run_split("test={writer,critic}", tr, te)

print("\n========== task-family holdout: test on op=min (note: confounded w/ fault type) ==========")
tr, te = by_ops({"min"})
run_split("test_op=min", tr, te)
