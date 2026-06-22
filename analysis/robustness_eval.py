"""Scenario-shift and noisy-trace robustness (rounds out the eval matrix)."""
from __future__ import annotations

import sys

from hindsight.attribution import (
    ConsistencyAttributor, CounterfactualAttributor, LearnedAttributor)
from hindsight.eval.harness import stratified_split
from hindsight.eval.metrics import score
from hindsight.eval.splits import inject_distractors, scenario_holdout
from hindsight.training.dataset import load_corpus

CORPUS = sys.argv[1] if len(sys.argv) > 1 else "data/corpus/corpus_5k.jsonl"
runs = load_corpus(CORPUS)


def acc(attr, test):
    return score(attr.name, attr.attribute_many(test), test)


print(f"corpus={CORPUS} n={len(runs)}")

print("\n===== SCENARIO/ENTITY holdout: test on runs mentioning E00..E09 =====")
hold = {f"E0{i}" for i in range(10)}
tr, te = scenario_holdout(runs, hold)
gbm = LearnedAttributor(model="gbm", feature_set="all").fit(tr)
print(f"  (train={len(tr)} test={len(te)})")
for a in (CounterfactualAttributor(), ConsistencyAttributor(strict=True),
          ConsistencyAttributor(), gbm):
    s = acc(a, te)
    print(f"  {a.name:<26}{s.agent_acc:>8.3f}{s.step_acc:>8.3f}")

print("\n===== NOISY TRACES: k irrelevant successful steps injected into the test set =====")
tr, te = stratified_split(runs, train_frac=0.6, seed=0)
gbm = LearnedAttributor(model="gbm", feature_set="all").fit(tr)
print(f"  {'k_distractors':<16}{'consistency':>12}{'consistency_strict':>20}{'learned_gbm':>13}")
for k in (0, 3, 6):
    noisy = [inject_distractors(r, k=k, seed=1) for r in te]
    c = acc(ConsistencyAttributor(), noisy).agent_acc
    cs = acc(ConsistencyAttributor(strict=True), noisy).agent_acc
    g = acc(gbm, noisy).agent_acc
    print(f"  {k:<16}{c:>12.3f}{cs:>20.3f}{g:>13.3f}")
