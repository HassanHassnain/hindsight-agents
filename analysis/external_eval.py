"""Unified external-benchmark eval: Who&When + TraceElephant, all fair modes.

CPU modes (heuristics + learned GBM with top-1/top-3) across every subset. The LLM-judge
(GPU) is run separately by analysis/whoandwhen_eval.py / a flag here. Only trace-only modes
are fair on these logged traces (consistency / tool-verified / counterfactual are N/A —
no replayable tools or checkable invariants; reported as such).
"""
from __future__ import annotations

from hindsight.attribution import HeuristicAttributor, LearnedAttributor
from hindsight.eval.harness import stratified_split
from hindsight.eval.metrics import score
from hindsight.eval.traceelephant import COLLECTIONS, load_traceelephant
from hindsight.eval.whoandwhen import load_whoandwhen


def top1(attr, runs):
    s = score("", attr.attribute_many(runs), runs)
    return s.agent_acc, s.step_acc


def gbm_eval(runs):
    if len(runs) < 12:
        return (None, None, None)
    tr, te = stratified_split(runs, train_frac=0.6, seed=0)
    g = LearnedAttributor(model="gbm", feature_set="all").fit(tr)
    preds = g.attribute_many(te)
    s = score("gbm", preds, te)
    by_id = {r.run_id: r for r in te}
    top3 = 0
    for p in preds:
        sc = p.agent_scores or {}
        top = sorted(sc, key=sc.get, reverse=True)[:3]
        top3 += by_id[p.run_id].ground_truth.culprit_agent in top
    return s.agent_acc, s.step_acc, top3 / len(te)


def coverage(runs):
    return sum(r.ground_truth.culprit_agent in r.agents for r in runs) / len(runs)


SUBSETS = []
for sp in ("algorithm", "handcrafted"):
    SUBSETS.append((f"Who&When/{sp}", load_whoandwhen(sp)))
for coll in COLLECTIONS:
    SUBSETS.append((f"TraceElephant/{coll}", load_traceelephant(coll)))

print(f"{'subset':<28}{'n':>4}{'cov':>6}{'first_a':>9}{'last_a':>8}{'gbm_a':>7}{'gbm_top3':>9}{'gbm_step':>9}")
print("-" * 88)
all_ww, all_te = [], []
for name, runs in SUBSETS:
    if not runs:
        continue
    (all_ww if name.startswith("Who") else all_te).extend(runs)
    fa, _ = top1(HeuristicAttributor("first"), runs)
    la, _ = top1(HeuristicAttributor("last"), runs)
    ga, gs, g3 = gbm_eval(runs)
    g = lambda x: f"{x:.3f}" if x is not None else "  —"  # noqa: E731
    print(f"{name:<28}{len(runs):>4}{coverage(runs):>6.2f}{fa:>9.3f}{la:>8.3f}"
          f"{g(ga):>7}{g(g3):>9}{g(gs):>9}")

print("-" * 88)
for label, pool in (("Who&When/COMBINED", all_ww), ("TraceElephant/COMBINED", all_te)):
    fa, _ = top1(HeuristicAttributor("first"), pool)
    ga, gs, g3 = gbm_eval(pool)
    print(f"{label:<28}{len(pool):>4}{coverage(pool):>6.2f}{fa:>9.3f}{'':>8}"
          f"{ga:>7.3f}{g3:>9.3f}{gs:>9.3f}")
print("\nUnsupported on all external (logged, non-replayable) traces: "
      "consistency / tool_verified / counterfactual / verified-fix (N/A).")
