"""Hard suite: honest per-fault-type breakdown incl. families the system MUST miss.

Mixes the 10 in-trace-detectable fault families with `source_corrupt` (knowledge-base
fault — undetectable from the trace, even by the oracle counterfactual) and `multi_fault`
(two independent bugs). Produces a per-family localization table (the believable curve)
plus verified-fix and multi-fault metrics. Numbers are SUPPOSED to drop here.
"""
from __future__ import annotations

import sys
from collections import defaultdict

import hindsight.toolbench as tb  # noqa: F401
from hindsight.attribution import CounterfactualAttributor, HeuristicAttributor, LearnedAttributor
from hindsight.toolbench import HybridAttributor, ToolConsistencyAttributor, ToolVerifiedAttributor
from hindsight.toolbench.hardfaults import DataOracleAttributor, generate_hard
from hindsight.toolbench import generate_toolbench
from hindsight.eval.harness import stratified_split

SEED = 0
easy = generate_toolbench(int(sys.argv[1]) if len(sys.argv) > 1 else 400, seed=SEED)
hard = generate_hard(n_source=150, n_multi=150, seed=SEED)
runs = easy + hard
train, _ = stratified_split(generate_toolbench(400, seed=99), 0.8, 0)  # GBM train (disjoint)
print(f"suite: easy={len(easy)} source_corrupt={sum(r.ground_truth.fault_type=='source_corrupt' for r in hard)} "
      f"multi_fault={sum(r.ground_truth.fault_type=='multi_fault' for r in hard)}")

gbm = LearnedAttributor(model="gbm", feature_set="all").fit(train)
METHODS = [("heuristic_first", HeuristicAttributor("first")), ("learned_gbm", gbm),
           ("consistency", ToolConsistencyAttributor()), ("tool_verified", ToolVerifiedAttributor()),
           ("hybrid", HybridAttributor()), ("oracle_CF", CounterfactualAttributor()),
           ("data_oracle", DataOracleAttributor())]

# per-fault-type agent accuracy
by_ft = defaultdict(list)
for r in runs:
    by_ft[r.ground_truth.fault_type].append(r)
fts = sorted(by_ft)

print("\n================= per-fault-type agent localization (top-1) =================")
hdr = f"{'fault_type':<22}{'n':>5}" + "".join(f"{m[:9]:>10}" for m, _ in METHODS)
print(hdr)
print("-" * len(hdr))
for ft in fts:
    rs = by_ft[ft]
    row = f"{ft:<22}{len(rs):>5}"
    for _, a in METHODS:
        acc = sum(a.attribute(r).predicted_agent == r.ground_truth.culprit_agent for r in rs) / len(rs)
        row += f"{acc:>10.3f}"
    print(row)
# aggregate over the whole hard suite
print("-" * len(hdr))
agg = f"{'AGGREGATE':<22}{len(runs):>5}"
for _, a in METHODS:
    acc = sum(a.attribute(r).predicted_agent == r.ground_truth.culprit_agent for r in runs) / len(runs)
    agg += f"{acc:>10.3f}"
print(agg)

# verified-fix rate per family (hybrid)
print("\n================= hybrid verified-fix rate (does the fix actually repair it?) =================")
hyb = HybridAttributor()
for ft in fts:
    rs = by_ft[ft]
    vf = sum(1 for r in rs if hyb.diagnose(r).get("fix_flips_outcome")) / len(rs)
    print(f"  {ft:<22} verified-fix={vf:.3f}")

# multi-fault metrics
mf = by_ft.get("multi_fault", [])
if mf:
    top1 = recall = exact = 0
    for r in mf:
        true_ids = {c["event_id"] for c in r.metadata["all_culprits"]}
        first = sorted(r.metadata["all_culprits"], key=lambda c: c["step_index"])[0]["event_id"]
        ranked = [e.id for e in hyb.rank_events(r)]
        top1 += 1 if (ranked and ranked[0] == first) else 0
        recall += len(set(ranked[:3]) & true_ids) / len(true_ids)
        exact += 1 if set(ranked[:len(true_ids)]) == true_ids else 0
    n = len(mf)
    print(f"\nmulti_fault (n={n}): first-causal top-1={top1/n:.3f}  all-fault top-3 recall={recall/n:.3f}  "
          f"exact-match-all={exact/n:.3f}")
