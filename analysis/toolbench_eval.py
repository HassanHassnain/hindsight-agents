"""Multi-tool benchmark: OOD attribution + debugging-utility metrics.

Compares learned (GBM) vs non-oracle (consistency / tool-verified / hybrid) vs oracle
counterfactual across random + fault-type + unseen-tool + task-family + noisy splits,
and reports debugging-utility metrics, not just labels.
"""
from __future__ import annotations

import sys

import hindsight.toolbench as tb  # noqa: F401  (registers the tool_agent app)
from hindsight.attribution import CounterfactualAttributor, HeuristicAttributor, LearnedAttributor
from hindsight.toolbench import HybridAttributor, ToolConsistencyAttributor, ToolVerifiedAttributor
from hindsight.eval.harness import stratified_split
from hindsight.eval.metrics import score
from hindsight.eval.splits import (
    fault_type_holdout, inject_distractors, task_family_holdout, tool_holdout)
from hindsight.training.dataset import load_corpus

CORPUS = sys.argv[1] if len(sys.argv) > 1 else "data/corpus/toolbench_800.jsonl"
runs = load_corpus(CORPUS)


LABELS = ["first", "gbm", "consB", "toolC", "hyb_det", "HYBRID", "oracle"]


def methods(train):
    gbm = LearnedAttributor(model="gbm", feature_set="all")
    gbm.fit(train)
    return [
        HeuristicAttributor("first"),
        gbm,
        ToolConsistencyAttributor(),               # B: detection only
        ToolVerifiedAttributor(),                  # C: detection only
        HybridAttributor(verify=False),            # B∪C detection, NO replay
        HybridAttributor(verify=True),             # B∪C + replay-verified fix
        CounterfactualAttributor(),                # oracle upper bound
    ]


def agent_acc(attr, test):
    return score(attr.name, attr.attribute_many(test), test).agent_acc


print(f"corpus={CORPUS} n={len(runs)}")
print("cols: first=heuristic | gbm=learned | consB/toolC=non-oracle detection | "
      "hyb_det=B∪C detection(no replay) | HYBRID=+replay-verified fix | oracle=upper bound")

# ---- main matrix: agent-level accuracy (top-1) across splits ----
SPLITS = [("random", stratified_split(runs, 0.6, 0))]
for ft in ("calc_error", "synthesis_error", "retriever_stale"):
    SPLITS.append((f"holdout:{ft}", fault_type_holdout(runs, {ft})))
SPLITS.append(("holdout synth+file (2 agents)", fault_type_holdout(runs, {"synthesis_error", "file_corrupt"})))
for tool in ("code", "search"):
    SPLITS.append((f"UNSEEN-TOOL:{tool}", tool_holdout(runs, tool)))
SPLITS.append(("task-family op=min", task_family_holdout(runs, {"min"})))

print("\n================= agent-accuracy (top-1) matrix =================")
hdr = f"{'split':<30}" + "".join(f"{x:>8}" for x in LABELS)
print(hdr)
print("-" * len(hdr))
for name, (tr, te) in SPLITS:
    accs = [agent_acc(m, te) for m in methods(tr)]
    print(f"{name:<30}" + "".join(f"{a:>8.3f}" for a in accs))

# ---- noisy-trace robustness ----
print("\n================= noisy traces (k irrelevant successful steps) =================")
tr, te = stratified_split(runs, 0.6, 0)
gbm = LearnedAttributor(model="gbm", feature_set="all").fit(tr)
print(f"  {'k':<4}{'gbm':>8}{'hybrid':>8}")
for k in (0, 4):
    noisy = [inject_distractors(r, k=k, seed=1) for r in te]
    print(f"  {k:<4}{agent_acc(gbm, noisy):>8.3f}{agent_acc(HybridAttributor(), noisy):>8.3f}")

# ---- debugging-utility metrics (random + unseen-tool:code) ----
def debug_metrics(test, label):
    hyb = HybridAttributor()
    n = len(test)
    top1_a = top1_s = top3 = verified = false_acc = probes = 0
    for r in test:
        gt = r.ground_truth
        a = hyb.attribute(r)
        probes += a.extra_runs
        ag = a.predicted_agent == gt.culprit_agent
        st = a.predicted_event_id == gt.decisive_event_id
        top1_a += ag
        top1_s += st
        if a.predicted_agent is not None and not ag:
            false_acc += 1
        ranked = hyb.rank_events(r)[:3]
        top3 += any(e.id == gt.decisive_event_id for e in ranked)
        d = hyb.diagnose(r)
        verified += 1 if d.get("fix_flips_outcome") else 0
    print(f"\n[{label}] n={n}")
    print(f"  top-1 agent={top1_a/n:.3f}  top-1 step={top1_s/n:.3f}  top-3={top3/n:.3f}")
    print(f"  verified-fix rate={verified/n:.3f}  false-accusation rate={false_acc/n:.3f}  "
          f"probes/bug={probes/n:.2f}")

print("\n================= debugging-utility metrics (hybrid non-oracle) =================")
_, te_rand = stratified_split(runs, 0.6, 0)
debug_metrics(te_rand, "random split")
_, te_code = tool_holdout(runs, "code")
debug_metrics(te_code, "UNSEEN-TOOL: code")
