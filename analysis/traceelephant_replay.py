"""TraceElephant reproducible-replay evaluation (the load-bearing research phase).

Audits replay feasibility across all 220 traces, runs the modes that DON'T need Docker
(heuristic / learned / error-evidence + applicability), and attempts the SWE-bench
tool-verified harness. If Docker is available, the harness can emit SWE-bench predictions
and call the official evaluator; otherwise this script reports the concrete blocker. No
fabricated replay numbers.
"""
from __future__ import annotations

import collections
import time

from hindsight.applicability import applicability
from hindsight.attribution import HeuristicAttributor, LearnedAttributor
from hindsight.eval.harness import stratified_split
from hindsight.eval.metrics import score
from hindsight.eval.swebench_harness import (
    blocker_classification, docker_available, error_evidence_attribution, to_swebench_prediction)
from hindsight.eval.traceelephant import COLLECTIONS, load_traceelephant

print("=" * 78)
print("1) FEASIBILITY AUDIT — all 220 TraceElephant traces")
print("=" * 78)
all_runs = []
for coll in COLLECTIONS:
    rs = load_traceelephant(coll)
    all_runs += [(coll, r) for r in rs]
print(f"loaded {len(all_runs)} traces. docker_available() = {docker_available()}")
repl = collections.Counter()
blk = collections.Counter()
for coll, r in all_runs:
    b = blocker_classification(r)
    repl["replayable_in_principle" if b["replayable_in_principle"] else "not_reproducible"] += 1
    for x in b["blockers_here"]:
        blk[x] += 1
print("replayable-in-principle (has a reproducible env):", dict(repl))
print("blockers (this host):", dict(blk))
# applicability across all
appl = collections.Counter()
for _, r in all_runs:
    a = applicability(r)
    appl[a["modes"]["counterfactual_replay"].split(" —")[0]] += 1
print("counterfactual_replay applicability (trace-derived):", dict(appl))

print("\n" + "=" * 78)
print("2) MODES RUNNABLE WITHOUT DOCKER — SWE-agent subset (trace-only)")
print("=" * 78)
swe = [r for c, r in all_runs if c == "swe-agent"]
for k in (5, 20, len(swe)):
    sub = swe[:k]
    t0 = time.time()
    rows = {}
    preds_by_method = {
        "heuristic_first": [HeuristicAttributor("first").attribute(r) for r in sub],
        "heuristic_last": [HeuristicAttributor("last").attribute(r) for r in sub],
        "error_evidence": [error_evidence_attribution(r) for r in sub],
    }
    for name, preds in preds_by_method.items():
        s = score(name, preds, sub)
        rows[name] = (s.agent_acc, s.step_acc)
    # learned GBM with a split if enough data
    if len(sub) >= 12:
        tr, te = stratified_split(sub, 0.6, 0)
        g = LearnedAttributor(model="gbm", feature_set="all").fit(tr)
        s = score("gbm", g.attribute_many(te), te)
        rows["learned_gbm"] = (s.agent_acc, s.step_acc)
    dt = (time.time() - t0) / max(1, len(sub))
    print(f"\n-- subset n={k} ({dt*1000:.1f} ms/trace) --")
    for m, (a, st) in rows.items():
        print(f"   {m:<16} agent={a:.3f} step={st:.3f}")

print("\n" + "=" * 78)
print("3) DISTINCTIVE MODES (tool-verified / counterfactual) — harness status")
print("=" * 78)
ready = [r for c, r in all_runs if c == "swe-agent"]
b0 = blocker_classification(ready[0])
print(f"swe-agent traces ready for verification: {len(ready)} "
      f"(replayable-in-principle; each maps to a SWE-bench instance)")
status = "READY (Docker available)" if not b0["blockers_here"] else f"BLOCKED — {b0['blockers_here']}"
print(f"status here: {status}")
print(f"sample lightweight prediction record: {to_swebench_prediction(ready[0])}")
print("prediction-generation command:")
print("   python -m hindsight.eval.swebench_harness --traces swe-agent "
      "--out data/swebench_trace_preds.jsonl --keep-going")
print("official SWE-bench tool-verified command for one trace:")
print(f"   {b0['tool_verified_command']}")
print("oracle-style counterfactual suppression command for one trace:")
print(f"   {b0['counterfactual_command']}")
if b0["blockers_here"]:
    print("\n=> This host can reconstruct actions, classify blockers, and run trace-only")
    print("   modes; the tool-verified test re-runs need Docker + SWE-bench images.")
else:
    print("\n=> Docker is available: the harness can reconstruct raw editor actions, emit")
    print("   model_patch records, and invoke the official SWE-bench evaluator.")
