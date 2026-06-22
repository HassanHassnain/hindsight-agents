"""Non-oracle debugging workflow, end to end (offline, zero API cost).

    python examples/nonoracle_debug.py

Records a failing multi-agent run, replays it deterministically, finds the root
cause WITHOUT an oracle or any training (trace-internal consistency), proposes a
fix, verifies the fix by replaying it, and prints a failure report.
"""

from hindsight.attribution import ConsistencyAttributor
from hindsight.attribution.nonoracle import verify_fix
from hindsight.corpus import generate
from hindsight.corpus.agents import get_call_id
from hindsight.replay import replay
from hindsight.report import render_markdown, failure_report

# 1) a labeled failing run from the 5-agent demo app
runs = generate(12, seed=1)
diag = ConsistencyAttributor()
run = next(r for r in runs if diag.diagnose(r).get("suggested_fix") is not None)

# 2) deterministic time-travel replay
rr = replay(run)
print(f"replay determinism = {rr.determinism:.3f}  (outcome reproduced: {rr.outcome_match})")

# 3) non-oracle root cause + suggested fix
d = diag.diagnose(run)
print(f"culprit: {d['culprit_agent']} @ step {d['decisive_step_index']}  — {d['reason']}")
print(f"suggested fix: {d['suggested_fix']}")

# 4) verify the fix by replaying it (counterfactual intervention)
ev = next(e for e in run.ordered() if e.id == d["decisive_event_id"])
print(f"fix flips outcome to success: {verify_fix(run, get_call_id(ev), d['suggested_fix'])}")

# 5) full reproducible report
print("\n" + render_markdown(failure_report(run)))
