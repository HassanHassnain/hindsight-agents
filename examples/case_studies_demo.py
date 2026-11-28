"""Realistic case-study suite: 4 non-toy agent workflows, full Hindsight loop.

    python examples/case_studies_demo.py

For each workflow: record a failing run -> deterministic replay -> non-oracle root cause
-> suggested fix -> verify the fix by replay -> write JSON/Markdown report + HTML viewer
into samples/casestudies/. Offline, zero API cost.
"""

import os

from hindsight.casestudies import SUITE, run_case
from hindsight.report import failure_report, write_report_files
from hindsight.viewer import write_viewer

OUT = "samples/casestudies"
os.makedirs(OUT, exist_ok=True)

print(f"{'workflow':<16}{'domain':<28}{'outcome':<9}{'det':>5}{'localized':>11}{'fix_ok':>8}")
print("-" * 90)
loc = vf = 0
for cs in SUITE:
    r = run_case(cs)
    loc += r["localized"]
    vf += r["fix_verified"]
    print(f"{r['name']:<16}{cs.task:<28}{r['outcome']:<9}{r['determinism']:>5.1f}"
          f"{str(r['localized']):>11}{str(r['fix_verified']):>8}")
    # export artifacts
    run = r["run"]
    diag = {"culprit_agent": r["predicted_agent"], "decisive_step_index": None,
            "decisive_event_id": r["diagnosis"].event_id if r["diagnosis"] else None,
            "reason": r["reason"], "observed_output": None,
            "suggested_fix": r["suggested_fix"], "fix_flips_outcome": r["fix_verified"]}
    write_viewer(run, diag, f"{OUT}/{cs.name}.html", replay=r["replay"])
    run.ground_truth = None
    rep = failure_report(run)
    rep["replay"] = r["replay"]
    rep["root_cause"].update(diag)
    write_report_files(rep, OUT, stem=cs.name)

print(f"\nlocalized {loc}/{len(SUITE)} | verified-fix {vf}/{len(SUITE)} | "
      f"artifacts -> {OUT}/")
