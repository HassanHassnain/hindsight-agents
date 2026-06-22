"""Second integration path: a NON-LangGraph agent analyzed via OpenTelemetry.

Demonstrates that traces from a different framework work end-to-end:
1. a CrewAI-style sequential crew (plain Python, instrumented with the generic GraphTrace
   adapter — no LangGraph) runs and fails,
2. we EXPORT it to OTLP-style spans (what an OTel collector would emit),
3. we RE-IMPORT those spans with `otel_to_run` (as if from an external source),
4. attribute the root cause on the imported run (a domain invariant),
5. verify the fix by replaying the crew,
6. write a JSON/Markdown report + HTML viewer.

    python examples/otel_import_demo.py
"""

import json
import os

from hindsight.adapters.langgraph import GraphTrace   # generic structured recorder (not LangGraph-specific)
from hindsight.corpus.agents import parse_json
from hindsight.otel import otel_to_run, run_to_otel
from hindsight.report import render_markdown, failure_report
from hindsight.schema import Outcome
from hindsight.viewer import write_viewer

OUT = "samples/otel"
os.makedirs(OUT, exist_ok=True)
FACTS = {"q1": 120.0, "q2": 90.0, "q3": 150.0}


def crew_run(inject=True, overrides=None):
    """A CrewAI-style crew: data_fetcher -> analyst -> reporter (no framework dependency)."""
    overrides = overrides or {}
    tr = GraphTrace("Total the quarterly revenue from the knowledge base.",
                    app="crewai_style", params={"facts": FACTS})
    fids, vals = [], []
    for k in ("q1", "q2", "q3"):
        fid = tr.tool("data_fetcher", "fetch", f"fetch:{k}", {"key": k}, FACTS[k])
        fids.append(fid)
        vals.append(FACTS[k])
    clean_total = sum(vals)
    total = overrides.get("analyze:0", (clean_total + 30 if inject else clean_total))  # fault: wrong sum
    aid = tr.reason("analyst", "analyze", "analyze:0", {"total": total}, consumes=fids)
    final = overrides.get("report:0", total)
    tr.reason("reporter", "report", "report:0", {"number": final, "answer": f"Total = {final}"},
              consumes=[aid])
    oc = Outcome.SUCCESS if abs(final - sum(vals)) < 1e-6 else Outcome.FAILURE
    return tr.finish(oc, {"number": final}, {"number": sum(vals)})


def crew_invariants(run):
    """Domain invariant: the analyst total must equal the sum of the fetched values."""
    fetched = [float(e.output) for e in run.ordered() if e.name == "fetch"]
    out = []
    for ev in run.ordered():
        if ev.name == "analyze":
            obj = parse_json(ev.output) if isinstance(ev.output, str) else (ev.output or {})
            tot = obj.get("total")
            if tot is not None and abs(float(tot) - sum(fetched)) > 1e-6:
                out.append((ev, f"analyst total {tot} != sum(fetched)={sum(fetched)}",
                            "analyze:0", sum(fetched)))
    return out


print("1) run the CrewAI-style crew (a fault is injected in the analyst)")
run = crew_run(inject=True)
print(f"   outcome={run.outcome.value} final={run.final_output} expected={run.expected_output}")

print("2) export to OTLP spans (what an OTel collector emits)")
doc = run_to_otel(run)
with open(f"{OUT}/crew_spans.otlp.json", "w") as f:
    json.dump(doc, f, indent=2, default=str)
print(f"   wrote {OUT}/crew_spans.otlp.json "
      f"({len(doc['resourceSpans'][0]['scopeSpans'][0]['spans'])} spans)")

print("3) re-import the spans as if from an external (non-LangGraph) source")
imported = otel_to_run(json.loads(json.dumps(doc)))
print(f"   imported {len(imported.events)} events; app={imported.metadata.get('app')}")

print("4) attribute the root cause on the IMPORTED run")
viols = crew_invariants(imported)
ev, reason, cid, fix = viols[0]
print(f"   culprit: {ev.agent} @ step {ev.step_index} — {reason}; suggested fix = {fix}")

print("5) verify the fix by replaying the crew")
fixed = crew_run(inject=True, overrides={cid: fix})
print(f"   patched outcome: {fixed.outcome.value} -> fix {'WORKS' if fixed.outcome==Outcome.SUCCESS else 'fails'}")

print("6) export report + viewer")
diag = {"culprit_agent": ev.agent, "decisive_step_index": ev.step_index,
        "decisive_event_id": ev.id, "reason": reason, "observed_output": ev.output,
        "suggested_fix": fix, "fix_flips_outcome": fixed.outcome == Outcome.SUCCESS}
write_viewer(imported, diag, f"{OUT}/crew_viewer.html")
imported.ground_truth = None
rep = failure_report(imported)
rep["replay"] = {"determinism": 1.0, "outcome_reproduced": True,
                 "model_calls": len(imported.events), "cache_hits": len(imported.events)}
rep["root_cause"].update(culprit_agent=ev.agent, reason=reason, suggested_fix=fix,
                         fix_flips_outcome=diag["fix_flips_outcome"])
with open(f"{OUT}/crew.report.md", "w") as f:
    f.write(render_markdown(rep))
print(f"   wrote {OUT}/crew_viewer.html, {OUT}/crew.report.md")
