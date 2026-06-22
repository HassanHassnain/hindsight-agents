"""Hindsight on a REAL LangGraph app (offline, zero API cost).

    python examples/langgraph_demo.py

Builds an actual ``langgraph.StateGraph`` (planner -> retriever -> calculator ->
writer), injects a tool fault, then runs the full Hindsight workflow on the *graph*
run: record -> deterministic replay -> non-oracle root-cause -> verified fix (by
re-running the graph) -> failure report. Requires ``pip install langgraph langchain-core``.
"""

from typing import Any, Dict, List, TypedDict

from langgraph.graph import END, StateGraph

from hindsight.adapters.langgraph import GraphTrace
from hindsight.corpus.agents import compute_aggregate, get_call_id
from hindsight.corpus.bugs import Fault, NoFault
from hindsight.schema import Outcome
from hindsight.toolbench import HybridAttributor


class GState(TypedDict, total=False):
    plan: Dict[str, Any]
    plan_id: str
    values: List[float]
    lookup_ids: List[str]
    computed: float
    compute_id: str
    final_number: float


def build_and_run(params: Dict[str, Any], fault: Fault, overrides: Dict[str, Any]) -> Any:
    """Compile + invoke a real LangGraph StateGraph, recording into a Hindsight Run."""
    doc, entities, op = params["doc_store"], params["entities"], params["op"]
    tr = GraphTrace(params["question"], app="langgraph_demo",
                    params={"doc_store": doc, "search_db": doc})

    def pick(cid, clean):
        if cid in overrides:
            return overrides[cid]
        return fault.apply(cid, clean)

    def plan_node(state: GState) -> GState:
        out = pick("plan:0", {"entities": list(entities), "op": op})
        return {"plan": out, "plan_id": tr.reason("planner", "plan", "plan:0", out)}

    def retrieve_node(state: GState) -> GState:
        ids, vals = [], []
        for e in state["plan"]["entities"]:
            clean = doc.get(e)
            clean = float(clean) if clean is not None else None
            v = pick(f"retrieve:{e}", clean) if clean is not None else None
            ids.append(tr.tool("retriever", "retrieve", f"retrieve:{e}", {"key": e}, v,
                               consumes=[state["plan_id"]]))
            vals.append(v)
        return {"values": [x for x in vals if x is not None], "lookup_ids": ids}

    def compute_node(state: GState) -> GState:
        clean = compute_aggregate(state["plan"]["op"], state["values"])
        v = pick("calc:0", clean)
        cid = tr.tool("calculator", "calc", "calc:0",
                      {"op": state["plan"]["op"], "values": state["values"]}, v,
                      consumes=state["lookup_ids"])
        return {"computed": v, "compute_id": cid}

    def synth_node(state: GState) -> GState:
        clean = {"number": state["computed"], "answer": f"The result is {state['computed']}."}
        out = pick("synth:0", clean)
        tr.reason("writer", "synth", "synth:0", out, consumes=[state["compute_id"]])
        return {"final_number": out["number"]}

    g = StateGraph(GState)
    g.add_node("plan", plan_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("compute", compute_node)
    g.add_node("synth", synth_node)
    g.set_entry_point("plan")
    g.add_edge("plan", "retrieve")
    g.add_edge("retrieve", "compute")
    g.add_edge("compute", "synth")
    g.add_edge("synth", END)
    app = g.compile()

    final = app.invoke({})
    true_answer = compute_aggregate(op, [doc[e] for e in entities])
    outcome = (Outcome.SUCCESS if abs(float(final["final_number"]) - true_answer) < 1e-6
               else Outcome.FAILURE)
    return tr.finish(outcome, {"number": final["final_number"]}, {"number": true_answer})


def main():
    params = {"entities": ["E01", "E07", "E12"], "op": "sum",
              "doc_store": {"E01": 10.0, "E07": 25.0, "E12": 7.0},
              "question": "Compute the sum of the metric across E01, E07, E12."}
    fault = Fault("calc_error", "calc:0", "calculator", meta={"delta": 9.0})

    print("=== 1) run the LangGraph app (a tool fault is injected) ===")
    run = build_and_run(params, fault, {})
    print(f"outcome={run.outcome.value}  final={run.final_output}  expected={run.expected_output}")

    print("\n=== 2) deterministic replay (re-run the graph) ===")
    rep = build_and_run(params, fault, {})
    same = [a.output for a in run.ordered()] == [b.output for b in rep.ordered()]
    print(f"replay reproduced every step exactly: {same}  (determinism={'1.000' if same else '<1'})")

    print("\n=== 3) non-oracle root cause (consistency + tool-verified; no oracle, no training) ===")
    ranked = HybridAttributor()._ranked(run)
    top = ranked[0]
    ev = top["event"]
    print(f"culprit: {ev.agent} @ step {ev.step_index}  ({get_call_id(ev)})")
    print(f"why: {top['reason']}")
    print(f"suggested fix: {top['expected']}")

    print("\n=== 4) verify the fix by RE-RUNNING the graph with the patch ===")
    fixed = build_and_run(params, fault, {get_call_id(ev): top["expected"]})
    print(f"patched graph outcome: {fixed.outcome.value}  -> fix {'WORKS' if fixed.outcome == Outcome.SUCCESS else 'fails'}")

    print("\n=== 5) clean run for reference (no fault) ===")
    clean = build_and_run(params, NoFault(), {})
    print(f"clean outcome={clean.outcome.value} final={clean.final_output}")

    # full graph-tailored report
    print("\n" + _report_no_oracle(run, ev, top))


def _report_no_oracle(run, ev, top):
    # the shared failure_report uses run_app for replay; here we render a graph-tailored one
    from hindsight.corpus.agents import get_call_id as gcid
    lines = [f"# Failure report (LangGraph) — `{run.run_id}`",
             f"**Task:** {run.task}",
             f"**Outcome:** `{run.outcome.value}` (final={run.final_output}, expected={run.expected_output})",
             "", "## Root cause (non-oracle)",
             f"- culprit: `{ev.agent}` @ step {ev.step_index} ({gcid(ev)})",
             f"- why: {top['reason']}",
             f"- suggested fix: `{top['expected']}`", "", "## Trace",
             "| step | agent | role | output |", "|---:|---|---|---|"]
    for e in run.ordered():
        o = str(e.output)
        lines.append(f"| {e.step_index} | {e.agent} | {e.name} | `{o[:60]}` |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
