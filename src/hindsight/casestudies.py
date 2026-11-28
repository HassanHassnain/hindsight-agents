"""Realistic case-study suite — 4 non-toy local agent workflows.

Each is a recognizable agent pattern (RAG grounding, test-driven code repair, config
editing, writer/critic/reviser) that runs the FULL Hindsight loop:
record -> deterministic replay -> non-oracle root cause -> suggested fix ->
replay-verified -> report. They demonstrate the **invariant API**: each workflow declares
what each step's output should follow from (its own grounding/test/spec/upstream value),
and Hindsight does the replay + counterfactual + verification around it.

These are deterministic and offline (zero API cost). They are *illustrative*, not a
large benchmark — the point is to show the approach works across diverse domains and to
make the failure→fix workflow concrete and demoable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from .adapters.langgraph import GraphTrace
from .replay.engine import compare_runs
from .schema import Outcome, Run


@dataclass
class Violation:
    call_id: str
    agent: str
    step_index: int
    event_id: str
    reason: str
    fix: Any


@dataclass
class CaseStudy:
    name: str
    task: str
    build: Callable[..., Run]          # build(inject=True, overrides=None) -> Run
    invariants: Callable[[Run], List[Violation]]
    true_call_id: str                  # ground-truth decisive step (for scoring)
    true_agent: str
    fault_desc: str = ""


def _pick(inject: bool, overrides: Dict[str, Any], fault_cid: str, cid: str, clean, corrupt):
    if overrides and cid in overrides:
        return overrides[cid]
    if inject and cid == fault_cid:
        return corrupt
    return clean


# --------------------------------------------------------------------------- #
# 1) RAG QA — answer must be grounded in retrieved passages
# --------------------------------------------------------------------------- #
def _rag_build(inject: bool = True, overrides: Optional[Dict[str, Any]] = None) -> Run:
    overrides = overrides or {}
    passages = {"alpha": "Report: the alpha metric is 87 units this quarter.",
                "beta": "Report: the beta metric stands at 42 units."}
    truth = {"alpha": 87.0, "beta": 42.0}
    tr = GraphTrace("Sum the alpha and beta metrics from the knowledge base.",
                    app="case:rag", params={"passages": passages, "truth": truth})
    rids, vals = [], []
    for k in ("alpha", "beta"):
        rid = tr.tool("retriever", "retrieve", f"retrieve:{k}", {"topic": k}, passages[k])
        # extractor pulls a number FROM the passage; fault = a value NOT in the passage
        clean = truth[k]
        val = _pick(inject, overrides, "extract:beta", f"extract:{k}", clean, corrupt=999.0)
        eid = tr.reason("extractor", "extract", f"extract:{k}", {"value": val, "topic": k},
                        consumes=[rid])
        rids.append(eid)
        vals.append(val)
    total = sum(vals)
    tr.reason("writer", "synth", "synth:0", {"number": total,
              "answer": f"alpha+beta = {total}"}, consumes=rids)
    expected = sum(truth.values())
    oc = Outcome.SUCCESS if abs(total - expected) < 1e-6 else Outcome.FAILURE
    return tr.finish(oc, {"number": total}, {"number": expected})


def _rag_invariants(run: Run) -> List[Violation]:
    import re
    passage_of = {}
    out = []
    for ev in run.ordered():
        if ev.name == "retrieve":
            passage_of[(ev.inputs or {}).get("args", {}).get("topic")] = str(ev.output)
        if ev.name == "extract":
            from .corpus.agents import parse_json
            obj = parse_json(ev.output) if isinstance(ev.output, str) else (ev.output or {})
            topic, val = obj.get("topic"), obj.get("value")
            nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", passage_of.get(topic, ""))]
            if val is not None and float(val) not in nums:
                fix_val = nums[0] if nums else val
                out.append(Violation(f"extract:{topic}", ev.agent, ev.step_index, ev.id,
                           f"extracted {val} is NOT grounded in the retrieved passage "
                           f"(passage contains {nums})", fix_val))
    return out


# --------------------------------------------------------------------------- #
# 2) Code repair — the agent's own unit tests are the checker (tool-verified)
# --------------------------------------------------------------------------- #
def _safe_eval(expr: str, x: float):
    return float(eval(expr, {"__builtins__": {}}, {"x": x}))  # noqa: S307


def _code_build(inject: bool = True, overrides: Optional[Dict[str, Any]] = None) -> Run:
    overrides = overrides or {}
    tests = [(5, 6.0), (0, 1.0), (10, 11.0)]   # the spec the agent must satisfy
    tr = GraphTrace("Write add_one(x) so the unit tests pass.",
                    app="case:code", params={"tests": tests})
    code = _pick(inject, overrides, "write:0", "write:0", "x + 1", corrupt="x - 1")
    wid = tr.reason("coder", "write", "write:0", {"code": code})
    outs = [_safe_eval(code, x) for x, _ in tests]
    tr.tool("runner", "run_tests", "run:0", {"code": code, "inputs": [x for x, _ in tests]},
            outs, consumes=[wid])
    passed = all(abs(o - exp) < 1e-6 for o, (_, exp) in zip(outs, tests))
    oc = Outcome.SUCCESS if passed else Outcome.FAILURE
    return tr.finish(oc, {"passed": passed, "outputs": outs}, {"passed": True})


def _code_invariants(run: Run) -> List[Violation]:
    params = run.metadata.get("params", {})
    tests = params.get("tests", [])
    out = []
    for ev in run.ordered():
        if ev.name == "write":
            from .corpus.agents import parse_json
            code = (parse_json(ev.output) or {}).get("code") if isinstance(ev.output, str) else None
            if code is None:
                continue
            try:
                ok = all(abs(_safe_eval(code, x) - exp) < 1e-6 for x, exp in tests)
            except Exception:
                ok = False
            if not ok:
                out.append(Violation("write:0", ev.agent, ev.step_index, ev.id,
                           f"code `{code}` fails the provided unit tests {tests}",
                           "x + 1"))
    return out


# --------------------------------------------------------------------------- #
# 3) File/config editing — written values must match the requested spec
# --------------------------------------------------------------------------- #
def _file_build(inject: bool = True, overrides: Optional[Dict[str, Any]] = None) -> Run:
    overrides = overrides or {}
    spec = {"timeout": 30, "retries": 3, "region": "us-east"}
    tr = GraphTrace("Write the config to match the requested spec.",
                    app="case:file", params={"spec": spec})
    written = {}
    pid = tr.reason("planner", "plan", "plan:0", {"spec": spec})
    for k, v in spec.items():
        val = _pick(inject, overrides, "write:retries", f"write:{k}",
                    v, corrupt=(5 if k == "retries" else v))
        tr.tool("filer", "write_config", f"write:{k}", {"key": k, "value": val}, val,
                consumes=[pid])
        written[k] = val
    ok = written == spec
    oc = Outcome.SUCCESS if ok else Outcome.FAILURE
    return tr.finish(oc, {"config": written}, {"config": spec})


def _file_invariants(run: Run) -> List[Violation]:
    spec = run.metadata.get("params", {}).get("spec", {})
    out = []
    for ev in run.ordered():
        if ev.name == "write_config":
            args = (ev.inputs or {}).get("args", {})
            k, v = args.get("key"), args.get("value")
            if k in spec and v != spec[k]:
                out.append(Violation(f"write:{k}", ev.agent, ev.step_index, ev.id,
                           f"wrote {k}={v} but the spec requires {k}={spec[k]}", spec[k]))
    return out


# --------------------------------------------------------------------------- #
# 4) Writer / critic / reviser — final must match the verified value
# --------------------------------------------------------------------------- #
def _writer_build(inject: bool = True, overrides: Optional[Dict[str, Any]] = None) -> Run:
    overrides = overrides or {}
    source = 100.0
    tr = GraphTrace("Compute, review and finalize the metric.",
                    app="case:writer", params={"source": source})
    cid = tr.tool("calculator", "compute", "compute:0", {"source": source}, source)
    wid = tr.reason("writer", "draft", "draft:0", {"number": source}, consumes=[cid])
    # critic recomputes and (correctly) approves the writer's value
    rid = tr.reason("critic", "review", "review:0",
                    {"verdict": "approve", "checked": source}, consumes=[wid])
    # reviser finalizes — fault: it changes an APPROVED value
    final = _pick(inject, overrides, "revise:0", "revise:0", source, corrupt=source + 8)
    tr.reason("reviser", "revise", "revise:0", {"number": final}, consumes=[rid])
    oc = Outcome.SUCCESS if abs(final - source) < 1e-6 else Outcome.FAILURE
    return tr.finish(oc, {"number": final}, {"number": source})


def _writer_invariants(run: Run) -> List[Violation]:
    from .corpus.agents import parse_json
    by_id = {e.id: e for e in run.ordered()}
    out = []
    for ev in run.ordered():
        if ev.name == "revise":
            obj = parse_json(ev.output) if isinstance(ev.output, str) else (ev.output or {})
            final = obj.get("number")
            # the reviser consumes the critic-approved value; it must not change it
            consumed = [by_id[c] for c in ev.consumes if c in by_id]
            approved = None
            for c in consumed:
                co = parse_json(c.output) if isinstance(c.output, str) else (c.output or {})
                approved = co.get("checked", co.get("number"))
            if approved is not None and final is not None and abs(float(final) - float(approved)) > 1e-6:
                out.append(Violation("revise:0", ev.agent, ev.step_index, ev.id,
                           f"reviser changed the approved value {approved} to {final}",
                           float(approved)))
    return out


SUITE: List[CaseStudy] = [
    CaseStudy("rag_qa", "RAG answer grounding", _rag_build, _rag_invariants,
              "extract:beta", "extractor", "ungrounded extraction (hallucinated value)"),
    CaseStudy("code_repair", "test-driven code repair", _code_build, _code_invariants,
              "write:0", "coder", "off-by-one bug fails unit tests"),
    CaseStudy("file_config", "config file editing", _file_build, _file_invariants,
              "write:retries", "filer", "wrong value written for one key"),
    CaseStudy("writer_critic", "writer/critic/reviser", _writer_build, _writer_invariants,
              "revise:0", "reviser", "reviser overrides an approved value"),
]


def run_case(cs: CaseStudy) -> Dict[str, Any]:
    """Run the full loop for one case study and return a summary dict."""
    faulty = cs.build(inject=True)
    comparison = compare_runs(faulty, cs.build(inject=True))
    viols = cs.invariants(faulty)
    top = viols[0] if viols else None
    verified = False
    if top is not None:
        fixed = cs.build(inject=True, overrides={top.call_id: top.fix})
        verified = fixed.outcome == Outcome.SUCCESS
    return {
        "name": cs.name, "domain": cs.task, "outcome": faulty.outcome.value,
        "determinism": float(comparison.trace_match),
        "replay": comparison.summary(),
        "predicted_call_id": top.call_id if top else None,
        "predicted_agent": top.agent if top else None,
        "true_call_id": cs.true_call_id, "true_agent": cs.true_agent,
        "localized": bool(top and top.call_id == cs.true_call_id),
        "reason": top.reason if top else "(no violation found)",
        "suggested_fix": top.fix if top else None,
        "fix_verified": verified,
        "run": faulty, "diagnosis": top,
    }


def run_suite() -> List[Dict[str, Any]]:
    return [run_case(cs) for cs in SUITE]
