"""Multi-tool, multi-agent benchmark (the realistic world for Hindsight).

A planner orchestrates specialized tool-agents to answer a quantitative question:

    planner -> [retrieve|search] x N -> memory(write/read) -> [calc|code]
            -> file(write/read) -> writer(synthesize)

Six tool types — **retrieve** (RAG over a local doc store), **search** (mock web),
**memory** (KV), **calc** (math), **code** (python exec), **file** (read/write) —
all local, deterministic, and *re-runnable*, which is what makes the **tool-verified
counterfactual** possible: re-run a tool on its recorded inputs and check the output.

Ten fault families span tool corruption (stale retrieval, wrong search, bad calc/code,
corrupt file/memory) and agent reasoning (wrong op, dropped step, malformed args, bad
synthesis). Each run uses a subset of tools, enabling an **unseen-tool** split.

Registered as the ``tool_agent`` app, so the shared recorder / deterministic replay /
oracle-counterfactual / override machinery all work on it unchanged.
"""

from __future__ import annotations

import json
import random
from typing import Any, Dict, List, Optional

from ..providers.base import LLMProvider
from ..providers.mock import MockRequest
from ..recorder.recorder import Recorder
from ..schema import Outcome, Run
from ..corpus.agents import compute_aggregate, register_app
from ..corpus.bugs import Fault, register_corruptor

# --------------------------------------------------------------------------- #
# Tools — pure, deterministic, re-runnable (key for tool-verified replay)
# --------------------------------------------------------------------------- #
def tool_retrieve(key: str, doc_store: Dict[str, float]):
    return doc_store.get(key)


def tool_search(key: str, search_db: Dict[str, float]):
    return search_db.get(key)


def tool_calc(op: str, values: List[float]):
    return compute_aggregate(op, values)


def tool_code(op: str, values: List[float]):
    expr = {"sum": "sum(v)", "avg": "sum(v)/len(v)", "max": "max(v)", "min": "min(v)"}[op]
    return round(float(eval(expr, {"__builtins__": {}}, {"v": list(values), "sum": sum,  # noqa: S307
                                                          "max": max, "min": min, "len": len})), 4)


TOOLS = {"retrieve": tool_retrieve, "search": tool_search, "calc": tool_calc, "code": tool_code}
TOOL_TYPES = ["retrieve", "search", "memory", "calc", "code", "file", "writer", "planner"]

# fault_type -> culprit agent
TB_FAULTS: Dict[str, str] = {
    "retriever_stale": "retriever",
    "search_wrong": "searcher",
    "memory_stale": "memory",
    "calc_error": "calculator",
    "code_error": "coder",
    "file_corrupt": "filer",
    "planner_wrong_op": "planner",
    "planner_drop_step": "planner",
    "malformed_args": "planner",
    "synthesis_error": "writer",
}
TB_FAULT_TYPES = list(TB_FAULTS)


# --------------------------------------------------------------------------- #
# Fault corruptors (registered into the shared Fault catalogue)
# --------------------------------------------------------------------------- #
def _bad_num(fault: Fault, clean):
    return float(clean) + fault.meta.get("delta", 7.0)


def _corrupt_list(fault: Fault, clean):
    vals = list(clean)
    if vals:
        vals[0] = float(vals[0]) + fault.meta.get("delta", 7.0)
    return vals


def _plan_wrong_op(fault: Fault, clean):
    d = dict(clean)
    d["op"] = fault.meta["wrong_op"]
    return d


def _plan_drop(fault: Fault, clean):
    d = dict(clean)
    ents = list(d["entities"])
    if len(ents) > 1:
        ents = ents[:-1]
    d["entities"] = ents
    return d


def _plan_malformed(fault: Fault, clean):
    d = dict(clean)
    ents = list(d["entities"])
    if ents:
        ents[0] = ents[0] + "_typo"  # a key that is not in the doc store
    d["entities"] = ents
    return d


def _synth_wrong(fault: Fault, clean):
    n2 = float(clean["number"]) + fault.meta.get("delta", 3.0)
    return {"number": n2, "answer": f"The result is {n2}."}


for _ft in ("retriever_stale", "search_wrong", "calc_error", "code_error", "file_corrupt"):
    register_corruptor(_ft, _bad_num)
register_corruptor("memory_stale", _corrupt_list)
register_corruptor("planner_wrong_op", _plan_wrong_op)
register_corruptor("planner_drop_step", _plan_drop)
register_corruptor("malformed_args", _plan_malformed)
register_corruptor("synthesis_error", _synth_wrong)


# --------------------------------------------------------------------------- #
# Reasoning policy (planner + writer); tool outputs are computed in-app
# --------------------------------------------------------------------------- #
def make_tool_policy(fault: Fault, overrides: Optional[Dict[str, Any]] = None):
    overrides = overrides or {}

    def policy(req: MockRequest) -> Optional[str]:
        tags = req.tags or {}
        role, call_id, payload = tags.get("role"), tags.get("call_id", ""), tags.get("payload", {})
        if role == "plan":
            clean = {"entities": list(payload["entities"]), "op": payload["op"],
                     "lookup": payload["lookup"], "compute": payload["compute"]}
        elif role == "synth":
            n = payload["number"]
            clean = {"number": n, "answer": f"The result is {n}."}
        else:
            return None
        out = overrides[call_id] if call_id in overrides else fault.apply(call_id, clean)
        return json.dumps(out)

    return policy


def _parse(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except Exception:
        return {}


# --------------------------------------------------------------------------- #
# The pipeline (signature matches run_app's fn(provider, rec, params, fault, overrides))
# --------------------------------------------------------------------------- #
def tool_agent_pipeline(provider: LLMProvider, rec: Recorder, params: Dict[str, Any],
                        fault: Fault, overrides: Optional[Dict[str, Any]] = None):
    overrides = overrides or {}
    doc_store: Dict[str, float] = params["doc_store"]
    search_db: Dict[str, float] = params.get("search_db", doc_store)
    entities: List[str] = params["entities"]
    op: str = params["op"]
    lookup: str = params["lookup"]
    compute: str = params["compute"]
    # ground truth comes from `true_doc` (defaults to the doc store). A `source_corrupt`
    # fault makes doc_store[e] disagree with true_doc[e] — i.e. the knowledge SOURCE is
    # wrong — which no trace-based method can detect (re-running the tool reproduces it).
    true_doc = params.get("true_doc", doc_store)
    true_answer = compute_aggregate(op, [true_doc.get(e, doc_store.get(e)) for e in entities])

    def last_id():
        return rec.run.events[-1].id

    def tool_out(cid, clean):
        return overrides[cid] if cid in overrides else fault.apply(cid, clean)

    # 1) planner
    payload = {"entities": entities, "op": op, "lookup": lookup, "compute": compute}
    p = provider.complete("PLAN the tool calls.",
                          tags={"agent": "planner", "role": "plan", "call_id": "plan:0",
                                "payload": payload})
    plan = _parse(p.text)
    plan_id = last_id()
    p_entities = plan.get("entities", entities)
    p_op = plan.get("op", op)
    p_lookup = plan.get("lookup", lookup)
    p_compute = plan.get("compute", compute)

    # 2) lookup each entity (retrieve | search)
    db = doc_store if p_lookup == "retrieve" else search_db
    agent = "retriever" if p_lookup == "retrieve" else "searcher"
    values: List[float] = []
    lookup_ids: List[str] = []
    for e in p_entities:
        cid = f"{p_lookup}:{e}"
        clean = TOOLS[p_lookup](e, db)
        clean = float(clean) if clean is not None else None
        val = tool_out(cid, clean) if clean is not None else None
        ev = rec.tool(p_lookup, {"key": e}, val, agent=agent, consumes=[plan_id])
        ev.metadata["call_id"] = cid
        lookup_ids.append(ev.id)
        values.append(val)

    usable = [v for v in values if v is not None]

    # 3) memory write + read
    mw = rec.tool("memory", {"op": "write", "values": usable}, "ok",
                  agent="memory", consumes=lookup_ids)
    mw.metadata["call_id"] = "memory:write:0"
    read_vals = tool_out("memory:read:0", list(usable))
    mr = rec.tool("memory", {"op": "read"}, read_vals, agent="memory", consumes=[mw.id])
    mr.metadata["call_id"] = "memory:read:0"

    # 4) compute (calc | code)
    ccid = f"{p_compute}:0"
    cagent = "calculator" if p_compute == "calc" else "coder"
    clean_compute = TOOLS[p_compute](p_op, read_vals) if read_vals else 0.0
    compute_res = tool_out(ccid, clean_compute)
    ce = rec.tool(p_compute, {"op": p_op, "values": read_vals}, compute_res,
                  agent=cagent, consumes=[mr.id])
    ce.metadata["call_id"] = ccid

    # 5) file write + read
    fw = rec.tool("file", {"op": "write", "value": compute_res}, "ok", agent="filer", consumes=[ce.id])
    fw.metadata["call_id"] = "file:write:0"
    file_val = tool_out("file:read:0", compute_res)
    fr = rec.tool("file", {"op": "read"}, file_val, agent="filer", consumes=[fw.id])
    fr.metadata["call_id"] = "file:read:0"

    # 6) writer synthesizes the final answer
    w = provider.complete("SYNTHESIZE the answer.",
                          tags={"agent": "writer", "role": "synth", "call_id": "synth:0",
                                "payload": {"number": file_val}, "consumes": [fr.id]})
    synth = _parse(w.text)
    final_number = synth.get("number", file_val)
    final_answer = synth.get("answer", "")
    return final_number, true_answer, final_answer


def _outcome(final_number, true_answer) -> Outcome:
    try:
        return Outcome.SUCCESS if abs(float(final_number) - float(true_answer)) < 1e-6 else Outcome.FAILURE
    except (TypeError, ValueError):
        return Outcome.FAILURE


# register so run_app / replay / counterfactual work for "tool_agent"
def _run_pipeline(provider, rec, params, fault, overrides=None):
    fn, exp, ans = tool_agent_pipeline(provider, rec, params, fault, overrides)
    return fn, exp, ans


register_app("tool_agent", _run_pipeline, make_tool_policy)


# --------------------------------------------------------------------------- #
# Corpus generation (self-verifying, like the research pipeline)
# --------------------------------------------------------------------------- #
_KEYS = [f"E{i:02d}" for i in range(40)]
_LOOKUP_FOR = {"retriever_stale": "retrieve", "search_wrong": "search"}
_COMPUTE_FOR = {"calc_error": "calc", "code_error": "code"}


def _make_fault(ft: str, params: Dict[str, Any], rng: random.Random) -> Fault:
    culprit = TB_FAULTS[ft]
    meta: Dict[str, Any] = {}
    target = ""
    ents, op = params["entities"], params["op"]
    if ft in ("retriever_stale", "search_wrong"):
        e = rng.choice(ents)
        target = f"{params['lookup']}:{e}"
    elif ft == "memory_stale":
        target = "memory:read:0"
    elif ft in ("calc_error", "code_error"):
        target = f"{params['compute']}:0"
    elif ft == "file_corrupt":
        target = "file:read:0"
    elif ft == "planner_wrong_op":
        target = "plan:0"
        meta["wrong_op"] = rng.choice([o for o in ("sum", "avg", "max", "min") if o != op])
    elif ft in ("planner_drop_step", "malformed_args"):
        target = "plan:0"
    elif ft == "synthesis_error":
        target = "synth:0"
    return Fault(fault_type=ft, target_call_id=target, culprit_agent=culprit, meta=meta)


def _op_choices(ft: str) -> List[str]:
    if ft in ("planner_drop_step", "malformed_args"):
        return ["sum", "avg"]            # dropping/typo'ing a term must change the result
    if ft in ("retriever_stale", "search_wrong", "memory_stale"):
        return ["sum", "avg", "max"]     # +delta on one term can't change a min
    return ["sum", "avg", "max", "min"]


def _sample(ft: str, rng: random.Random) -> Dict[str, Any]:
    k = rng.randint(3, 5)
    ents = rng.sample(_KEYS, k)
    doc = {e: float(rng.randint(1, 99)) for e in ents}
    op = rng.choice(_op_choices(ft))
    lookup = _LOOKUP_FOR.get(ft) or rng.choice(["retrieve", "search"])
    compute = _COMPUTE_FOR.get(ft) or rng.choice(["calc", "code"])
    return {"entities": ents, "op": op, "doc_store": doc, "search_db": dict(doc),
            "lookup": lookup, "compute": compute,
            "question": f"Compute the {op} of the metric across {', '.join(ents)}."}


def _build_case(ft: str, seed: int, idx: int) -> Optional[Run]:
    from ..corpus.agents import get_call_id, run_app
    from ..schema import GroundTruth
    rng = random.Random(seed * 100003 + idx)
    for _ in range(12):
        params = _sample(ft, rng)
        clean = run_app("tool_agent", params, fault=None, seed=seed, run_id=f"clean_{idx}")
        if clean.outcome != Outcome.SUCCESS:
            continue
        fault = _make_fault(ft, params, rng)
        faulty = run_app("tool_agent", params, fault=fault, seed=seed, run_id=f"tb_{idx}")
        if faulty.outcome != Outcome.FAILURE:
            continue
        decisive = next((ev for ev in faulty.ordered()
                         if get_call_id(ev) == fault.target_call_id), None)
        if decisive is None:
            continue
        faulty.ground_truth = GroundTruth(
            culprit_agent=fault.culprit_agent, decisive_event_id=decisive.id,
            decisive_step_index=decisive.step_index, fault_type=ft,
            description=f"{ft} at {fault.target_call_id}")
        faulty.metadata["fault_type"] = ft
        faulty.metadata["tools_used"] = sorted({ev.name for ev in faulty.ordered()
                                                if ev.type.value == "tool_call"})
        return faulty
    return None


def generate_toolbench(n: int = 600, seed: int = 0) -> List[Run]:
    runs: List[Run] = []
    idx = attempts = 0
    while len(runs) < n and attempts < n * 25:
        ft = TB_FAULT_TYPES[len(runs) % len(TB_FAULT_TYPES)]
        built = _build_case(ft, seed, idx)
        idx += 1
        attempts += 1
        if built is not None:
            runs.append(built)
    return runs
