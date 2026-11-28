"""A small but realistic multi-agent application + the orchestrator.

The demo app is a **quantitative research pipeline** with five cooperating agents:

    planner -> researcher (xN) -> calculator (tool) -> writer -> critic

Given a question like "What is the total population of {A, B, C}?", the planner
chooses which entities to look up and the aggregation; the researcher looks each
one up; a calculator tool aggregates; the writer phrases the answer; the critic
verifies it. The correct answer is deterministic, so we can score success exactly
and inject faults whose effect is unambiguous.

Offline, agent "reasoning" is produced by a deterministic policy on the mock LLM
(zero cost). With a real backend the *same prompts* drive a real model. Faults are
applied uniformly through the shared :class:`Fault` object — to LLM outputs via
the policy, and to the tool result in the app — so a recorded faulty run replays
identically and a counterfactual (fault suppressed at one step) re-derives cleanly.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from ..providers.base import LLMProvider
from ..providers.mock import MockLLM, MockRequest
from ..recorder.recorder import Recorder
from ..schema import Event, EventType, Outcome, Run
from .bugs import Fault, MultiFault, NoFault


# --------------------------------------------------------------------------- #
# Deterministic task semantics
# --------------------------------------------------------------------------- #
def compute_aggregate(op: str, values: List[float]) -> float:
    if not values:
        return 0.0
    if op == "sum":
        return float(sum(values))
    if op == "avg":
        return round(sum(values) / len(values), 4)
    if op == "max":
        return float(max(values))
    if op == "min":
        return float(min(values))
    raise ValueError(f"Unknown op: {op}")


def parse_json(text: str) -> Dict[str, Any]:
    """Best-effort JSON extraction from a model completion."""
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return {}
    return {}


def get_call_id(ev: Event) -> Optional[str]:
    """Recover the logical call_id stored on an event (llm via tags, tool via metadata)."""
    if ev.metadata.get("call_id"):
        return ev.metadata["call_id"]
    tags = (ev.inputs or {}).get("tags") or {}
    return tags.get("call_id")


def has_applied_patch(run: Run, call_id: str, value: Any) -> bool:
    for event in run.events:
        if get_call_id(event) == call_id:
            output = parse_json(event.output) if event.type == EventType.LLM_CALL else event.output
            if output == value:
                return True
    return False


# --------------------------------------------------------------------------- #
# Prompt rendering (human-readable; also what a real model would see)
# --------------------------------------------------------------------------- #
def _plan_prompt(params: Dict[str, Any]) -> str:
    return (
        f"You are the PLANNER. Question: {params.get('question','')}\n"
        f"Available entities: {params['entities']}. Aggregation: {params['op']}.\n"
        'Reply as JSON: {"entities": [...], "op": "sum|avg|max|min"}'
    )


def _research_prompt(entity: str) -> str:
    return (
        f"You are the RESEARCHER. Look up the metric for entity '{entity}'.\n"
        'Reply as JSON: {"entity": "...", "value": <number>}'
    )


def _write_prompt(number: float) -> str:
    return (
        f"You are the WRITER. The computed result is {number}.\n"
        'Reply as JSON: {"answer": "<sentence>", "number": <number>}'
    )


def _critique_prompt(reported: float, recompute: float) -> str:
    return (
        f"You are the CRITIC. Reported number: {reported}. Independent recompute: {recompute}.\n"
        'If consistent, accept. Reply as JSON: '
        '{"verdict": "accept|revise", "final_number": <number>, "final_answer": "<sentence>"}'
    )


# --------------------------------------------------------------------------- #
# The deterministic mock policy (encodes correct behaviour + applies faults)
# --------------------------------------------------------------------------- #
def make_policy(fault: Fault, overrides: Optional[Dict[str, Any]] = None):
    """Deterministic policy. ``overrides`` (call_id -> value) force a step's output,
    taking precedence over the fault — this is how a counterfactual *fix* is injected
    to verify it flips the outcome (non-oracle debugging)."""
    overrides = overrides or {}

    def policy(req: MockRequest) -> Optional[str]:
        tags = req.tags or {}
        role = tags.get("role")
        call_id = tags.get("call_id", "")
        payload = tags.get("payload", {})
        if role == "plan":
            clean = {"entities": list(payload["entities"]), "op": payload["op"]}
        elif role == "research":
            clean = {"entity": payload["entity"], "value": payload["value"]}
        elif role == "write":
            n = payload["number"]
            clean = {"answer": f"The result is {n}.", "number": n}
        elif role == "critique":
            n = payload["reported"]
            clean = {"verdict": "accept", "final_number": n, "final_answer": f"The result is {n}."}
        else:
            return None  # fall back to deterministic stub for anything else
        out = overrides[call_id] if call_id in overrides else fault.apply(call_id, clean)
        return json.dumps(out)

    return policy


# --------------------------------------------------------------------------- #
# The multi-agent pipeline
# --------------------------------------------------------------------------- #
def research_pipeline(
    provider: LLMProvider, rec: Recorder, params: Dict[str, Any], fault: Fault,
    overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[float, float, str]:
    overrides = overrides or {}
    kb: Dict[str, float] = params["kb"]
    entities: List[str] = params["entities"]
    op: str = params["op"]
    expected_number = compute_aggregate(op, [kb[e] for e in entities])

    def last_id() -> str:
        return rec.run.events[-1].id

    # 1) Planner
    payload = {"entities": entities, "op": op}
    p = provider.complete(
        _plan_prompt(params),
        tags={"agent": "planner", "role": "plan", "call_id": "planner:plan:0", "payload": payload},
    )
    plan = parse_json(p.text)
    plan_id = last_id()
    plan_entities = plan.get("entities", entities)
    plan_op = plan.get("op", op)

    # 2) Researcher (one call per planned entity)
    facts: Dict[str, float] = {}
    research_ids: List[str] = []
    for e in plan_entities:
        cid = f"researcher:research:{e}"
        rp = {"entity": e, "value": kb.get(e)}
        r = provider.complete(
            _research_prompt(e),
            tags={"agent": "researcher", "role": "research", "call_id": cid,
                  "payload": rp, "consumes": [plan_id]},
        )
        fact = parse_json(r.text)
        research_ids.append(last_id())
        if fact.get("value") is not None:
            facts[fact.get("entity", e)] = fact["value"]

    # 3) Calculator (tool)
    values = [facts[e] for e in plan_entities if facts.get(e) is not None]
    clean_calc = compute_aggregate(plan_op, values)
    if "calculator:compute:0" in overrides:
        calc_result = overrides["calculator:compute:0"]
    else:
        calc_result = fault.apply("calculator:compute:0", clean_calc)
    calc_ev = rec.tool(
        "calculator", {"op": plan_op, "values": values}, calc_result,
        agent="calculator", consumes=research_ids,
    )
    calc_ev.metadata["call_id"] = "calculator:compute:0"

    # 4) Writer
    payload = {"number": calc_result}
    w = provider.complete(
        _write_prompt(calc_result),
        tags={"agent": "writer", "role": "write", "call_id": "writer:write:0",
              "payload": payload, "consumes": [calc_ev.id]},
    )
    written = parse_json(w.text)
    write_id = last_id()
    reported_number = written.get("number", calc_result)
    written_answer = written.get("answer", "")

    # 5) Critic
    recompute = compute_aggregate(plan_op, values)
    payload = {"reported": reported_number, "recompute": recompute}
    c = provider.complete(
        _critique_prompt(reported_number, recompute),
        tags={"agent": "critic", "role": "critique", "call_id": "critic:critique:0",
              "payload": payload, "consumes": [write_id]},
    )
    crit = parse_json(c.text)
    final_number = crit.get("final_number", reported_number)
    final_answer = crit.get("final_answer", written_answer)

    return final_number, expected_number, final_answer


APPS = {
    "research_pipeline": research_pipeline,
}

# app -> policy factory(fault, overrides) -> MockLLM policy. Other apps (e.g. the
# multi-tool benchmark) register here so run_app/replay/counterfactual work for them.
POLICY_FACTORIES = {
    "research_pipeline": make_policy,
}


def register_app(name, app_fn, policy_factory) -> None:
    APPS[name] = app_fn
    POLICY_FACTORIES[name] = policy_factory


def rerun_app(
    run: Run,
    *,
    provider: Optional[LLMProvider] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Run:
    """Re-execute a registered app with the recorded scenario and optional patches."""
    app = run.metadata.get("app")
    if app == "tool_agent" and app not in APPS:
        from .. import toolbench  # noqa: F401  (registers tool_agent)
    if not isinstance(app, str) or app not in APPS:
        raise ValueError(f"No replay runner for app {app!r}. Supply a replay runner.")
    return run_app(
        app, run.metadata.get("params", {}), provider=provider, overrides=overrides,
        fault=fault_from_spec(run.metadata.get("fault_spec")), seed=run.metadata.get("seed", 0),
    )


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #
def run_app(
    app: str,
    params: Dict[str, Any],
    *,
    provider: Optional[LLMProvider] = None,
    fault: Optional[Fault] = None,
    suppressed: Optional[set] = None,
    overrides: Optional[Dict[str, Any]] = None,
    seed: int = 0,
    run_id: Optional[str] = None,
) -> Run:
    """Execute an app once and return the recorded :class:`Run`.

    - ``provider=None``  -> build a mock LLM driven by the scenario policy (offline).
    - ``provider=given`` -> use it directly (e.g. a CachedProvider for replay, or a
      real backend). The fault is still applied to the *tool* result so faulty runs
      replay faithfully.
    - ``suppressed``     -> call_ids at which to suppress the fault (counterfactual).
    """
    fault = fault or NoFault()
    if suppressed is not None and not isinstance(fault, NoFault):
        fault = copy.copy(fault)
        fault.suppressed = set(suppressed)

    if provider is None:
        factory = POLICY_FACTORIES.get(app, make_policy)
        provider = MockLLM(policy=factory(fault, overrides))

    rec = Recorder(
        task=params.get("question", ""),
        app=app, params=params, seed=seed, run_id=run_id,
        fault_spec=_fault_to_spec(fault),
    )
    rprov = rec.wrap(provider)

    fn = APPS[app]
    final_number, expected_number, final_answer = fn(rprov, rec, params, fault, overrides)

    outcome = Outcome.SUCCESS if final_number == expected_number else Outcome.FAILURE
    return rec.finish(
        outcome,
        final_output={"number": final_number, "answer": final_answer},
        expected_output={"number": expected_number},
    )


# -- fault (de)serialization for replay ------------------------------------- #
def _fault_to_spec(fault: Fault) -> Optional[Dict[str, Any]]:
    if isinstance(fault, NoFault):
        return None
    if isinstance(fault, MultiFault):
        return {"fault_type": "multi", "faults": [_fault_to_spec(f) for f in fault.faults]}
    return {
        "fault_type": fault.fault_type,
        "target_call_id": fault.target_call_id,
        "culprit_agent": fault.culprit_agent,
        "meta": fault.meta,
    }


def fault_from_spec(spec: Optional[Dict[str, Any]]) -> Fault:
    if not spec:
        return NoFault()
    if spec.get("fault_type") == "multi":
        return MultiFault([fault_from_spec(s) for s in spec["faults"]])
    return Fault(
        fault_type=spec["fault_type"],
        target_call_id=spec["target_call_id"],
        culprit_agent=spec["culprit_agent"],
        meta=spec.get("meta", {}),
    )
