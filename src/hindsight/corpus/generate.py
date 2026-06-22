"""Generate the labeled seeded-bug corpus.

Each case is built by:

1. sampling a quantitative-research task,
2. running it **clean** and asserting success (the task is well-posed),
3. injecting one fault and running it again, asserting failure,
4. locating the decisive event (the one whose ``call_id`` matches the fault) and
   recording ground truth: culprit agent + decisive step + fault type.

The self-check in steps 2-3 guarantees every emitted label is correct — there are
no silently mislabeled cases. Everything is deterministic given the seed and runs
offline with zero API cost.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

from ..schema import GroundTruth, Outcome, Run
from .agents import get_call_id, run_app
from .bugs import FAULT_TYPES, Fault

_ENTITY_POOL = [f"E{i:02d}" for i in range(40)]


def _sample_task(rng: random.Random, op_choices: List[str], k_min: int = 3, k_max: int = 5) -> Dict:
    k = rng.randint(k_min, k_max)
    entities = rng.sample(_ENTITY_POOL, k)
    kb = {e: float(rng.randint(1, 99)) for e in entities}
    op = rng.choice(op_choices)
    question = f"Compute the {op} of the metric across {', '.join(entities)}."
    return {"entities": entities, "kb": kb, "op": op, "question": question}


def _make_fault(fault_type: str, params: Dict, rng: random.Random) -> Fault:
    entities = params["entities"]
    op = params["op"]
    if fault_type == "researcher_hallucination":
        e = rng.choice(entities)
        return Fault(fault_type, f"researcher:research:{e}", "researcher",
                     meta={"bad_value": max(params["kb"].values()) + 1000})
    if fault_type == "planner_drop_step":
        e = rng.choice(entities)
        return Fault(fault_type, "planner:plan:0", "planner", meta={"drop_entity": e})
    if fault_type == "planner_wrong_op":
        alt = rng.choice([o for o in ("sum", "avg", "max", "min") if o != op])
        return Fault(fault_type, "planner:plan:0", "planner", meta={"wrong_op": alt})
    if fault_type == "calculator_error":
        return Fault(fault_type, "calculator:compute:0", "calculator", meta={"delta": 5})
    if fault_type == "writer_misreport":
        return Fault(fault_type, "writer:write:0", "writer", meta={"delta": 7})
    if fault_type == "critic_overcorrect":
        return Fault(fault_type, "critic:critique:0", "critic", meta={"delta": 3})
    raise ValueError(fault_type)


def _op_choices_for(fault_type: str) -> List[str]:
    # Faults that change a single *member* value (or the term count) must avoid ops
    # under which that change is invisible.
    if fault_type == "researcher_hallucination":
        return ["sum", "avg", "max"]   # +1000 can't change a min
    if fault_type == "planner_drop_step":
        return ["sum", "avg"]          # dropping a non-extreme term can't change max/min
    return ["sum", "avg", "max", "min"]


def _build_case(fault_type: str, seed: int, idx: int) -> Optional[Tuple[Run, Run]]:
    """Return (clean_run, faulty_run) for one valid case, or None if invalid."""
    rng = random.Random(seed * 100003 + idx)
    for _ in range(12):  # resample until the case is well-posed
        params = _sample_task(rng, _op_choices_for(fault_type))
        clean = run_app("research_pipeline", params, fault=None, seed=seed, run_id=f"clean_{idx}")
        if clean.outcome != Outcome.SUCCESS:
            continue
        fault = _make_fault(fault_type, params, rng)
        faulty = run_app("research_pipeline", params, fault=fault, seed=seed, run_id=f"case_{idx}")
        if faulty.outcome != Outcome.FAILURE:
            continue
        # locate decisive event
        decisive = next((ev for ev in faulty.ordered()
                         if get_call_id(ev) == fault.target_call_id), None)
        if decisive is None:
            continue
        faulty.ground_truth = GroundTruth(
            culprit_agent=fault.culprit_agent,
            decisive_event_id=decisive.id,
            decisive_step_index=decisive.step_index,
            fault_type=fault_type,
            description=f"{fault_type} at {fault.target_call_id}",
        )
        faulty.metadata["fault_type"] = fault_type
        return clean, faulty
    return None


def generate(n: int = 300, seed: int = 0) -> List[Run]:
    """Generate ``n`` labeled failing runs, balanced across fault types."""
    runs: List[Run] = []
    idx = 0
    attempts = 0
    while len(runs) < n and attempts < n * 20:
        fault_type = FAULT_TYPES[len(runs) % len(FAULT_TYPES)]
        built = _build_case(fault_type, seed, idx)
        idx += 1
        attempts += 1
        if built is not None:
            _clean, faulty = built
            runs.append(faulty)
    return runs
