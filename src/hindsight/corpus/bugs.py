"""Programmed fault injection.

Each :class:`Fault` corrupts exactly one logical decision in the multi-agent
pipeline, identified by a stable ``call_id``. The corrupted decision propagates
downstream and flips the run's outcome from success to failure, giving us a
*labeled* failure with a known culprit agent and decisive step.

This is the same recipe AgenTracer uses to build training data ("programmed fault
injection" + counterfactual replay); here it is open, deterministic, and free.

Crucially, a fault honours a ``suppressed`` set of call_ids. Suppressing the
fault at its target restores the clean (oracle) decision — which is exactly the
counterfactual the root-cause search performs to confirm the decisive step.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Set

# The catalogue of fault types and the agent each one implicates.
FAULT_TYPES: List[str] = [
    "researcher_hallucination",  # researcher reports a wrong fact
    "planner_drop_step",         # planner omits a required sub-task
    "planner_wrong_op",          # planner picks the wrong aggregation
    "calculator_error",          # calculator tool returns a wrong number
    "writer_misreport",          # writer transcribes the number incorrectly
    "critic_overcorrect",        # critic "fixes" a correct answer into a wrong one
]

CULPRIT_BY_TYPE: Dict[str, str] = {
    "researcher_hallucination": "researcher",
    "planner_drop_step": "planner",
    "planner_wrong_op": "planner",
    "calculator_error": "calculator",
    "writer_misreport": "writer",
    "critic_overcorrect": "critic",
}

# Faults that change the result only via the number of terms must avoid the
# "max" aggregation (dropping a non-max term doesn't change a max).
TYPES_REQUIRING_ADDITIVE_OP = {"planner_drop_step"}

# Registry so other apps can plug in fault corruptors (see hindsight.toolbench).
# Maps fault_type -> fn(fault, clean_value) -> corrupted_value.
_CORRUPTORS: Dict[str, Any] = {}


def register_corruptor(fault_type: str, fn) -> None:
    _CORRUPTORS[fault_type] = fn


@dataclass
class Fault:
    """A single injected fault targeting one logical call."""

    fault_type: str
    target_call_id: str
    culprit_agent: str
    meta: Dict[str, Any] = field(default_factory=dict)
    suppressed: Set[str] = field(default_factory=set)

    # -- application ------------------------------------------------------------
    def fires_at(self, call_id: str) -> bool:
        return call_id == self.target_call_id and call_id not in self.suppressed

    def apply(self, call_id: str, clean: Any) -> Any:
        """Return the (possibly corrupted) value for ``call_id``."""
        if not self.fires_at(call_id):
            return clean
        return self._corrupt(clean)

    def _corrupt(self, clean: Any) -> Any:
        ft = self.fault_type
        # Extension point: other apps (e.g. the multi-tool benchmark) register their
        # own fault corruptors here without modifying this catalogue.
        if ft in _CORRUPTORS:
            return _CORRUPTORS[ft](self, clean)
        if ft == "researcher_hallucination":
            # clean: {"entity": e, "value": v} -> implausibly large value
            bad = dict(clean)
            bad["value"] = self.meta.get("bad_value", clean["value"] + 1000)
            return bad
        if ft == "planner_drop_step":
            # clean: {"entities": [...], "op": op} -> drop one entity
            ents = list(clean["entities"])
            drop = self.meta.get("drop_entity")
            if drop in ents:
                ents.remove(drop)
            elif ents:
                ents = ents[:-1]
            return {"entities": ents, "op": clean["op"]}
        if ft == "planner_wrong_op":
            return {"entities": list(clean["entities"]), "op": self.meta["wrong_op"]}
        if ft == "calculator_error":
            # clean: a number -> off by a fixed delta
            return clean + self.meta.get("delta", 5)
        if ft == "writer_misreport":
            # clean: {"answer": str, "number": n} -> transcribe wrong number
            n2 = clean["number"] + self.meta.get("delta", 1)
            return {"answer": f"The result is {n2}.", "number": n2}
        if ft == "critic_overcorrect":
            # clean: {"verdict": "accept", "final_number": n, "final_answer": str}
            n2 = clean["final_number"] + self.meta.get("delta", 2)
            return {
                "verdict": "revise",
                "final_number": n2,
                "final_answer": f"The result is {n2}.",
            }
        raise ValueError(f"Unknown fault_type: {ft}")


class NoFault(Fault):
    """A null fault (clean run)."""

    def __init__(self) -> None:
        super().__init__(fault_type="none", target_call_id="", culprit_agent="")

    def fires_at(self, call_id: str) -> bool:  # noqa: D401
        return False


class MultiFault(Fault):
    """Several independent faults in one run (multi-fault traces). Each fires at its own
    target call_id; the composite honours a shared ``suppressed`` set so counterfactual
    suppression of one step works as usual."""

    def __init__(self, faults: List[Fault]) -> None:
        super().__init__(fault_type="multi", target_call_id="", culprit_agent="multi")
        self.faults = list(faults)

    def fires_at(self, call_id: str) -> bool:
        if call_id in self.suppressed:
            return False
        return any(f.fires_at(call_id) for f in self.faults)

    def apply(self, call_id: str, clean: Any) -> Any:
        if call_id in self.suppressed:
            return clean
        out = clean
        for f in self.faults:
            out = f.apply(call_id, out)
        return out
