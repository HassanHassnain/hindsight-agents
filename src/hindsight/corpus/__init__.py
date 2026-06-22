"""Demo multi-agent app, fault injection, and corpus generation."""

from .agents import APPS, compute_aggregate, fault_from_spec, get_call_id, run_app
from .bugs import CULPRIT_BY_TYPE, FAULT_TYPES, Fault, NoFault
from .generate import generate

__all__ = [
    "APPS",
    "run_app",
    "compute_aggregate",
    "get_call_id",
    "fault_from_spec",
    "Fault",
    "NoFault",
    "FAULT_TYPES",
    "CULPRIT_BY_TYPE",
    "generate",
]
