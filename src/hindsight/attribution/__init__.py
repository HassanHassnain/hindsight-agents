"""Failure attributors and a factory."""

from __future__ import annotations

from typing import Any

from .base import Attribution, Attributor
from .counterfactual import CounterfactualAttributor
from .heuristic import HeuristicAttributor
from .learned import LearnedAttributor
from .llm_judge import LLMJudgeAttributor
from .nonoracle import ConsistencyAttributor, NonOracleCounterfactualAttributor

__all__ = [
    "Attribution",
    "Attributor",
    "HeuristicAttributor",
    "LLMJudgeAttributor",
    "CounterfactualAttributor",
    "ConsistencyAttributor",
    "NonOracleCounterfactualAttributor",
    "LearnedAttributor",
    "get_attributor",
    "default_attributors",
]


def get_attributor(name: str, **kwargs: Any) -> Attributor:
    name = name.lower()
    if name.startswith("heuristic"):
        strategy = kwargs.pop("strategy", name.split("_", 1)[1] if "_" in name else "last")
        return HeuristicAttributor(strategy=strategy, **kwargs)
    if name.startswith("llm_judge") or name == "judge":
        return LLMJudgeAttributor(**kwargs)
    if name == "counterfactual":
        return CounterfactualAttributor()
    if name.startswith("consistency"):
        return ConsistencyAttributor(strict=name.endswith("strict"))
    if name in ("nonoracle_cf", "nonoracle", "nonoracle_counterfactual"):
        return NonOracleCounterfactualAttributor(strict=kwargs.pop("strict", False))
    if name.startswith("learned"):
        model = kwargs.pop("model", name.split("_", 1)[1] if "_" in name else "logreg")
        return LearnedAttributor(model=model, **kwargs)
    if name == "gnn":
        from .gnn import GNNAttributor  # optional (torch + torch_geometric)

        return GNNAttributor(**kwargs)
    raise ValueError(f"Unknown attributor '{name}'.")


def default_attributors():
    """The standard line-up used by the evaluation harness (all offline/CPU)."""
    return [
        HeuristicAttributor("random"),
        HeuristicAttributor("last"),
        HeuristicAttributor("first"),
        LLMJudgeAttributor(strategy="all_at_once"),
        LearnedAttributor(model="logreg", target="step"),
        LearnedAttributor(model="gbm", target="step"),
        CounterfactualAttributor(),
    ]
