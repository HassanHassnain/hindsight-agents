"""Evaluation harness.

Splits the corpus (stratified by fault type), trains the learnable attributors on
the train split, evaluates *every* attributor on the held-out test split, and
returns a comparable results table plus a per-fault-type breakdown.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..attribution import default_attributors
from ..attribution.base import Attributor
from ..schema import Run
from .metrics import MethodScore, by_fault_type, score


def stratified_split(
    runs: List[Run], train_frac: float = 0.6, seed: int = 0
) -> Tuple[List[Run], List[Run]]:
    rng = random.Random(seed)
    buckets: Dict[str, List[Run]] = {}
    for r in runs:
        key = r.ground_truth.fault_type if r.ground_truth else "?"
        buckets.setdefault(key, []).append(r)
    train, test = [], []
    for key, group in buckets.items():
        group = list(group)
        rng.shuffle(group)
        k = int(round(len(group) * train_frac))
        train.extend(group[:k])
        test.extend(group[k:])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


@dataclass
class EvalResult:
    rows: List[MethodScore]
    train_size: int
    test_size: int
    by_fault: Dict[str, Dict[str, Dict[str, float]]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "train_size": self.train_size,
            "test_size": self.test_size,
            "rows": [vars(r) for r in self.rows],
            "by_fault": self.by_fault,
        }

    def to_markdown(self) -> str:
        hdr = (
            "| Method | Agent acc | Step acc | Overhead (ms) | Extra runs |\n"
            "|---|---:|---:|---:|---:|"
        )
        lines = [hdr]
        for r in self.rows:
            lines.append(
                f"| {r.method} | {r.agent_acc:.3f} | {r.step_acc:.3f} | "
                f"{r.avg_overhead_ms:.2f} | {r.avg_extra_runs:.1f} |"
            )
        return "\n".join(lines)

    def to_table(self) -> str:
        w = max(len(r.method) for r in self.rows) + 2
        out = [f"{'method':<{w}}{'agent_acc':>11}{'step_acc':>10}{'overhead_ms':>13}{'extra':>8}"]
        out.append("-" * len(out[0]))
        for r in self.rows:
            out.append(
                f"{r.method:<{w}}{r.agent_acc:>11.3f}{r.step_acc:>10.3f}"
                f"{r.avg_overhead_ms:>13.2f}{r.avg_extra_runs:>8.1f}"
            )
        return "\n".join(out)


def evaluate(
    runs: List[Run],
    attributors: Optional[List[Attributor]] = None,
    train_frac: float = 0.6,
    seed: int = 0,
    breakdown_methods: Optional[List[str]] = None,
) -> EvalResult:
    attributors = attributors if attributors is not None else default_attributors()
    train, test = stratified_split(runs, train_frac=train_frac, seed=seed)

    rows: List[MethodScore] = []
    by_fault: Dict[str, Dict[str, Dict[str, float]]] = {}
    breakdown_methods = breakdown_methods or ["counterfactual", "learned_gbm", "learned_logreg"]

    for attr in attributors:
        if attr.requires_training:
            attr.fit(train)
        attrs = attr.attribute_many(test)
        rows.append(score(attr.name, attrs, test))
        if attr.name in breakdown_methods:
            by_fault[attr.name] = by_fault_type(attrs, test)

    rows.sort(key=lambda r: (r.agent_acc, r.step_acc))
    return EvalResult(rows=rows, train_size=len(train), test_size=len(test), by_fault=by_fault)
