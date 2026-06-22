"""Common interface for failure attributors.

Every attributor maps a failed :class:`Run` to an :class:`Attribution`: a guess at
the culprit agent and the decisive step. Methods that need training implement
:meth:`Attributor.fit`; the rest leave it as a no-op.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..schema import Run


@dataclass
class Attribution:
    run_id: str
    method: str
    predicted_agent: Optional[str] = None
    predicted_event_id: Optional[str] = None
    predicted_step_index: Optional[int] = None
    agent_scores: Dict[str, float] = field(default_factory=dict)
    overhead_s: float = 0.0
    extra_runs: int = 0  # how many extra executions this attribution required


class Attributor(ABC):
    name: str = "base"
    requires_training: bool = False

    def fit(self, runs: List[Run]) -> "Attributor":
        """Train on labeled runs. Default: nothing to do."""
        return self

    @abstractmethod
    def attribute(self, run: Run) -> Attribution:
        raise NotImplementedError

    def attribute_many(self, runs: List[Run]) -> List[Attribution]:
        return [self.attribute(r) for r in runs]
