"""Simple, training-free heuristic baselines.

These encode the kind of rules engineers reach for first ("blame the last step",
"blame the noisiest agent"). They set the floor that learned/causal methods must
beat.
"""

from __future__ import annotations

import random
import time

from ..graph.features import candidate_events
from ..schema import Run
from .base import Attribution, Attributor


class HeuristicAttributor(Attributor):
    def __init__(self, strategy: str = "last"):
        self.strategy = strategy
        self.name = f"heuristic_{strategy}"

    def attribute(self, run: Run) -> Attribution:
        t0 = time.time()
        cands = candidate_events(run)
        if not cands:
            return Attribution(run.run_id, self.name, overhead_s=time.time() - t0)

        if self.strategy == "last":
            ev = cands[-1]
        elif self.strategy == "first":
            ev = cands[0]
        elif self.strategy == "longest_output":
            ev = max(cands, key=lambda e: len(str(e.output)))
        elif self.strategy == "random":
            rng = random.Random(hash(run.run_id) & 0xFFFFFFFF)
            ev = rng.choice(cands)
        else:
            raise ValueError(f"Unknown heuristic strategy: {self.strategy}")

        return Attribution(
            run_id=run.run_id,
            method=self.name,
            predicted_agent=ev.agent,
            predicted_event_id=ev.id,
            predicted_step_index=ev.step_index,
            overhead_s=time.time() - t0,
        )
