"""Deterministic replay engine.

``replay(run)`` re-executes the *same* program that produced ``run``, but serves
every model response from the recorded :class:`ResponseCache`. Because responses
are pinned, the replay is deterministic regardless of provider stochasticity, and
we can measure exactly how faithfully a run reproduces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from ..providers.base import LLMProvider
from ..schema import EventType, Run
from .cache import CachedProvider, ResponseCache


@dataclass
class ReplayResult:
    """Outcome of replaying a run."""

    replayed_run: Run
    n_llm_calls: int
    matches: int
    hits: int
    misses: int
    outcome_match: bool
    mismatched_steps: List[int] = field(default_factory=list)

    @property
    def determinism(self) -> float:
        """Fraction of model calls that reproduced the recorded output exactly."""
        if self.n_llm_calls == 0:
            return 1.0
        return self.matches / self.n_llm_calls

    @property
    def is_deterministic(self) -> bool:
        return self.outcome_match and self.determinism >= 0.999


def replay(run: Run, fallback: Optional[LLMProvider] = None) -> ReplayResult:
    """Replay ``run`` from its response cache and compare against the original."""
    from ..corpus.agents import fault_from_spec, run_app  # lazy import to avoid a cycle

    cache = ResponseCache.from_run(run)
    cached = CachedProvider(cache, fallback=fallback)

    app = run.metadata.get("app")
    params = run.metadata.get("params", {})
    seed = run.metadata.get("seed", 0)
    if app is None:
        raise ValueError("Run has no 'app' in metadata; cannot replay programmatically.")

    # LLM responses are served from the cache; the fault is rebuilt from the run so
    # tool-level corruption (e.g. a faulty calculator) reproduces identically too.
    fault = fault_from_spec(run.metadata.get("fault_spec"))
    replayed = run_app(app, params, provider=cached, fault=fault, seed=seed)

    orig_llm = [e for e in run.ordered() if e.type == EventType.LLM_CALL]
    new_llm = [e for e in replayed.ordered() if e.type == EventType.LLM_CALL]

    matches = 0
    mismatched: List[int] = []
    for i, oe in enumerate(orig_llm):
        ne = new_llm[i] if i < len(new_llm) else None
        if ne is not None and ne.output == oe.output:
            matches += 1
        else:
            mismatched.append(oe.step_index)

    return ReplayResult(
        replayed_run=replayed,
        n_llm_calls=len(orig_llm),
        matches=matches,
        hits=cached.hits,
        misses=cached.misses,
        outcome_match=(replayed.outcome == run.outcome),
        mismatched_steps=mismatched,
    )
