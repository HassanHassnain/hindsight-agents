"""LLM-as-judge baseline (the standard approach in the literature).

Implements the three prompting strategies studied by Who&When and "Seeing the
Whole Elephant": *all-at-once*, *step-by-step*, and *binary-search*. With a real
backend (``--provider local`` on your GPUs, or anthropic/openai) these run for
real and reproduce paper-style accuracy (best published: ~53.5% agent-level /
~14.2% step-level).

With the default offline mock model there is no real reasoning, so the judge falls
back to the well-documented *recency bias* of LLM judges (blame the last
substantive step). That keeps the offline number reproducible and honest; it is
labeled as such in the results.
"""

from __future__ import annotations

import time
from typing import Optional

from ..corpus.agents import parse_json
from ..graph.features import candidate_events
from ..providers.base import LLMProvider
from ..providers.mock import MockLLM
from ..schema import EventType, Run
from .base import Attribution, Attributor


def _render_trace(run: Run, max_chars: int = 4000) -> str:
    lines = [f"TASK: {run.task}", f"FINAL OUTPUT: {run.final_output}", "TRACE:"]
    for ev in run.ordered():
        out = str(ev.output)
        if len(out) > 200:
            out = out[:200] + "..."
        lines.append(f"  [{ev.step_index}] agent={ev.agent} type={ev.type.value} "
                     f"name={ev.name} output={out}")
    text = "\n".join(lines)
    return text[:max_chars]


class LLMJudgeAttributor(Attributor):
    def __init__(self, provider: Optional[LLMProvider] = None, strategy: str = "all_at_once"):
        self.provider = provider or MockLLM()
        self.strategy = strategy
        self.name = f"llm_judge_{strategy}"

    def _prompt(self, run: Run) -> str:
        agents = ", ".join(run.agents)
        base = (
            f"You are debugging a failed multi-agent run. Agents: {agents}.\n"
            f"{_render_trace(run)}\n\n"
        )
        if self.strategy == "step_by_step":
            base += "Examine each step in order and find the first decisive mistake.\n"
        elif self.strategy == "binary_search":
            base += "Use binary search over the steps to locate the decisive mistake.\n"
        else:
            base += "Analyze the whole trace at once.\n"
        base += (
            'Reply ONLY as JSON: '
            '{"culprit_agent": "<agent>", "decisive_step_index": <int>}'
        )
        return base

    def _fallback(self, run: Run) -> Attribution:
        # Recency bias: blame the last substantive (non-final) step.
        cands = [e for e in candidate_events(run) if e.type != EventType.FINAL]
        ev = cands[-1] if cands else None
        return Attribution(
            run_id=run.run_id, method=self.name,
            predicted_agent=ev.agent if ev else None,
            predicted_event_id=ev.id if ev else None,
            predicted_step_index=ev.step_index if ev else None,
        )

    def attribute(self, run: Run) -> Attribution:
        t0 = time.time()
        resp = self.provider.complete(self._prompt(run), tags={"role": "judge"}, max_tokens=128)
        parsed = parse_json(resp.text)
        agent = parsed.get("culprit_agent")
        step = parsed.get("decisive_step_index")

        if agent in run.agents and isinstance(step, int):
            ev = next((e for e in run.ordered() if e.step_index == step), None)
            attr = Attribution(
                run_id=run.run_id, method=self.name,
                predicted_agent=agent,
                predicted_event_id=ev.id if ev else None,
                predicted_step_index=step,
            )
        else:
            attr = self._fallback(run)  # mock model / unparseable -> recency bias

        attr.overhead_s = time.time() - t0
        return attr
