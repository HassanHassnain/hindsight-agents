"""CrewAI adapter (wrapper).

CrewAI exposes ``step_callback`` and ``task_callback`` hooks on a ``Crew``; this tracer
turns those callbacks into Hindsight events so the full attribution / report / viewer
stack applies to a CrewAI run. We do **not** import or install CrewAI here (it pulls a
heavy dependency tree — litellm / chromadb / onnxruntime — that would churn this venv);
the tracer is duck-typed and import-safe, and the runnable proxy for a non-LangGraph crew
is ``examples/otel_import_demo.py`` (a CrewAI-style crew via the generic adapter + OTel).

Usage with a real CrewAI install (`pip install crewai`):

    from hindsight.adapters.crewai import CrewAITracer
    tr = CrewAITracer("Research and summarize X", app="crewai")
    crew = Crew(agents=[...], tasks=[...],
                step_callback=tr.step_callback, task_callback=tr.task_callback)
    result = crew.kickoff()
    run = tr.finish(outcome, final_output={"answer": str(result)}, expected_output={...})
    # then: hindsight.report.failure_report(run) / viewer / attribution
"""

from __future__ import annotations

from typing import Any, Optional

from ..recorder.recorder import Recorder


def _agent_name(obj: Any) -> str:
    ag = getattr(obj, "agent", None)
    for attr in ("role", "name"):
        v = getattr(ag, attr, None) or getattr(obj, attr, None)
        if v:
            return str(v)
    return "agent"


def _text(obj: Any) -> str:
    for attr in ("output", "return_values", "result", "raw", "text", "log"):
        v = getattr(obj, attr, None)
        if v:
            return str(v)
    return str(obj)


class CrewAITracer:
    """Records a CrewAI crew run into a Hindsight :class:`Run` via crew callbacks."""

    def __init__(self, task: str, *, app: str = "crewai", params: Optional[dict] = None):
        self.rec = Recorder(task=task, app=app, params=params or {})
        self._i = 0

    @property
    def run(self):
        return self.rec.run

    def step_callback(self, step_output: Any) -> None:
        """Wire to ``Crew(step_callback=...)``. Records each agent action / tool result."""
        agent = _agent_name(step_output)
        tool = getattr(step_output, "tool", None) or getattr(step_output, "tool_name", None)
        cid = f"step:{self._i}"
        if tool:
            ev = self.rec.tool(str(tool), {"args": getattr(step_output, "tool_input", None)},
                               _text(step_output), agent=agent)
        else:
            from ..providers.base import LLMResponse
            ev = self.rec.log_llm(LLMResponse(text=_text(step_output), model="crewai"),
                                  prompt="<crewai>", agent=agent, name="step",
                                  tags={"call_id": cid})
        ev.metadata["call_id"] = cid
        self._i += 1

    def task_callback(self, task_output: Any) -> None:
        """Wire to ``Crew(task_callback=...)``. Records each completed task's output."""
        cid = f"task:{self._i}"
        ev = self.rec.step(agent=_agent_name(task_output), name="task_complete",
                           output=_text(task_output))
        ev.metadata["call_id"] = cid
        self._i += 1

    def finish(self, outcome, final_output, expected_output):
        return self.rec.finish(outcome, final_output=final_output, expected_output=expected_output)
