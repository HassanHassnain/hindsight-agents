"""LangGraph / LangChain adapter (optional).

Instruments a LangGraph app via the LangChain callback system — the OTel-style
interception point — so no agent code needs to change. Pass the handler through
the run config:

    from hindsight import Recorder
    from hindsight.adapters.langgraph import HindsightCallbackHandler

    rec = Recorder(task="...", app="my_langgraph_app")
    handler = HindsightCallbackHandler(rec)
    result = graph.invoke(inputs, config={"callbacks": [handler]})
    run = rec.finish(outcome=..., final_output=result)

Requires ``pip install 'hindsight-agents[langgraph]'``. Imported lazily so the
dependency is only needed when actually used.
"""

from __future__ import annotations

import time
from typing import Dict

from ..recorder.recorder import Recorder


def _make_handler_class():
    try:
        from langchain_core.callbacks import BaseCallbackHandler
    except ImportError as e:  # pragma: no cover - optional dep
        raise ImportError(
            "The LangGraph adapter needs langchain-core. "
            "Install with: pip install 'hindsight-agents[langgraph]'"
        ) from e

    class _Handler(BaseCallbackHandler):
        def __init__(self, recorder: Recorder):
            self.rec = recorder
            self._starts: Dict[str, float] = {}
            self._current_agent = "system"

        # node / chain transitions carry the active agent name in LangGraph
        def on_chain_start(self, serialized, inputs, **kwargs):
            name = (kwargs.get("name") or (serialized or {}).get("name") or "")
            if name:
                self._current_agent = name

        def on_llm_start(self, serialized, prompts, **kwargs):
            self._starts[str(kwargs.get("run_id"))] = time.time()

        def on_llm_end(self, response, **kwargs):
            from ..providers.base import LLMResponse

            text = ""
            try:
                text = response.generations[0][0].text
            except Exception:
                text = str(response)
            self.rec.log_llm(
                LLMResponse(text=text, model="langchain"),
                prompt="<langchain>", agent=self._current_agent, name="llm",
                start_ts=self._starts.get(str(kwargs.get("run_id"))),
            )

        def on_tool_start(self, serialized, input_str, **kwargs):
            self._starts["tool:" + str(kwargs.get("run_id"))] = time.time()

        def on_tool_end(self, output, **kwargs):
            name = str(kwargs.get("name", "tool"))
            self.rec.tool(name, {"input": kwargs.get("inputs")}, output,
                          agent=self._current_agent)

    return _Handler


def HindsightCallbackHandler(recorder: Recorder):  # noqa: N802 (factory mimics a class)
    """Create a LangChain callback handler that records into ``recorder``."""
    handler_cls = _make_handler_class()
    return handler_cls(recorder)


class GraphTrace:
    """Structured recorder for LangGraph nodes.

    The callback handler above is the zero-touch integration; ``GraphTrace`` is the
    explicit one used when you want rich events (stable call_ids, data-flow ``consumes``,
    JSON outputs) so the full Hindsight attribution / replay / report stack applies to
    a real graph run. Each node calls ``reason(...)`` (an LLM step) or ``tool(...)``.
    """

    def __init__(self, task: str, *, app: str = "langgraph_app",
                 params: Dict = None, seed: int = 0):
        self.rec = Recorder(task=task, app=app, params=params or {}, seed=seed)

    @property
    def run(self):
        return self.rec.run

    def reason(self, agent: str, role: str, call_id: str, output_obj, consumes=None) -> str:
        import json

        from ..providers.base import LLMResponse
        ev = self.rec.log_llm(LLMResponse(text=json.dumps(output_obj), model="langgraph"),
                              prompt=role, agent=agent, name=role,
                              tags={"call_id": call_id}, consumes=consumes or [])
        ev.metadata["call_id"] = call_id
        return ev.id

    def tool(self, agent: str, name: str, call_id: str, args: Dict, result, consumes=None) -> str:
        ev = self.rec.tool(name, args, result, agent=agent, consumes=consumes or [])
        ev.metadata["call_id"] = call_id
        return ev.id

    def finish(self, outcome, final_output, expected_output):
        return self.rec.finish(outcome, final_output=final_output,
                               expected_output=expected_output)
