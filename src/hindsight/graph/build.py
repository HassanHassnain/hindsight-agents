"""Build a directed execution graph from a trace.

Nodes are events; edges encode (a) the call hierarchy (``parent_id``) and (b) the
data flow (``consumes``). This graph is what the learned attributors reason over
and what the dashboard renders.
"""

from __future__ import annotations

import networkx as nx

from ..corpus.agents import get_call_id
from ..schema import Run


def build_graph(run: Run) -> nx.DiGraph:
    g = nx.DiGraph()
    for ev in run.ordered():
        g.add_node(
            ev.id,
            agent=ev.agent,
            type=ev.type.value,
            name=ev.name,
            step_index=ev.step_index,
            call_id=get_call_id(ev),
            error=ev.error,
            output=ev.output,
        )
    for ev in run.ordered():
        if ev.parent_id and g.has_node(ev.parent_id):
            g.add_edge(ev.parent_id, ev.id, kind="call")
        for c in ev.consumes:
            if g.has_node(c):
                g.add_edge(c, ev.id, kind="data")
    return g
