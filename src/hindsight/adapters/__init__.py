"""Framework adapters. The generic helpers are always available; LangGraph is
imported on demand."""

from .generic import instrument_provider, traced_tool

__all__ = ["instrument_provider", "traced_tool", "HindsightCallbackHandler"]


def __getattr__(name):  # lazy export so importing this package never needs langchain
    if name == "HindsightCallbackHandler":
        from .langgraph import HindsightCallbackHandler

        return HindsightCallbackHandler
    raise AttributeError(name)
