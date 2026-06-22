"""Hindsight — record, replay, and automatically attribute failures in
multi-agent LLM systems.

Public API (all CPU-only / offline; heavier GPU pieces live in submodules and are
imported on demand):

    from hindsight import Recorder, TraceStore, replay, get_provider
    from hindsight.corpus import generate, run_app
    from hindsight.attribution import get_attributor
    from hindsight.eval import evaluate
"""

from __future__ import annotations

__version__ = "0.1.0"

from .providers import LLMProvider, LLMResponse, MockLLM, get_provider
from .recorder import Recorder, RecordingProvider, TraceStore
from .replay import CachedProvider, ReplayResult, ResponseCache, replay
from .schema import (
    Event,
    EventType,
    GroundTruth,
    Outcome,
    Run,
    dump_runs,
    load_runs,
)

__all__ = [
    "__version__",
    # schema
    "Event",
    "EventType",
    "Outcome",
    "Run",
    "GroundTruth",
    "dump_runs",
    "load_runs",
    # providers
    "LLMProvider",
    "LLMResponse",
    "MockLLM",
    "get_provider",
    # recording / replay
    "Recorder",
    "RecordingProvider",
    "TraceStore",
    "replay",
    "ReplayResult",
    "ResponseCache",
    "CachedProvider",
]
