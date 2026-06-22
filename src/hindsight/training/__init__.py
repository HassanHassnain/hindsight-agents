"""GPU-tier training (GNN attributor + QLoRA LM tracer). Optional deps."""

from .dataset import build_tracer_jsonl, load_corpus, trace_to_text

__all__ = ["build_tracer_jsonl", "load_corpus", "trace_to_text"]
