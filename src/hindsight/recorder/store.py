"""Trace store: persist and load runs as JSONL."""

from __future__ import annotations

import os
from typing import List, Optional

from ..schema import Run, dump_runs, load_runs


class TraceStore:
    """A directory-backed collection of recorded runs (one JSONL file each)."""

    def __init__(self, root: str = "data/runs"):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def save_run(self, run: Run, name: Optional[str] = None) -> str:
        name = name or run.run_id
        path = os.path.join(self.root, f"{name}.jsonl")
        dump_runs([run], path)
        return path

    def load_run(self, path: str) -> Run:
        runs = load_runs(path)
        if not runs:
            raise ValueError(f"No run found in {path}")
        return runs[0]

    def list_runs(self) -> List[str]:
        return sorted(
            os.path.join(self.root, f) for f in os.listdir(self.root) if f.endswith(".jsonl")
        )
