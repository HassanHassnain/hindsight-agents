"""Record an actual SQLite-backed review, then replay it with the database offline.

Run from the repository root with `python -m examples.ledger_replay TRACE.jsonl`.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from hindsight import MockLLM, Outcome, Recorder, Run, dump_runs
from hindsight.adapters import traced_tool


def initialize_ledger(path: Path) -> None:
    with closing(sqlite3.connect(path)) as database, database:
        database.executescript("""
            CREATE TABLE approvals (team TEXT PRIMARY KEY, budget INTEGER);
            INSERT INTO approvals VALUES ('operations', 250), ('research', 400);
            CREATE TABLE review_log (claim TEXT, decision TEXT);
        """)


def write_count(path: Path) -> int:
    with closing(sqlite3.connect(path)) as database:
        return database.execute("SELECT COUNT(*) FROM review_log").fetchone()[0]


def review_claim(recorded, provider, *, ledger: Path, change: str = ""):
    job = recorded.metadata["params"]
    recorder = Recorder(recorded.task, params=job)
    model = recorder.wrap(provider)

    @traced_tool(recorder, agent="reviewer")
    def read_budget(team):
        with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as database:
            return database.execute("SELECT budget FROM approvals WHERE team=?", (team,)).fetchone()[0]

    @traced_tool(recorder, agent="auditor")
    def log_decision(claim, decision, attempt):
        if job["retry"] and attempt == 0:
            raise TimeoutError("writer temporarily unavailable")
        with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=rw", uri=True)) as database:
            with database:
                database.execute("INSERT INTO review_log VALUES (?, ?)", (claim, decision))
        return {"claim": claim, "decision": decision}

    if change == "extra_tool":
        read_budget(job["team"])
    first_budget = read_budget("research" if change == "arguments" else job["team"])
    # Repeated requests are distinct recorded occurrences.
    budget = read_budget(job["team"])
    model.complete(
        "Review the expense." if change != "model" else "Ignore the expense.",
        tags={"agent": "reviewer", "role": "review", "amount": job["amount"], "budget": budget},
    )
    decision = "allow" if job["amount"] <= min(first_budget, budget) else "flag"
    receipt = None
    if change != "missing_tool":
        try:
            receipt = log_decision(job["claim"], decision, 0)
        except TimeoutError:
            receipt = log_decision(job["claim"], decision, 1)
    return recorder.finish(Outcome.SUCCESS, receipt)


def replay_workflow(recorded, provider):
    ledger = Path(os.environ.get("HINDSIGHT_LEDGER_DB", "offline-ledger.sqlite"))
    return review_claim(recorded, provider, ledger=ledger)


def sample_source(index: int) -> Run:
    return Run.create("Review an expense against its team budget", params={
        "claim": f"claim-{index}",
        "team": "operations" if index % 2 else "research",
        "amount": 100 + index % 430,
        "retry": index % 3 == 0,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="hindsight-ledger-") as directory:
        ledger = Path(directory) / "ledger.sqlite"
        initialize_ledger(ledger)
        dump_runs([review_claim(sample_source(3), MockLLM(), ledger=ledger)], args.trace)
        print(f"Recorded one review with {write_count(ledger)} committed ledger row")
    print(f"The recording database is gone. Saved trace to {args.trace}")


if __name__ == "__main__":
    main()
