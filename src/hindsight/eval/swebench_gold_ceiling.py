"""Measure the offline-resolvable ceiling for the Hindsight SWE-bench repair set.

The repair agent targets non-empty, unresolved forensic instances. Before judging any
repair *model*, we must know how many of those instances can resolve **at all** in the
sealed SWE-bench Docker environment -- i.e. how many resolve when handed the dataset's own
gold patch. Some instances need network or are otherwise environment-fragile (for example
``psf__requests-1724``, whose tests hit an external HTTP service and return 503 offline), so
their gold patch fails to resolve and no repair model could ever resolve them either. Those
instances are not fair repair targets.

This module emits gold predictions for exactly the repair target set and (optionally) runs
the official evaluator. The resolved instance ids it discovers are written to a file that the
repair agent consumes via ``--instance-ids-file`` so repair effort is spent only on winnable
instances.

It deliberately reuses :func:`hindsight.eval.swebench_repair_agent.load_failed_cases` so the
target set is identical to what the repair agent would attempt. Run with Docker available::

    python -m hindsight.eval.swebench_gold_ceiling \\
        --out reports/swebench_forensics/gold_ceiling/predictions.jsonl \\
        --report-dir reports/swebench_forensics/gold_ceiling \\
        --resolved-ids-out reports/swebench_forensics/gold_ceiling/resolvable_ids.txt \\
        --run-evaluation --run-id gold_ceiling --max-workers 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .swebench_harness import (
    DEFAULT_DATASET,
    docker_available,
    load_swebench_records,
    run_official_evaluation,
)
from .swebench_repair_agent import DEFAULT_AUDIT, load_failed_cases

GOLD_MODEL_NAME = "gold_ceiling"


def build_gold_predictions(
    instance_ids: Sequence[str],
    records: Mapping[str, Mapping[str, Any]],
) -> Tuple[List[Dict[str, str]], List[str]]:
    """Build gold SWE-bench predictions from dataset records.

    Returns ``(predictions, missing)`` where ``missing`` lists instance ids that have no
    non-empty gold ``patch`` in the dataset (these cannot be evaluated as a ceiling).
    """
    predictions: List[Dict[str, str]] = []
    missing: List[str] = []
    for instance_id in instance_ids:
        record = records.get(instance_id) or {}
        patch = str(record.get("patch") or "")
        if not patch.strip():
            missing.append(instance_id)
            continue
        predictions.append(
            {
                "instance_id": instance_id,
                "model_name_or_path": GOLD_MODEL_NAME,
                "model_patch": patch,
            }
        )
    return predictions, missing


def write_jsonl(rows: Sequence[Mapping[str, Any]], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def parse_resolved_ids(report_path: Path) -> List[str]:
    """Read ``resolved_ids`` from a SWE-bench run summary JSON."""
    data = json.loads(Path(report_path).read_text())
    return [str(x) for x in data.get("resolved_ids", [])]


def find_run_summary(eval_cwd: Path, run_id: str) -> Optional[Path]:
    """Best-effort locate the SWE-bench run summary JSON for ``run_id``.

    The official evaluator writes ``<model_name>.<run_id>.json`` into its working directory.
    """
    eval_cwd = Path(eval_cwd)
    candidates = sorted(eval_cwd.glob(f"*{run_id}*.json"))
    for path in candidates:
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if "resolved_ids" in data:
            return path
    return None


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reports/swebench_forensics/gold_ceiling/predictions.jsonl"),
    )
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET)
    parser.add_argument("--split", default="test")
    parser.add_argument("--instance-id", action="append", dest="instance_ids")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--run-evaluation", action="store_true")
    parser.add_argument("--run-id", default="gold_ceiling")
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--report-dir", type=Path, default=None)
    parser.add_argument(
        "--resolved-ids-out",
        type=Path,
        default=None,
        help="After evaluation, write the resolved (winnable-offline) instance ids here.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    cases = load_failed_cases(args.audit, instance_ids=args.instance_ids, limit=args.limit)
    instance_ids = [str(case["instance_id"]) for case in cases]
    if not instance_ids:
        raise SystemExit("no non-empty, unresolved instances selected from the audit")

    records = load_swebench_records(
        dataset_name=args.dataset_name,
        split=args.split,
        instance_ids=instance_ids,
    )
    predictions, missing = build_gold_predictions(instance_ids, records)
    write_jsonl(predictions, args.out)

    summary = {
        "target_instances": len(instance_ids),
        "gold_predictions_written": len(predictions),
        "missing_gold_patch": missing,
        "prediction_path": str(args.out),
    }
    print(json.dumps(summary, indent=2))

    if not args.run_evaluation:
        print(
            "Gold predictions written. Re-run with --run-evaluation (Docker required) to "
            "measure the resolvable ceiling."
        )
        return

    if not docker_available():
        raise SystemExit("Docker is not available; cannot run SWE-bench evaluation")

    run_official_evaluation(
        args.out,
        dataset_name=args.dataset_name,
        split=args.split,
        run_id=args.run_id,
        max_workers=args.max_workers,
        report_dir=args.report_dir,
        instance_ids=[p["instance_id"] for p in predictions],
    )

    eval_cwd = args.report_dir or (Path("/tmp/hindsight-swebench-replay") / "official-eval")
    summary_path = find_run_summary(eval_cwd, args.run_id)
    if summary_path is None:
        print(
            f"Evaluation finished, but no run summary with resolved_ids was found in {eval_cwd}. "
            "Locate the '<model>.<run_id>.json' summary to read resolved_ids."
        )
        return

    resolved_ids = parse_resolved_ids(summary_path)
    print(f"resolvable-offline ceiling: {len(resolved_ids)}/{len(predictions)} (summary: {summary_path})")
    if args.resolved_ids_out is not None:
        args.resolved_ids_out.parent.mkdir(parents=True, exist_ok=True)
        args.resolved_ids_out.write_text("\n".join(resolved_ids) + ("\n" if resolved_ids else ""))
        print(f"wrote resolvable instance ids -> {args.resolved_ids_out}")


if __name__ == "__main__":
    main()
