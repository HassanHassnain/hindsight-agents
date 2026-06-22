"""Minimal local-model repair loop scaffold for SWE-bench forensic cases.

This does not claim repair results unless a local code-model command is explicitly provided:

    HINDSIGHT_REPAIR_MODEL_CMD="ollama run qwen2.5-coder:7b" \
        python analysis/swebench_repair_loop.py

The command receives a repair prompt on stdin and must return a unified diff on stdout.
The script records prompts/results under ``reports/swebench_forensics/repair_loop``.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from unidiff import PatchSet

from hindsight.eval.swebench_harness import checkout_swebench_instance, load_swebench_records


DEFAULT_AUDIT = Path("reports/swebench_forensics/swebench_forensic_audit.json")
DEFAULT_OUT_DIR = Path("reports/swebench_forensics/repair_loop")


def load_dataset_records(instance_ids: List[str]) -> Dict[str, Dict[str, Any]]:
    return load_swebench_records(instance_ids=instance_ids)


def choose_cases(audit: Dict[str, Any], limit: int) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = []
    seen = set()
    for row in audit["instances"]:
        if row["empty_patch"]:
            continue
        category = row["primary_category"]
        if category in seen:
            continue
        selected.append(row)
        seen.add(category)
        if len(selected) >= limit:
            return selected
    for row in audit["instances"]:
        if row["empty_patch"] or row in selected:
            continue
        selected.append(row)
        if len(selected) >= limit:
            break
    return selected


def build_prompt(case: Dict[str, Any], record: Dict[str, Any]) -> str:
    return f"""You are repairing a SWE-bench task. Return only a unified diff.

Instance: {case['instance_id']}
Repository: {record.get('repo')}
Base commit: {record.get('base_commit')}

Problem statement:
{record.get('problem_statement', '')}

Hindsight blamed-step files:
{', '.join(case.get('blamed_step_files') or [])}

Files edited by failed replay patch:
{', '.join(case.get('files_edited') or [])}

Failed replay patch excerpt:
```diff
{case.get('patch_excerpt', '')[:4000]}
```

Official test/log excerpt after failed replay patch:
```text
{case.get('representative_log_excerpt', '')[-4000:]}
```

Instructions:
- Inspect the problem statement and failure output.
- Produce a minimal source-code patch as a unified diff.
- Do not include markdown, explanations, or tests unless needed for the fix.
- Use paths relative to the repository root.
"""


def parse_unified_diff(text: str) -> Tuple[bool, Optional[str]]:
    try:
        PatchSet(text.splitlines(True))
        return bool(text.strip()), None
    except Exception as exc:
        return False, str(exc)


def run_model(command: str, prompt: str, timeout: int) -> str:
    proc = subprocess.run(
        shlex.split(command),
        input=prompt,
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-2000:] or f"model command exited {proc.returncode}")
    return proc.stdout


def git_apply_check(record: Dict[str, Any], patch: str, work_dir: Path, instance_id: str) -> bool:
    worktree = work_dir / instance_id
    checkout_swebench_instance(record, worktree)
    proc = subprocess.run(
        ["git", "apply", "--check", "-"],
        cwd=worktree,
        input=patch,
        text=True,
        capture_output=True,
    )
    return proc.returncode == 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/hindsight-swebench-repair-loop"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    audit = json.loads(args.audit.read_text())
    cases = choose_cases(audit, args.limit)
    records = load_dataset_records([case["instance_id"] for case in cases])
    command = os.environ.get("HINDSIGHT_REPAIR_MODEL_CMD")
    results = []
    for case in cases:
        instance_id = case["instance_id"]
        record = records.get(instance_id, {})
        prompt = build_prompt(case, record)
        prompt_path = args.out_dir / f"{instance_id}.prompt.txt"
        prompt_path.write_text(prompt)
        row: Dict[str, Any] = {
            "instance_id": instance_id,
            "category": case["primary_category"],
            "prompt_path": str(prompt_path),
            "iterations": 0,
            "model_command": command,
            "status": "not_run_no_local_model",
            "patch_valid": None,
            "apply_check": None,
            "resolved": None,
        }
        if command:
            row["iterations"] = 1
            try:
                patch = run_model(command, prompt, args.timeout)
                patch_path = args.out_dir / f"{instance_id}.candidate.diff"
                patch_path.write_text(patch)
                valid, error = parse_unified_diff(patch)
                row["patch_valid"] = valid
                row["parse_error"] = error
                if valid and record:
                    row["apply_check"] = git_apply_check(record, patch, args.work_dir, instance_id)
                row["status"] = "candidate_generated"
            except Exception as exc:
                row["status"] = "model_or_validation_error"
                row["error"] = str(exc)
        results.append(row)

    summary = {
        "cases": len(results),
        "model_available": bool(command),
        "apply_rate": (
            sum(r.get("apply_check") is True for r in results)
            / max(1, sum(r.get("apply_check") is not None for r in results))
        ),
        "syntax_or_diff_valid_rate": (
            sum(r.get("patch_valid") is True for r in results)
            / max(1, sum(r.get("patch_valid") is not None for r in results))
        ),
        "test_execution_rate": 0.0,
        "resolved_count": 0,
        "note": (
            "No local model command provided; prompts were generated only."
            if not command
            else "Generated candidates were only format/apply checked; run official evaluation separately."
        ),
    }
    output = {"summary": summary, "results": results}
    (args.out_dir / "repair_loop_results.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"wrote {args.out_dir / 'repair_loop_results.json'}")


if __name__ == "__main__":
    main()
