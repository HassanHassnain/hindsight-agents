"""SWE-bench reproducible-replay harness for TraceElephant.

TraceElephant's SWE-agent traces contain real ``str_replace_editor`` and ``bash`` tool
calls over SWE-bench repos. This module reconstructs those edits, checks out the matching
SWE-bench base commit, emits real ``model_patch`` prediction records, and can hand those
records to the official Docker-based SWE-bench evaluator.

Run with Docker available:
    python -m hindsight.eval.swebench_harness --traces swe-agent --out preds.jsonl
    python -m swebench.harness.run_evaluation \
        --dataset_name princeton-nlp/SWE-bench --predictions_path preds.jsonl \
        --run_id hindsight_toolverified --max_workers 4

Oracle-style counterfactual suppression (one prediction per instance, labels from
TraceElephant metadata):
    python -m hindsight.eval.swebench_harness --traces swe-agent --out cf_preds.jsonl \
        --skip-ground-truth-step --run-evaluation --run-id hindsight_cf
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from ..schema import Run
from .traceelephant import COLLECTIONS

DEFAULT_DATASET = "princeton-nlp/SWE-bench"
DEFAULT_WORK_DIR = Path(tempfile.gettempdir()) / "hindsight-swebench-replay"


def docker_available() -> bool:
    try:
        r = subprocess.run(["docker", "info"], capture_output=True, timeout=8)
        return r.returncode == 0
    except Exception:
        return False


def docker_subprocess_env() -> Dict[str, str]:
    """Environment for Docker Python clients.

    Docker CLI contexts are not automatically honored by docker-py. If DOCKER_HOST is not
    already set, copy the active CLI context's socket into the subprocess environment.
    """
    env = os.environ.copy()
    if env.get("DOCKER_HOST"):
        return env
    try:
        proc = subprocess.run(["docker", "context", "inspect"], text=True,
                              capture_output=True, timeout=8)
        if proc.returncode == 0:
            ctx = json.loads(proc.stdout)
            host = ctx[0].get("Endpoints", {}).get("docker", {}).get("Host")
            if host:
                env["DOCKER_HOST"] = host
    except Exception:
        pass
    return env


def _tool_calls(step: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = step.get("output") if isinstance(step, dict) else None
    if isinstance(out, dict):
        msg = (out.get("choices") or [{}])[0].get("message", {})
        return msg.get("tool_calls") or []
    return []


def _tool_calls_from_raw_step(step: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return tool calls from a raw TraceElephant step.

    TraceElephant stores the full function call in ``tool_logs``. The model output also
    contains calls for many steps, but some edit steps have empty output content, so the raw
    tool log is the source of truth.
    """
    logs = step.get("tool_logs")
    if isinstance(logs, list) and logs:
        return logs
    out = step.get("output")
    if isinstance(out, dict):
        msg = (out.get("choices") or [{}])[0].get("message", {})
        calls = msg.get("tool_calls")
        if isinstance(calls, list):
            return calls
    return []


def _parse_tool_call(call: Dict[str, Any]) -> Dict[str, Any]:
    fn = call.get("function") or {}
    raw_args = fn.get("arguments") or "{}"
    try:
        args = json.loads(raw_args)
    except json.JSONDecodeError:
        args = {}
    return {"name": fn.get("name"), "args": args, "id": call.get("id")}


def load_traceelephant_raw_traces(
    collection: str = "swe-agent",
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Load raw TraceElephant traces with untruncated tool logs."""
    if collection == "all":
        wanted = set(COLLECTIONS.values())
    else:
        wanted = {COLLECTIONS.get(collection, collection)}

    from huggingface_hub import hf_hub_download

    zpath = hf_hub_download("TraceElephant/TraceElephant", "data.zip", repo_type="dataset")
    traces: List[Dict[str, Any]] = []
    with zipfile.ZipFile(zpath) as zf:
        metas = sorted(
            n for n in zf.namelist()
            if n.endswith("trace_metadata.json") and any(w in n for w in wanted)
        )
        for meta_name in metas:
            md = json.load(zf.open(meta_name))
            steps_name = meta_name.replace("trace_metadata.json", "step_records.json")
            steps = json.load(zf.open(steps_name))
            collection_name = meta_name.split("/")[1]
            instance_id = md.get("task_id", meta_name.split("/")[2])
            traces.append({
                "run_id": f"{collection_name}:{instance_id}",
                "collection": collection_name,
                "instance_id": instance_id,
                "metadata": md,
                "steps": steps,
            })
            if limit and len(traces) >= limit:
                break
    return traces


def reconstruct_actions(run: Run) -> List[Dict[str, Any]]:
    """Recover the agent's tool actions from a TraceElephant Run (no Docker needed).

    Each event's output text holds the model tool-call; this returns the ordered action
    list (tool name + parsed args) that a container would replay against the repo.
    """
    actions = []
    for ev in run.ordered():
        args = None
        try:
            obj = json.loads(ev.output) if isinstance(ev.output, str) else ev.output
        except Exception:
            obj = None
        actions.append({"step": ev.step_index, "agent": ev.agent, "name": ev.name,
                        "args_present": bool(args or (isinstance(obj, dict))),
                        "summary": str(ev.output)[:120]})
    return actions


def reconstruct_raw_actions(steps: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    actions = []
    for step in steps:
        for call in _tool_calls_from_raw_step(step):
            parsed = _parse_tool_call(call)
            actions.append({
                "step_id": step.get("step_id"),
                "agent": step.get("agent_name"),
                "name": parsed["name"],
                "args": parsed["args"],
            })
    return actions


_FAIL_MARKERS = ("traceback (most recent call last)", "assertionerror", "error:",
                 "no such file", "command failed", "did not appear verbatim",
                 "failed", "exception", "no replacement was performed")


def error_evidence_attribution(run: Run):
    """Trace-only NON-oracle mode runnable WITHOUT Docker: flag the earliest step whose
    recorded tool output shows an unhandled failure signal (traceback / failed edit / error).

    Honest limitation: this catches *surface* failures, not *semantically wrong but
    successful* edits — which on SWE-bench need the test suite (the Docker tool-verified
    mode). So it is expected to be weak on TraceElephant; that gap is the whole point.
    """
    from ..attribution.base import Attribution
    for ev in run.ordered():
        text = str(ev.output).lower()
        if any(m in text for m in _FAIL_MARKERS):
            return Attribution(run.run_id, "error_evidence", predicted_agent=ev.agent,
                               predicted_event_id=ev.id, predicted_step_index=ev.step_index)
    return Attribution(run.run_id, "error_evidence")


def blocker_classification(run: Run) -> Dict[str, Any]:
    """Report replay feasibility for a TraceElephant trace."""
    bench = run.metadata.get("benchmark")
    system = run.metadata.get("system_name", "")
    task_id = run.run_id.split(":")[-1]
    is_swe = "swe" in (run.run_id + str(system)).lower()
    n_actions = sum(1 for e in run.ordered() if e.type.value in ("tool_call", "agent_step"))
    reasons = []
    has_docker = docker_available()
    if not has_docker:
        reasons.append("docker_unavailable")
    if is_swe:
        env = "swe-bench Docker image (princeton-nlp/SWE-bench)"
        if not has_docker:
            reasons.append("needs_swebench_image")
        replayable_in_principle = True
    else:
        env = "web/file tools (GAIA/AssistantBench) — not reproducible offline"
        reasons.append("nondeterministic_external_tools")
        replayable_in_principle = False
    return {"task_id": task_id, "benchmark": bench, "system": system,
            "reproducible_env": env, "n_actions": n_actions,
            "replayable_in_principle": replayable_in_principle,
            "blockers_here": reasons,
            "tool_verified_command": (f"python -m hindsight.eval.swebench_harness "
                                      f"--traces swe-agent --out preds.jsonl "
                                      f"--instance-id {task_id} --keep-going "
                                      f"--run-evaluation --run-id rt_{task_id}"
                                      if is_swe else "N/A (no reproducible environment)"),
            "counterfactual_command": (f"python -m hindsight.eval.swebench_harness "
                                       f"--traces swe-agent --out cf_preds.jsonl "
                                       f"--instance-id {task_id} --skip-ground-truth-step "
                                       f"--keep-going --run-evaluation --run-id cf_{task_id}"
                                       if is_swe else "N/A (no reproducible environment)")}


def to_swebench_prediction(run: Run, model_patch: str = "") -> Dict[str, Any]:
    """Prediction record for the swebench harness.

    ``model_patch`` is normally supplied by :func:`patch_from_trace`; an empty patch is still
    useful as a lightweight feasibility record.
    """
    return {"instance_id": run.run_id.split(":")[-1],
            "model_name_or_path": "hindsight", "model_patch": model_patch}


def _run(cmd: List[str], cwd: Optional[Path] = None, timeout: int = 900) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, timeout=timeout)
    if proc.returncode != 0:
        joined = " ".join(shlex.quote(c) for c in cmd)
        raise RuntimeError(
            f"command failed ({proc.returncode}): {joined}\n"
            f"stdout:\n{proc.stdout[-4000:]}\n"
            f"stderr:\n{proc.stderr[-4000:]}"
        )
    return proc


def _repo_path(path: str, repo_root: Path) -> Path:
    if not path:
        raise ValueError("empty editor path")
    rel = path
    if rel == "/testbed":
        return repo_root
    if rel.startswith("/testbed/"):
        rel = rel[len("/testbed/"):]
    else:
        rel = rel.lstrip("/")
    target = (repo_root / rel).resolve()
    root = repo_root.resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"path escapes repo root: {path}")
    return target


def _read_optional(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    if path.is_dir():
        return None
    return path.read_text()


def _restore(path: Path, previous: Optional[str]) -> None:
    if previous is None:
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(previous)


def _is_tracked(path: Path, repo_root: Path) -> bool:
    if path.is_dir():
        return False
    try:
        rel = path.resolve().relative_to(repo_root.resolve())
    except ValueError:
        return False
    proc = subprocess.run(["git", "ls-files", "--error-unmatch", str(rel)],
                          cwd=repo_root, text=True, capture_output=True)
    return proc.returncode == 0


def apply_trace_actions(
    repo_root: Path,
    steps: Iterable[Dict[str, Any]],
    *,
    skip_step_ids: Optional[Iterable[int]] = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """Apply raw TraceElephant editor actions to a checked-out SWE-bench repo.

    Only deterministic local file operations are replayed. ``view``/``submit`` and normal
    shell commands are no-ops; simple ``rm /testbed/...`` cleanup commands are honored so
    throwaway reproduction scripts do not leak into the worktree.
    """
    skip_steps = {int(s) for s in (skip_step_ids or [])}
    history: Dict[Path, List[Optional[str]]] = {}
    stats = {
        "editor_actions": 0,
        "file_mutations": 0,
        "bash_rm": 0,
        "counterfactual_skipped_calls": 0,
        "failures": [],
    }

    def remember(path: Path) -> None:
        history.setdefault(path, []).append(_read_optional(path))

    def fail(message: str, *, fatal: bool = True) -> None:
        stats["failures"].append(message)
        if strict and fatal:
            raise RuntimeError(message)

    for step in steps:
        step_id = step.get("step_id")
        if step_id in skip_steps:
            stats["counterfactual_skipped_calls"] += len(_tool_calls_from_raw_step(step))
            continue
        for call in _tool_calls_from_raw_step(step):
            parsed = _parse_tool_call(call)
            name, args = parsed["name"], parsed["args"]
            if name == "submit":
                continue

            if name == "bash":
                command = str(args.get("command", ""))
                try:
                    parts = shlex.split(command)
                except ValueError:
                    parts = []
                if parts and parts[0] == "rm":
                    for part in parts[1:]:
                        if part.startswith("-"):
                            continue
                        if part.startswith("/testbed"):
                            target = _repo_path(part, repo_root)
                            if target.exists():
                                remember(target)
                                if target.is_dir():
                                    shutil.rmtree(target)
                                else:
                                    target.unlink()
                                stats["bash_rm"] += 1
                                stats["file_mutations"] += 1
                continue

            if name != "str_replace_editor":
                continue

            command = args.get("command")
            if command == "view":
                continue

            stats["editor_actions"] += 1
            target = _repo_path(str(args.get("path", "")), repo_root)
            try:
                if command == "create":
                    remember(target)
                    file_text = args.get("file_text")
                    if file_text is None:
                        target.mkdir(parents=True, exist_ok=True)
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_text(str(file_text))
                    stats["file_mutations"] += 1

                elif command == "str_replace":
                    old = str(args.get("old_str", ""))
                    new = str(args.get("new_str", ""))
                    text = target.read_text()
                    count = text.count(old)
                    if count == 0 and old == new:
                        stats["failures"].append(
                            f"step {step_id}: skipped absent no-op replacement in {target}"
                        )
                        continue
                    if count == 0:
                        stats["failures"].append(
                            f"step {step_id}: skipped unmatched replacement in {target}"
                        )
                        continue
                    if count > 1:
                        stats["failures"].append(
                            f"step {step_id}: skipped ambiguous replacement in {target} "
                            f"({count} matches)"
                        )
                        continue
                    remember(target)
                    target.write_text(text.replace(old, new, 1))
                    stats["file_mutations"] += 1

                elif command == "insert":
                    insert_line = int(args.get("insert_line", 0))
                    new = str(args.get("new_str", ""))
                    text = target.read_text()
                    lines = text.splitlines(keepends=True)
                    if insert_line == len(lines) + 1:
                        insert_line = len(lines)
                    if insert_line < 0 or insert_line > len(lines):
                        raise ValueError(
                            f"insert_line {insert_line} out of range for {target}"
                        )
                    remember(target)
                    lines.insert(insert_line, new)
                    target.write_text("".join(lines))
                    stats["file_mutations"] += 1

                elif command == "undo_edit":
                    stack = history.get(target) or []
                    if not stack:
                        raise ValueError(f"no edit history for undo on {target}")
                    _restore(target, stack.pop())
                    stats["file_mutations"] += 1

                else:
                    raise ValueError(f"unsupported editor command {command!r}")
            except Exception as exc:
                fail(
                    f"step {step_id}: {command} failed for {target}: {exc}",
                    fatal=_is_tracked(target, repo_root),
                )
    return stats


def checkout_swebench_instance(record: Dict[str, Any], worktree: Path) -> None:
    """Create a minimal checkout for one SWE-bench instance."""
    if worktree.exists():
        shutil.rmtree(worktree)
    worktree.parent.mkdir(parents=True, exist_ok=True)
    repo = record["repo"]
    commit = record["base_commit"]
    _run(["git", "init", "--quiet", str(worktree)])
    _run(["git", "remote", "add", "origin", f"https://github.com/{repo}.git"], cwd=worktree)
    _run(["git", "fetch", "--quiet", "--depth", "1", "origin", commit], cwd=worktree, timeout=1800)
    _run(["git", "checkout", "--quiet", "--detach", "FETCH_HEAD"], cwd=worktree)


def patch_from_trace(
    trace: Dict[str, Any],
    swebench_record: Dict[str, Any],
    work_dir: Path = DEFAULT_WORK_DIR,
    *,
    skip_step_ids: Optional[Iterable[int]] = None,
    model_name: str = "hindsight",
    strict: bool = True,
) -> Dict[str, Any]:
    """Materialize one TraceElephant trace as a SWE-bench prediction record."""
    instance_id = trace["instance_id"]
    worktree = work_dir / "worktrees" / instance_id
    checkout_swebench_instance(swebench_record, worktree)
    stats = apply_trace_actions(worktree, trace["steps"], skip_step_ids=skip_step_ids, strict=strict)
    patch = _run(["git", "diff", "--binary"], cwd=worktree).stdout
    return {
        "instance_id": instance_id,
        "model_name_or_path": model_name,
        "model_patch": patch,
        "_stats": stats,
    }


def load_swebench_records(
    dataset_name: str = DEFAULT_DATASET,
    split: str = "test",
    instance_ids: Optional[Iterable[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    from datasets import load_dataset

    wanted = set(instance_ids or [])
    ds = load_dataset(dataset_name, split=split)
    records = {}
    for row in ds:
        if not wanted or row["instance_id"] in wanted:
            records[row["instance_id"]] = dict(row)
    return records


def write_predictions(
    traces: List[Dict[str, Any]],
    out: Path,
    *,
    dataset_name: str = DEFAULT_DATASET,
    split: str = "test",
    work_dir: Path = DEFAULT_WORK_DIR,
    skip_steps_by_instance: Optional[Dict[str, Iterable[int]]] = None,
    model_name: str = "hindsight",
    strict: bool = True,
) -> List[Dict[str, Any]]:
    records = load_swebench_records(dataset_name, split, [t["instance_id"] for t in traces])
    predictions = []
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for i, trace in enumerate(traces, 1):
            instance_id = trace["instance_id"]
            if instance_id not in records:
                raise KeyError(f"{instance_id} not found in {dataset_name}:{split}")
            pred = patch_from_trace(
                trace,
                records[instance_id],
                work_dir,
                skip_step_ids=(skip_steps_by_instance or {}).get(instance_id),
                model_name=model_name,
                strict=strict,
            )
            public_pred = {
                "instance_id": pred["instance_id"],
                "model_name_or_path": pred["model_name_or_path"],
                "model_patch": pred["model_patch"],
            }
            fh.write(json.dumps(public_pred) + "\n")
            fh.flush()
            predictions.append(pred)
            print(
                f"[{i}/{len(traces)}] {instance_id}: "
                f"{len(pred['model_patch'].splitlines())} patch lines, "
                f"{pred['_stats']['file_mutations']} mutations, "
                f"{pred['_stats']['counterfactual_skipped_calls']} skipped CF calls, "
                f"{len(pred['_stats']['failures'])} skipped/failed attempts",
                file=sys.stderr,
            )
    return predictions


def ground_truth_skip_steps(traces: Iterable[Dict[str, Any]]) -> Dict[str, List[int]]:
    """Map each trace to the labeled mistake step for oracle counterfactual suppression."""
    mapping: Dict[str, List[int]] = {}
    for trace in traces:
        raw = trace.get("metadata", {}).get("mistake_step")
        try:
            mapping[trace["instance_id"]] = [int(raw)]
        except (TypeError, ValueError):
            continue
    return mapping


def run_official_evaluation(
    predictions_path: Path,
    *,
    dataset_name: str = DEFAULT_DATASET,
    split: str = "test",
    run_id: str = "hindsight_toolverified",
    max_workers: int = 1,
    cache_level: str = "env",
    clean: bool = False,
    report_dir: Optional[Path] = None,
    instance_ids: Optional[List[str]] = None,
) -> None:
    predictions_path = predictions_path.resolve()
    cmd = [
        sys.executable, "-m", "swebench.harness.run_evaluation",
        "--dataset_name", dataset_name,
        "--split", split,
        "--predictions_path", str(predictions_path),
        "--run_id", run_id,
        "--max_workers", str(max_workers),
        "--cache_level", cache_level,
        "--clean", str(clean),
    ]
    if report_dir is not None:
        report_dir = report_dir.resolve()
        cmd.extend(["--report_dir", str(report_dir)])
    if instance_ids:
        cmd.extend(["--instance_ids", *instance_ids])
    eval_cwd = (report_dir or (DEFAULT_WORK_DIR / "official-eval")).resolve()
    eval_cwd.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True, env=docker_subprocess_env(), cwd=eval_cwd)


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traces", default="swe-agent", help="TraceElephant collection")
    p.add_argument("--out", required=True, type=Path, help="Output SWE-bench predictions JSONL")
    p.add_argument("--dataset-name", default=DEFAULT_DATASET)
    p.add_argument("--split", default="test")
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--instance-id", action="append", dest="instance_ids", default=None)
    p.add_argument("--keep-going", action="store_true", help="Record edit failures instead of aborting")
    p.add_argument("--skip-step-id", action="append", type=int, default=None,
                   help="Counterfactual: suppress this raw TraceElephant step id")
    p.add_argument("--skip-ground-truth-step", action="store_true",
                   help="Counterfactual: suppress the labeled mistake_step for each trace")
    p.add_argument("--run-evaluation", action="store_true", help="Invoke SWE-bench Docker evaluator")
    p.add_argument("--run-id", default="hindsight_toolverified")
    p.add_argument("--max-workers", type=int, default=1)
    p.add_argument("--cache-level", default="env", choices=["none", "base", "env", "instance"])
    p.add_argument("--clean", action="store_true")
    p.add_argument("--report-dir", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = _parse_args(argv)
    traces = load_traceelephant_raw_traces(args.traces, limit=args.limit)
    if args.instance_ids:
        wanted = set(args.instance_ids)
        traces = [t for t in traces if t["instance_id"] in wanted]
    if not traces:
        raise SystemExit("no traces selected")

    skip_steps_by_instance: Optional[Dict[str, Iterable[int]]] = None
    model_name = "hindsight"
    if args.skip_ground_truth_step:
        skip_steps_by_instance = ground_truth_skip_steps(traces)
        model_name = "hindsight_cf_skip_ground_truth_step"
    elif args.skip_step_id:
        skip_steps_by_instance = {t["instance_id"]: list(args.skip_step_id) for t in traces}
        model_name = "hindsight_cf_skip_step_" + "_".join(map(str, args.skip_step_id))

    write_predictions(
        traces,
        args.out,
        dataset_name=args.dataset_name,
        split=args.split,
        work_dir=args.work_dir,
        skip_steps_by_instance=skip_steps_by_instance,
        model_name=model_name,
        strict=not args.keep_going,
    )

    if args.run_evaluation:
        if not docker_available():
            raise SystemExit("Docker is not available; cannot run SWE-bench evaluation")
        run_official_evaluation(
            args.out,
            dataset_name=args.dataset_name,
            split=args.split,
            run_id=args.run_id,
            max_workers=args.max_workers,
            cache_level=args.cache_level,
            clean=args.clean,
            report_dir=args.report_dir,
            instance_ids=[t["instance_id"] for t in traces],
        )


if __name__ == "__main__":
    main()
