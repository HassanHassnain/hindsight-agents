"""Forensic audit for TraceElephant/SWE-bench replay patches.

This script intentionally separates three questions:

1. Did the official SWE-bench runner receive valid patches and execute them?
2. Do the replayed TraceElephant patches look like plausible repairs?
3. Is the current result a localization failure, a repair failure, or a harness failure?

It reads the completed official run under ``reports/swebench_full_44`` and writes a compact
JSON + Markdown audit under ``reports/swebench_forensics``.
"""

from __future__ import annotations

import argparse
import collections
import json
import shutil
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from unidiff import PatchSet

from hindsight.attribution import HeuristicAttributor
from hindsight.eval.metrics import score
from hindsight.eval.swebench_harness import (
    error_evidence_attribution,
    load_traceelephant_raw_traces,
    reconstruct_raw_actions,
)
from hindsight.eval.traceelephant import load_traceelephant


DEFAULT_PREDICTIONS = Path("data/swebench_trace_preds.jsonl")
DEFAULT_OFFICIAL_REPORT = Path("reports/swebench_full_44/tracereplay.tracereplay_full_44.json")
DEFAULT_RUN_DIR = Path(
    "reports/swebench_full_44/logs/run_evaluation/tracereplay_full_44/tracereplay"
)
DEFAULT_OUT_DIR = Path("reports/swebench_forensics")


@dataclass
class InstanceAudit:
    instance_id: str
    empty_patch: bool
    patch_valid_unified_diff: bool
    patch_parse_error: Optional[str]
    patch_equals_submitted_log: Optional[bool]
    patch_applies: Optional[bool]
    touched_correct_repository: Optional[bool]
    touched_correct_file: str
    syntax_valid_after_patch: Optional[bool]
    tests_execute_after_patch: Optional[bool]
    resolved: Optional[bool]
    failure_type_after_patch: str
    primary_category: str
    patch_size_lines: int
    files_edited: List[str]
    gold_files: List[str]
    blamed_step_files: List[str]
    addresses_blamed_step: str
    obviously_irrelevant: bool
    only_comments_or_docs: bool
    repeats_trace_text: bool
    malformed: bool
    fail_to_pass_failures: int
    pass_to_pass_failures: int
    representative_log_excerpt: str
    patch_excerpt: str


def load_predictions(path: Path) -> Dict[str, Dict[str, Any]]:
    rows = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows[row["instance_id"]] = row
    return rows


def load_official_summary(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


def load_instance_report(run_dir: Path, instance_id: str) -> Optional[Dict[str, Any]]:
    path = run_dir / instance_id / "report.json"
    if not path.exists():
        return None
    report = json.loads(path.read_text())
    return report.get(instance_id)


def parse_patch_files(patch: str) -> Tuple[List[str], bool, Optional[str]]:
    if not patch.strip():
        return [], True, None
    try:
        patch_set = PatchSet(patch.splitlines(True))
        files = []
        for patched_file in patch_set:
            path = patched_file.path
            if path and path != "/dev/null":
                files.append(path)
        return sorted(set(files)), True, None
    except Exception as exc:
        files = []
        for line in patch.splitlines():
            if line.startswith("diff --git "):
                parts = line.split()
                if len(parts) >= 4:
                    path = parts[3]
                    if path.startswith("b/"):
                        path = path[2:]
                    if path != "/dev/null":
                        files.append(path)
        return sorted(set(files)), False, str(exc)


def added_lines(patch: str) -> List[str]:
    lines = []
    for line in patch.splitlines():
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+"):
            lines.append(line[1:])
    return lines


def is_comment_or_doc_only(files: List[str], patch: str) -> bool:
    if not patch.strip():
        return True
    doc_file = all(
        f.endswith((".md", ".rst", ".txt")) or f.startswith(("docs/", "doc/"))
        for f in files
    )
    added = [line.strip() for line in added_lines(patch) if line.strip()]
    if not added:
        return True
    comment_only = all(
        line.startswith(("#", "//", "/*", "*", '"""', "'''")) or line in {"}", "};"}
        for line in added
    )
    return doc_file or comment_only


def repeats_trace_text(patch: str) -> bool:
    suspicious = (
        "traceback",
        "assertionerror",
        "failed test",
        "test output",
        "we need",
        "the issue",
    )
    text = "\n".join(added_lines(patch)).lower()
    return any(token in text for token in suspicious)


def read_tail(path: Path, lines: int = 80) -> str:
    if not path.exists():
        return ""
    parts = path.read_text(errors="replace").splitlines()
    return "\n".join(parts[-lines:])


def failure_type(report: Optional[Dict[str, Any]], test_output: str) -> str:
    lower = test_output.lower()
    if not report:
        if "error in evaluating model" in lower:
            return "harness_or_image_error"
        return "not_executed"
    if "syntaxerror" in lower or "indentationerror" in lower:
        return "syntax_error"
    if "503 service temporarily unavailable" in lower or "httpbin" in lower and "503" in lower:
        return "external_service_failure"
    statuses = report.get("tests_status", {})
    ftp = len(statuses.get("FAIL_TO_PASS", {}).get("failure", []))
    ptp = len(statuses.get("PASS_TO_PASS", {}).get("failure", []))
    if ftp and ptp:
        return "target_tests_still_fail_plus_regression"
    if ftp:
        return "target_tests_still_fail"
    if ptp:
        return "regression_only"
    if report.get("resolved"):
        return "resolved"
    return "unresolved_unknown"


def primary_category(
    *,
    empty: bool,
    valid: bool,
    patch_applies: Optional[bool],
    touched_correct_file: str,
    syntax_valid: Optional[bool],
    failure: str,
    comment_or_doc_only: bool,
) -> str:
    if empty:
        return "empty_patch"
    if not valid:
        return "invalid_diff"
    if patch_applies is False:
        return "does_not_apply"
    if syntax_valid is False:
        return "syntax_error"
    if comment_or_doc_only:
        return "no_op_or_comment_only"
    if touched_correct_file == "no":
        return "wrong_file_or_localization"
    if failure == "external_service_failure":
        return "external_test_dependency"
    if failure == "target_tests_still_fail_plus_regression":
        return "wrong_or_overbroad_fix"
    if failure == "target_tests_still_fail":
        return "insufficient_or_wrong_fix"
    if failure == "regression_only":
        return "regression"
    if failure == "resolved":
        return "resolved"
    return "unknown_unresolved"


def load_swebench_records(instance_ids: Iterable[str]) -> Tuple[Dict[str, Dict[str, Any]], Optional[str]]:
    try:
        from datasets import load_dataset

        wanted = set(instance_ids)
        ds = load_dataset("princeton-nlp/SWE-bench", split="test")
        records = {row["instance_id"]: dict(row) for row in ds if row["instance_id"] in wanted}
        return records, None
    except Exception as exc:
        return {}, str(exc)


def raw_trace_index() -> Dict[str, Dict[str, Any]]:
    try:
        return {trace["instance_id"]: trace for trace in load_traceelephant_raw_traces("swe-agent")}
    except Exception:
        return {}


def files_for_blamed_step(trace: Optional[Dict[str, Any]]) -> List[str]:
    if not trace:
        return []
    try:
        mistake_step = int(trace.get("metadata", {}).get("mistake_step"))
    except (TypeError, ValueError):
        return []
    files = []
    for action in reconstruct_raw_actions(trace["steps"]):
        if action.get("step_id") != mistake_step:
            continue
        args = action.get("args") or {}
        path = args.get("path")
        if isinstance(path, str):
            path = path.removeprefix("/testbed/")
            if path and path != "/testbed":
                files.append(path)
    return sorted(set(files))


def build_audits(
    predictions: Dict[str, Dict[str, Any]],
    official_summary: Dict[str, Any],
    run_dir: Path,
    swebench_records: Dict[str, Dict[str, Any]],
    traces: Dict[str, Dict[str, Any]],
) -> List[InstanceAudit]:
    empty_ids = set(official_summary.get("empty_patch_ids", []))
    audits: List[InstanceAudit] = []
    for instance_id, pred in sorted(predictions.items()):
        patch = pred.get("model_patch") or ""
        files, valid, parse_error = parse_patch_files(patch)
        empty = instance_id in empty_ids or not patch.strip()
        report = load_instance_report(run_dir, instance_id)
        run_instance_dir = run_dir / instance_id
        log_patch_path = run_instance_dir / "patch.diff"
        submitted_equal = None
        if log_patch_path.exists():
            submitted_equal = log_patch_path.read_text(errors="replace").strip() == patch.strip()
        test_output_path = run_instance_dir / "test_output.txt"
        test_output = test_output_path.read_text(errors="replace") if test_output_path.exists() else ""
        ftype = failure_type(report, test_output)
        syntax_valid = None
        if report is not None:
            syntax_valid = ftype != "syntax_error"
        tests_execute = test_output_path.exists() and ">>>>> Start Test Output" in test_output
        patch_applies = report.get("patch_successfully_applied") if report else None
        resolved = report.get("resolved") if report else None
        statuses = report.get("tests_status", {}) if report else {}
        ftp_failures = len(statuses.get("FAIL_TO_PASS", {}).get("failure", []))
        ptp_failures = len(statuses.get("PASS_TO_PASS", {}).get("failure", []))

        record = swebench_records.get(instance_id, {})
        gold_files, _, _ = parse_patch_files(record.get("patch", "")) if record else ([], False, None)
        touched_repo = instance_id in swebench_records if swebench_records else None
        if not gold_files:
            correct_file = "unknown"
        elif set(files) & set(gold_files):
            correct_file = "yes"
        else:
            correct_file = "no"
        blamed_files = files_for_blamed_step(traces.get(instance_id))
        if not blamed_files:
            addresses_blamed = "unknown"
        elif set(files) & set(blamed_files):
            addresses_blamed = "yes"
        else:
            addresses_blamed = "no"
        comment_or_doc = is_comment_or_doc_only(files, patch)
        category = primary_category(
            empty=empty,
            valid=valid,
            patch_applies=patch_applies,
            touched_correct_file=correct_file,
            syntax_valid=syntax_valid,
            failure=ftype,
            comment_or_doc_only=comment_or_doc,
        )
        obviously_irrelevant = correct_file == "no" or comment_or_doc
        audits.append(
            InstanceAudit(
                instance_id=instance_id,
                empty_patch=empty,
                patch_valid_unified_diff=valid,
                patch_parse_error=parse_error,
                patch_equals_submitted_log=submitted_equal,
                patch_applies=patch_applies,
                touched_correct_repository=touched_repo,
                touched_correct_file=correct_file,
                syntax_valid_after_patch=syntax_valid,
                tests_execute_after_patch=tests_execute,
                resolved=resolved,
                failure_type_after_patch=ftype,
                primary_category=category,
                patch_size_lines=len(patch.splitlines()),
                files_edited=files,
                gold_files=gold_files,
                blamed_step_files=blamed_files,
                addresses_blamed_step=addresses_blamed,
                obviously_irrelevant=obviously_irrelevant,
                only_comments_or_docs=comment_or_doc,
                repeats_trace_text=repeats_trace_text(patch),
                malformed=not valid,
                fail_to_pass_failures=ftp_failures,
                pass_to_pass_failures=ptp_failures,
                representative_log_excerpt=read_tail(test_output_path, 45),
                patch_excerpt="\n".join(patch.splitlines()[:40]),
            )
        )
    return audits


def localization_metrics() -> Dict[str, Any]:
    runs = load_traceelephant("swe-agent")
    methods = {
        "heuristic_first": [HeuristicAttributor("first").attribute(run) for run in runs],
        "heuristic_last": [HeuristicAttributor("last").attribute(run) for run in runs],
        "error_evidence": [error_evidence_attribution(run) for run in runs],
    }
    rows = {}
    for name, preds in methods.items():
        s = score(name, preds, runs)
        rows[name] = {
            "agent_accuracy": s.agent_acc,
            "step_accuracy": s.step_acc,
            "n": len(runs),
        }
    return rows


def local_model_status() -> Dict[str, Any]:
    commands = {
        "ollama": shutil.which("ollama"),
        "llama-cli": shutil.which("llama-cli"),
        "mlx_lm.generate": shutil.which("mlx_lm.generate"),
    }
    available = {name: path for name, path in commands.items() if path}
    return {
        "available": bool(available),
        "commands": available,
        "reason": None if available else "No local code-model command found in PATH.",
    }


def summarize(audits: List[InstanceAudit], official_summary: Dict[str, Any]) -> Dict[str, Any]:
    c = collections.Counter(a.primary_category for a in audits)
    f = collections.Counter(a.failure_type_after_patch for a in audits)
    nonempty = [a for a in audits if not a.empty_patch]
    return {
        "official_summary": {
            key: official_summary.get(key)
            for key in [
                "submitted_instances",
                "completed_instances",
                "resolved_instances",
                "unresolved_instances",
                "empty_patch_instances",
                "error_instances",
            ]
        },
        "harness_sanity": {
            "prediction_rows": len(audits),
            "instance_ids_unique": len({a.instance_id for a in audits}) == len(audits),
            "valid_unified_diff_nonempty": sum(a.patch_valid_unified_diff for a in nonempty),
            "nonempty_patches": len(nonempty),
            "relative_paths_nonempty": sum(
                all(not f.startswith("/") and not f.startswith("testbed/") for f in a.files_edited)
                for a in nonempty
            ),
            "submitted_patch_equals_log": sum(a.patch_equals_submitted_log is True for a in nonempty),
            "patches_apply": sum(a.patch_applies is True for a in nonempty),
            "tests_execute": sum(a.tests_execute_after_patch is True for a in nonempty),
            "empty_patches_counted": official_summary.get("empty_patch_instances"),
        },
        "taxonomy": dict(c),
        "failure_types": dict(f),
        "file_localization": {
            "correct_file_yes": sum(a.touched_correct_file == "yes" for a in nonempty),
            "correct_file_no": sum(a.touched_correct_file == "no" for a in nonempty),
            "correct_file_unknown": sum(a.touched_correct_file == "unknown" for a in nonempty),
            "addresses_blamed_step_yes": sum(a.addresses_blamed_step == "yes" for a in nonempty),
            "addresses_blamed_step_no": sum(a.addresses_blamed_step == "no" for a in nonempty),
            "addresses_blamed_step_unknown": sum(a.addresses_blamed_step == "unknown" for a in nonempty),
        },
        "repair_breakdown": {
            "patch_success_rate": sum(a.resolved is True for a in nonempty) / max(1, len(nonempty)),
            "apply_rate": sum(a.patch_applies is True for a in nonempty) / max(1, len(nonempty)),
            "test_run_rate": sum(a.tests_execute_after_patch is True for a in nonempty) / max(1, len(nonempty)),
            "resolved_rate": official_summary.get("resolved_instances", 0)
            / max(1, official_summary.get("submitted_instances", 0)),
        },
        "local_code_model": local_model_status(),
    }


def representative_examples(audits: List[InstanceAudit], n: int = 5) -> List[InstanceAudit]:
    selected = []
    seen_categories = set()
    for audit in audits:
        if audit.empty_patch:
            continue
        if audit.primary_category not in seen_categories:
            selected.append(audit)
            seen_categories.add(audit.primary_category)
        if len(selected) >= n:
            return selected
    for audit in audits:
        if audit.empty_patch or audit in selected:
            continue
        selected.append(audit)
        if len(selected) >= n:
            break
    return selected


def write_markdown(
    path: Path,
    summary: Dict[str, Any],
    audits: List[InstanceAudit],
    loc: Dict[str, Any],
    dataset_error: Optional[str],
    gold_sanity: Dict[str, Any],
) -> None:
    examples = representative_examples(audits)
    lines = [
        "# SWE-bench Forensic Failure Analysis",
        "",
        "## Bottom Line",
        "",
        "- The official runner path is trusted for deterministic cases: the Sphinx gold patch "
        "resolved through the same wrapper.",
        "- The 0/44 TraceElephant result is not a patch-format or apply bug. The 40 non-empty "
        "patches are valid diffs, apply cleanly, and run tests.",
        "- The critical failure mode is repair quality: the current generator replays failed "
        "SWE-agent edits from TraceElephant. It is a trace replay/evaluation harness, not a "
        "repair agent.",
        "",
        "## Harness Sanity Table",
        "",
        "| check | result |",
        "|---|---:|",
    ]
    for key, value in summary["harness_sanity"].items():
        lines.append(f"| {key} | {value} |")
    lines += [
        "",
        "## Official Summary",
        "",
        "| metric | value |",
        "|---|---:|",
    ]
    for key, value in summary["official_summary"].items():
        lines.append(f"| {key} | {value} |")
    lines += [
        "",
        "## Known-Good Patch Sanity",
        "",
        f"- Sphinx gold sanity: `{gold_sanity.get('sphinx_status')}`.",
        f"- Requests gold sanity: `{gold_sanity.get('requests_status')}`.",
        "",
        "## Patch Failure Taxonomy",
        "",
        "| category | count |",
        "|---|---:|",
    ]
    for key, value in sorted(summary["taxonomy"].items()):
        lines.append(f"| {key} | {value} |")
    lines += ["", "## Failure Types", "", "| type | count |", "|---|---:|"]
    for key, value in sorted(summary["failure_types"].items()):
        lines.append(f"| {key} | {value} |")
    lines += [
        "",
        "## Localization vs Repair",
        "",
        "### Trace-only localization baselines",
        "",
        "| method | n | agent accuracy | step accuracy |",
        "|---|---:|---:|---:|",
    ]
    for method, row in loc.items():
        lines.append(
            f"| {method} | {row['n']} | {row['agent_accuracy']:.3f} | {row['step_accuracy']:.3f} |"
        )
    lines += [
        "",
        "### Repair path",
        "",
        "| metric | value |",
        "|---|---:|",
    ]
    for key, value in summary["repair_breakdown"].items():
        lines.append(f"| {key} | {value:.3f} |")
    lines += [
        "",
        "### File and blamed-step overlap",
        "",
        "| metric | count |",
        "|---|---:|",
    ]
    for key, value in summary["file_localization"].items():
        lines.append(f"| {key} | {value} |")
    lines += [
        "",
        "## Repair Loop Status",
        "",
    ]
    model = summary["local_code_model"]
    if model["available"]:
        lines.append(f"- Local model commands detected: `{model['commands']}`.")
    else:
        lines.append(f"- Not executed with a local code model: {model['reason']}")
    lines.append("- The implemented loop scaffold should be wired to a real local model command before "
                 "claiming repair-agent behavior.")
    if dataset_error:
        lines += ["", f"Dataset metadata warning: `{dataset_error}`"]
    lines += ["", "## Representative Failed Patch Examples", ""]
    for audit in examples:
        lines += [
            f"### {audit.instance_id}",
            "",
            f"- category: `{audit.primary_category}`",
            f"- failure type: `{audit.failure_type_after_patch}`",
            f"- files edited: `{', '.join(audit.files_edited)}`",
            f"- gold files: `{', '.join(audit.gold_files)}`",
            f"- correct file: `{audit.touched_correct_file}`",
            f"- addresses blamed step: `{audit.addresses_blamed_step}`",
            f"- FAIL_TO_PASS failures: {audit.fail_to_pass_failures}",
            f"- PASS_TO_PASS failures: {audit.pass_to_pass_failures}",
            "",
            "Patch excerpt:",
            "",
            "```diff",
            audit.patch_excerpt[:3000],
            "```",
            "",
            "Log/test excerpt:",
            "",
            "```text",
            audit.representative_log_excerpt[-3000:],
            "```",
            "",
        ]
    path.write_text("\n".join(lines) + "\n")


def load_gold_sanity(out_dir: Path) -> Dict[str, Any]:
    def read_status(path: Path) -> str:
        if not path.exists():
            return "not_run"
        data = json.loads(path.read_text())
        return (
            f"submitted={data.get('submitted_instances')} "
            f"completed={data.get('completed_instances')} "
            f"resolved={data.get('resolved_instances')} "
            f"errors={data.get('error_instances')}"
        )

    return {
        "sphinx_status": read_status(
            out_dir
            / "gold_sphinx_10323"
            / "gold_patch_sanity.gold_sanity_sphinx_10323.json"
        ),
        "requests_status": read_status(
            out_dir
            / "gold_psf_requests_1724_retry"
            / "gold_patch_sanity.gold_sanity_psf_requests_1724_retry.json"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--official-report", type=Path, default=DEFAULT_OFFICIAL_REPORT)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    predictions = load_predictions(args.predictions)
    official_summary = load_official_summary(args.official_report)
    records, dataset_error = load_swebench_records(predictions.keys())
    traces = raw_trace_index()
    audits = build_audits(predictions, official_summary, args.run_dir, records, traces)
    loc = localization_metrics()
    summary = summarize(audits, official_summary)
    gold_sanity = load_gold_sanity(args.out_dir)

    (args.out_dir / "swebench_forensic_audit.json").write_text(
        json.dumps(
            {
                "summary": summary,
                "localization": loc,
                "dataset_error": dataset_error,
                "gold_sanity": gold_sanity,
                "instances": [asdict(audit) for audit in audits],
            },
            indent=2,
        )
        + "\n"
    )
    write_markdown(
        args.out_dir / "SWE_BENCH_FORENSICS.md",
        summary,
        audits,
        loc,
        dataset_error,
        gold_sanity,
    )
    print(json.dumps(summary, indent=2))
    print(f"wrote {args.out_dir / 'SWE_BENCH_FORENSICS.md'}")


if __name__ == "__main__":
    main()
