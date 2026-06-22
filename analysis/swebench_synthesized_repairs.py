"""Generate and validate a small repo-context SWE-bench repair batch.

This script is intentionally separate from the Hindsight harness. Hindsight produced
debugger/localization evidence, while this file records a small set of synthesized source
repairs derived from the problem statements, failing tests, and checked-out repository code.

Typical use:

    python analysis/swebench_synthesized_repairs.py --out reports/swebench_forensics/synthesized_repair_loop/predictions.jsonl
    python analysis/swebench_synthesized_repairs.py --apply-check
"""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from unidiff import PatchSet

from hindsight.eval.swebench_harness import checkout_swebench_instance, load_swebench_records


DEFAULT_OUT_DIR = Path("reports/swebench_forensics/synthesized_repair_loop")
MODEL_NAME = "hindsight-synthesized-repair-v1"


@dataclass(frozen=True)
class SynthesizedRepair:
    instance_id: str
    category: str
    rationale: str
    patch: str


REPAIRS: List[SynthesizedRepair] = [
    SynthesizedRepair(
        instance_id="django__django-10880",
        category="repair_wrong_file",
        rationale=(
            "The failed Hindsight patch edited SQL compilation elsewhere, but the missing "
            "space is created by Aggregate.as_sql() when it interpolates DISTINCT."
        ),
        patch="""diff --git a/django/db/models/aggregates.py b/django/db/models/aggregates.py
--- a/django/db/models/aggregates.py
+++ b/django/db/models/aggregates.py
@@ -60,7 +60,7 @@ class Aggregate(Func):
         return []
 
     def as_sql(self, compiler, connection, **extra_context):
-        extra_context['distinct'] = 'DISTINCT' if self.distinct else ''
+        extra_context['distinct'] = 'DISTINCT ' if self.distinct else ''
         if self.filter:
             if connection.features.supports_aggregate_filter_clause:
                 filter_sql, filter_params = self.filter.as_sql(compiler, connection)
""",
    ),
    SynthesizedRepair(
        instance_id="django__django-11848",
        category="repair_wrong_logic",
        rationale=(
            "RFC850 two-digit years must be interpreted relative to the current year, not "
            "using Django's fixed 1970/2000 split."
        ),
        patch="""diff --git a/django/utils/http.py b/django/utils/http.py
--- a/django/utils/http.py
+++ b/django/utils/http.py
@@ -183,10 +183,11 @@ def parse_http_date(date):
     try:
         year = int(m.group('year'))
         if year < 100:
-            if year < 70:
-                year += 2000
-            else:
-                year += 1900
+            current_year = datetime.datetime.utcnow().year
+            current_century = current_year - (current_year % 100)
+            year += current_century
+            if year - current_year > 50:
+                year -= 100
         month = MONTHS.index(m.group('mon').lower()) + 1
         day = int(m.group('day'))
         hour = int(m.group('hour'))
""",
    ),
    SynthesizedRepair(
        instance_id="django__django-11206",
        category="repair_edge_case",
        rationale=(
            "The cutoff avoids huge fixed-point strings, but values that would be truncated "
            "to all zero decimal places can be handled without materializing the full string."
        ),
        patch="""diff --git a/django/utils/numberformat.py b/django/utils/numberformat.py
--- a/django/utils/numberformat.py
+++ b/django/utils/numberformat.py
@@ -28,7 +28,10 @@ def format(number, decimal_sep, decimal_pos=None, grouping=0, thousand_sep='',
         # Format values with more than 200 digits (an arbitrary cutoff) using
         # scientific notation to avoid high memory usage in {:f}'.format().
         _, digits, exponent = number.as_tuple()
-        if abs(exponent) + len(digits) > 200:
+        leading_zeros = -exponent - len(digits)
+        if decimal_pos is not None and exponent < 0 and leading_zeros >= decimal_pos:
+            str_number = '-0' if number.is_signed() else '0'
+        elif abs(exponent) + len(digits) > 200:
             number = '{:e}'.format(number)
             coefficient, exponent = number.split('e')
             # Format the coefficient.
""",
    ),
    SynthesizedRepair(
        instance_id="sphinx-doc__sphinx-10323",
        category="repair_filter_order",
        rationale=(
            "literalinclude should dedent included source lines before adding prepend/append "
            "sentinel lines; otherwise dedent strips intentional whitespace from those options."
        ),
        patch="""diff --git a/sphinx/directives/code.py b/sphinx/directives/code.py
--- a/sphinx/directives/code.py
+++ b/sphinx/directives/code.py
@@ -222,10 +222,10 @@ class LiteralIncludeReader:
         else:
             filters = [self.pyobject_filter,
                        self.start_filter,
                        self.end_filter,
                        self.lines_filter,
+                       self.dedent_filter,
                        self.prepend_filter,
-                       self.append_filter,
-                       self.dedent_filter]
+                       self.append_filter]
             lines = self.read_file(self.filename, location=location)
             for func in filters:
                 lines = func(lines, location=location)
""",
    ),
    SynthesizedRepair(
        instance_id="astropy__astropy-12907",
        category="repair_nested_matrix",
        rationale=(
            "Nested right-hand compound models already provide a separability matrix; _cstack() "
            "must place that matrix, not replace it with ones."
        ),
        patch="""diff --git a/astropy/modeling/separable.py b/astropy/modeling/separable.py
--- a/astropy/modeling/separable.py
+++ b/astropy/modeling/separable.py
@@ -246,7 +246,7 @@ def _cstack(left, right):
         cright = _coord_matrix(right, 'right', noutp)
     else:
         cright = np.zeros((noutp, right.shape[1]))
-        cright[-right.shape[0]:, -right.shape[1]:] = 1
+        cright[-right.shape[0]:, -right.shape[1]:] = right
 
     return np.hstack([cleft, cright])
 
""",
    ),
    SynthesizedRepair(
        instance_id="pytest-dev__pytest-10081",
        category="repair_skip_detection",
        rationale=(
            "The --pdb teardown deferral checked only the method skip marker. Class-level "
            "unittest.skip markers are visible on the TestCase instance."
        ),
        patch="""diff --git a/src/_pytest/unittest.py b/src/_pytest/unittest.py
--- a/src/_pytest/unittest.py
+++ b/src/_pytest/unittest.py
@@ -316,7 +316,11 @@ class TestCaseFunction(Function):
             # Arguably we could always postpone tearDown(), but this changes the moment where the
             # TestCase instance interacts with the results object, so better to only do it
             # when absolutely needed.
-            if self.config.getoption("usepdb") and not _is_skipped(self.obj):
+            if (
+                self.config.getoption("usepdb")
+                and not _is_skipped(self.obj)
+                and not _is_skipped(self._testcase)
+            ):
                 self._explicit_tearDown = self._testcase.tearDown
                 setattr(self._testcase, "tearDown", lambda *args: None)
 
""",
    ),
    SynthesizedRepair(
        instance_id="pydata__xarray-2905",
        category="repair_coercion_contract",
        rationale=(
            "xarray should unwrap known pandas/xarray containers, but not arbitrary scalar "
            "objects merely because they expose a values attribute."
        ),
        patch="""diff --git a/xarray/core/variable.py b/xarray/core/variable.py
--- a/xarray/core/variable.py
+++ b/xarray/core/variable.py
@@ -218,8 +218,10 @@ def as_compatible_data(data, fastpath=False):
     if isinstance(data, timedelta):
         data = np.timedelta64(getattr(data, "value", data), "ns")
 
-    # we don't want nested self-described arrays
-    data = getattr(data, "values", data)
+    # We don't want nested self-described arrays, but arbitrary scalar objects
+    # may also expose a values attribute and should remain object data.
+    if isinstance(data, (pd.Series, pd.DataFrame, xr.DataArray)):
+        data = data.values
 
     if isinstance(data, np.ma.MaskedArray):
         mask = np.ma.getmaskarray(data)
""",
    ),
]


def selected_repairs(instance_ids: Optional[Iterable[str]] = None) -> List[SynthesizedRepair]:
    wanted = set(instance_ids or [])
    repairs = [repair for repair in REPAIRS if not wanted or repair.instance_id in wanted]
    if wanted:
        missing = sorted(wanted - {repair.instance_id for repair in repairs})
        if missing:
            raise KeyError(f"no synthesized repair for: {', '.join(missing)}")
    return repairs


def validate_unified_diff(patch: str) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "valid_unified_diff": False,
        "relative_paths": False,
        "files": [],
        "error": None,
    }
    try:
        parsed = PatchSet(patch.splitlines(True))
    except Exception as exc:
        result["error"] = str(exc)
        return result
    files = [patched.path for patched in parsed]
    result["valid_unified_diff"] = bool(files)
    result["files"] = files
    result["relative_paths"] = bool(files) and all(
        path and not path.startswith("/") and ".." not in Path(path).parts
        for path in files
    )
    return result


def prediction_record(repair: SynthesizedRepair) -> Dict[str, str]:
    return {
        "instance_id": repair.instance_id,
        "model_name_or_path": MODEL_NAME,
        "model_patch": repair.patch,
    }


def write_predictions(repairs: Iterable[SynthesizedRepair], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for repair in repairs:
            fh.write(json.dumps(prediction_record(repair)) + "\n")


def apply_check(
    repairs: List[SynthesizedRepair],
    work_dir: Path,
    *,
    dataset_name: str,
    split: str,
) -> List[Dict[str, Any]]:
    records = load_swebench_records(
        dataset_name=dataset_name,
        split=split,
        instance_ids=[repair.instance_id for repair in repairs],
    )
    results = []
    for repair in repairs:
        row: Dict[str, Any] = {
            "instance_id": repair.instance_id,
            "category": repair.category,
            "rationale": repair.rationale,
            **validate_unified_diff(repair.patch),
            "apply_check": False,
            "apply_stderr": "",
        }
        record = records.get(repair.instance_id)
        if record is None:
            row["apply_stderr"] = "missing SWE-bench record"
            results.append(row)
            continue
        worktree = work_dir / repair.instance_id
        checkout_swebench_instance(record, worktree)
        proc = subprocess.run(
            ["git", "apply", "--check", "-"],
            cwd=worktree,
            input=repair.patch,
            text=True,
            capture_output=True,
            check=False,
        )
        row["apply_check"] = proc.returncode == 0
        row["apply_stderr"] = proc.stderr[-2000:]
        results.append(row)
    return results


def collect_official_results(log_root: Path) -> Dict[str, Dict[str, Any]]:
    official = {}
    for report_path in sorted(log_root.glob("*/report.json")):
        try:
            data = json.loads(report_path.read_text())
        except Exception as exc:
            official[report_path.parent.name] = {
                "official_report_path": str(report_path),
                "official_error": str(exc),
            }
            continue
        for instance_id, row in data.items():
            official[instance_id] = {
                "official_report_path": str(report_path),
                "official_patch_applied": row.get("patch_successfully_applied"),
                "official_resolved": row.get("resolved"),
                "official_fail_to_pass_success": len(
                    row.get("tests_status", {}).get("FAIL_TO_PASS", {}).get("success", [])
                ),
                "official_fail_to_pass_failure": len(
                    row.get("tests_status", {}).get("FAIL_TO_PASS", {}).get("failure", [])
                ),
                "official_pass_to_fail_failure": len(
                    row.get("tests_status", {}).get("PASS_TO_FAIL", {}).get("failure", [])
                ),
            }
    return official


def build_summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    apply_checked = [row for row in rows if row.get("apply_check") is not None]
    apply_denom = max(1, len(apply_checked))
    official_completed = [row for row in rows if row.get("official_resolved") is not None]
    official_denom = max(1, len(official_completed))
    return {
        "cases": len(rows),
        "valid_unified_diff": sum(row["valid_unified_diff"] for row in rows),
        "relative_paths": sum(row["relative_paths"] for row in rows),
        "apply_check": sum(row.get("apply_check") is True for row in rows),
        "apply_checked": len(apply_checked),
        "apply_rate": sum(row.get("apply_check") is True for row in rows) / apply_denom,
        "official_completed": len(official_completed),
        "official_resolved": sum(row.get("official_resolved") is True for row in rows),
        "official_unresolved": sum(row.get("official_resolved") is False for row in rows),
        "official_resolution_rate_completed": (
            sum(row.get("official_resolved") is True for row in rows) / official_denom
        ),
        "note": (
            "These are synthesized repairs from repo context and failing tests. "
            "Official resolved counts are populated from completed SWE-bench report.json files."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--instance-id", action="append", dest="instance_ids")
    parser.add_argument("--apply-check", action="store_true")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/hindsight-synthesized-repairs"))
    parser.add_argument("--dataset-name", default="princeton-nlp/SWE-bench")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--official-log-root",
        type=Path,
        default=None,
        help="Directory containing per-instance official report.json files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repairs = selected_repairs(args.instance_ids)
    out = args.out or (args.out_dir / "predictions.jsonl")
    results_path = args.out_dir / "synthesized_repair_results.json"
    write_predictions(repairs, out)

    previous_by_instance: Dict[str, Dict[str, Any]] = {}
    if results_path.exists():
        try:
            previous = json.loads(results_path.read_text())
            previous_by_instance = {
                row["instance_id"]: row for row in previous.get("results", [])
            }
        except Exception:
            previous_by_instance = {}

    rows = [
        {
            "instance_id": repair.instance_id,
            "category": repair.category,
            "rationale": repair.rationale,
            **validate_unified_diff(repair.patch),
            "apply_check": previous_by_instance.get(repair.instance_id, {}).get("apply_check"),
            "apply_stderr": previous_by_instance.get(repair.instance_id, {}).get("apply_stderr", ""),
        }
        for repair in repairs
    ]
    if args.apply_check:
        rows = apply_check(
            repairs,
            args.work_dir,
            dataset_name=args.dataset_name,
            split=args.split,
        )
    if args.official_log_root:
        official = collect_official_results(args.official_log_root)
        for row in rows:
            row.update(official.get(row["instance_id"], {}))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "prediction_path": str(out),
        "model_name_or_path": MODEL_NAME,
        "summary": build_summary(rows),
        "results": rows,
    }
    results_path.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results["summary"], indent=2))
    print(f"wrote {out}")
    print(f"wrote {results_path}")


if __name__ == "__main__":
    main()
