"""General Hindsight SWE-bench repair agent.

This module turns Hindsight's SWE-bench forensic evidence into repair prompts, calls a
configured code model, validates unified diffs, and writes official SWE-bench prediction
records. It deliberately does not run Docker by itself; use
``hindsight.eval.swebench_harness.run_official_evaluation`` for official evaluation after
reviewing the generated predictions.

The repair model is external and pluggable. By default Hindsight refuses CPU-only local model
commands because SWE-bench repair generation can exhaust laptop memory. Prefer an Apple
Metal/MLX/MPS-backed command, for example:

    HINDSIGHT_REPAIR_ACCELERATOR=mlx \\
    HINDSIGHT_REPAIR_MODEL_CMD='python scripts/mlx_repair.py {prompt_file}' \\
    python -m hindsight.eval.swebench_repair_agent --limit 8

If ``HINDSIGHT_REPAIR_MODEL_CMD`` contains ``{prompt_file}``, Hindsight writes the prompt to a
temporary file and substitutes the path. Otherwise the command receives the prompt on stdin.
The command must return a unified diff on stdout.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from unidiff import PatchSet

from .swebench_harness import checkout_swebench_instance, load_swebench_records


DEFAULT_AUDIT = Path("reports/swebench_forensics/swebench_forensic_audit.json")
DEFAULT_LOG_ROOT = Path("reports/swebench_full_44/logs/run_evaluation/tracereplay_full_44/tracereplay")
DEFAULT_OUT_DIR = Path("reports/swebench_forensics/hindsight_repair_agent")
MODEL_NAME = "hindsight-repair-agent"

ACCELERATOR_HINTS = ("mlx", "mps", "metal", "ane", "neural", "gpu")
CPU_HINTS = ("cpu", "none")
SEARCH_STOPWORDS = {
    "after",
    "alias",
    "also",
    "before",
    "backend",
    "because",
    "class",
    "condition",
    "current",
    "database",
    "default",
    "description",
    "django",
    "error",
    "expected",
    "fail",
    "fail_to_fail",
    "fail_to_pass",
    "failed",
    "false",
    "failure",
    "file",
    "from",
    "function",
    "instance",
    "issue",
    "line",
    "method",
    "missing",
    "module",
    "none",
    "object",
    "pass",
    "pass_to_fail",
    "pass_to_pass",
    "patch",
    "patch_exists",
    "patch_is_none",
    "patch_successfully_applied",
    "problem",
    "query",
    "resolved",
    "return",
    "root",
    "should",
    "success",
    "syntax",
    "test",
    "testbed",
    "tests",
    "tests_status",
    "true",
    "value",
    "when",
    "with",
}


@dataclass(frozen=True)
class ModelBackend:
    """Resolved model backend for patch synthesis."""

    name: str
    command: Optional[str]
    accelerator: str
    mode: str = "stdin"
    available: bool = False
    reason: str = ""


@dataclass(frozen=True)
class RepairAgentConfig:
    """Configuration for one Hindsight SWE-bench repair-agent run."""

    out_dir: Path = DEFAULT_OUT_DIR
    work_dir: Path = Path("/tmp/hindsight-swebench-repair-agent")
    dataset_name: str = "princeton-nlp/SWE-bench"
    split: str = "test"
    timeout: int = 900
    max_tokens: int = 4096
    per_file_char_limit: int = 12000
    max_context_files: int = 8
    require_accelerator: bool = True
    apply_check: bool = False
    num_samples: int = 1
    temperature: float = 0.0
    seed: int = 0


def _dedupe(items: Iterable[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        if not item or item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def _safe_repo_path(path: str) -> bool:
    if not path or path.startswith("/"):
        return False
    return ".." not in Path(path).parts


def _tail(text: str, limit: int) -> str:
    return text[-limit:] if len(text) > limit else text


def read_instance_ids_file(path: Path) -> List[str]:
    """Read instance ids from a JSON list or a newline-delimited text file.

    Blank lines and ``#`` comments are ignored. This lets the repair agent target only the
    winnable-offline subset discovered by ``swebench_gold_ceiling``.
    """
    text = Path(path).read_text()
    stripped = text.strip()
    if stripped.startswith("["):
        try:
            data = json.loads(stripped)
            return _dedupe(str(item).strip() for item in data if str(item).strip())
        except json.JSONDecodeError:
            pass
    ids: List[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        ids.append(line)
    return _dedupe(ids)


def load_failed_cases(
    audit_path: Path = DEFAULT_AUDIT,
    *,
    instance_ids: Optional[Iterable[str]] = None,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Load unresolved, non-empty SWE-bench forensic rows.

    The audit includes gold file metadata for analysis. The repair agent intentionally ignores
    that field when building prompts to avoid leaking oracle patch locations.
    """
    wanted = set(instance_ids or [])
    audit = json.loads(audit_path.read_text())
    rows = []
    for row in audit.get("instances", []):
        if wanted and row.get("instance_id") not in wanted:
            continue
        if row.get("empty_patch") or row.get("resolved") is True:
            continue
        rows.append(row)
        if limit and len(rows) >= limit:
            break
    return rows


def candidate_files(case: Mapping[str, Any], *, max_files: int = 8) -> List[str]:
    """Return non-oracle candidate files for prompt context."""
    files = []
    files.extend(case.get("blamed_step_files") or [])
    files.extend(case.get("files_edited") or [])
    # Do not include case["gold_files"]; those are forensic labels, not repair inputs.
    return [path for path in _dedupe(files) if _safe_repo_path(path)][:max_files]


def extract_search_terms(
    case: Mapping[str, Any],
    record: Mapping[str, Any],
    failed_logs: Mapping[str, str],
    *,
    max_terms: int = 24,
) -> List[str]:
    """Extract non-oracle search terms from issue text and failing logs."""
    terms: List[str] = []

    def add_terms(text: str, *, quoted: bool = True) -> None:
        if quoted:
            for match in re.findall(r"[`'\"]([A-Za-z_][A-Za-z0-9_\.]{2,})[`'\"]", text):
                terms.append(match)
        for match in re.findall(r"\b[A-Z][A-Za-z0-9_]{2,}\b|\b[a-z_][a-z0-9_]{3,}\b", text):
            terms.append(match)

    problem_text = str(record.get("problem_statement") or "")
    log_text = "\n".join([
        str(case.get("representative_log_excerpt") or ""),
        failed_logs.get("test_output.txt", ""),
        failed_logs.get("run_instance.log", ""),
    ])
    add_terms(problem_text)
    add_terms(log_text[-10000:])
    expanded: List[str] = []
    for term in terms:
        expanded.append(term)
        if term.isupper() and len(term) > 4:
            expanded.extend(re.findall(r"[A-Z][a-z]+|[A-Z]+(?=[A-Z]|$)", term))
    cleaned = []
    for term in expanded:
        term = term.strip("._")
        if len(term) < 3 or term.lower() in SEARCH_STOPWORDS:
            continue
        if term.startswith("test_") or term.endswith("Error"):
            cleaned.append(term)
            continue
        if not re.search(r"[A-Za-z]", term):
            continue
        cleaned.append(term)
    return _dedupe(cleaned)[:max_terms]


def retrieve_relevant_files(
    repo_root: Path,
    terms: Sequence[str],
    seed_files: Sequence[str],
    *,
    max_files: int = 8,
    timeout_per_term: int = 5,
) -> List[str]:
    """Retrieve likely repair files from repo text search without oracle metadata."""
    scores: Dict[str, int] = {}
    for i, path in enumerate(seed_files):
        if _safe_repo_path(path):
            scores[path] = max(scores.get(path, 0), 12 - i)

    rg = shutil.which("rg")
    if rg:
        weighted_patterns: List[Tuple[str, int]] = []
        for term in terms:
            if re.match(r"^[A-Z][A-Za-z0-9_]+$", term):
                weighted_patterns.append((f"class {term}", 12))
                weighted_patterns.append((f"def {term}", 10))
            weight = 8 if term.lower() in {"aggregate", "case", "count", "distinct"} else 4
            weighted_patterns.append((term, weight))
        for term, term_weight in weighted_patterns:
            try:
                proc = subprocess.run(
                    [
                        rg,
                        "-l",
                        "--fixed-strings",
                        "--glob",
                        "!.git/**",
                        "--glob",
                        "!*.pyc",
                        term,
                        ".",
                    ],
                    cwd=repo_root,
                    text=True,
                    capture_output=True,
                    timeout=timeout_per_term,
                    check=False,
                )
            except (subprocess.TimeoutExpired, OSError):
                continue
            for line in proc.stdout.splitlines()[:40]:
                rel = line[2:] if line.startswith("./") else line
                if not _safe_repo_path(rel):
                    continue
                is_seed = rel in seed_files
                suffix = Path(rel).suffix
                if suffix and suffix not in {".py", ".pyx", ".js", ".ts", ".tsx", ".java", ".go", ".rs"} and not is_seed:
                    continue
                score = term_weight
                if rel.endswith(".py"):
                    score += 2
                if "/tests/" in f"/{rel}" or rel.startswith("tests/"):
                    score -= 8
                if "/docs/" in f"/{rel}" or rel.startswith("docs/"):
                    score -= 6
                if "/static/" in f"/{rel}" or rel.startswith("static/"):
                    score -= 6
                if term.lower() in rel.lower():
                    score += 3
                scores[rel] = scores.get(rel, 0) + score

    ranked = sorted(scores, key=lambda path: (-scores[path], path))
    return ranked[:max_files]


def read_file_contexts(
    repo_root: Path,
    files: Sequence[str],
    *,
    per_file_char_limit: int = 12000,
) -> Dict[str, str]:
    """Read bounded source snippets for candidate files."""
    contexts = {}
    for rel in files:
        if not _safe_repo_path(rel):
            continue
        path = repo_root / rel
        if not path.exists() or not path.is_file():
            contexts[rel] = "<missing>"
            continue
        try:
            text = path.read_text(errors="replace")
        except Exception as exc:
            contexts[rel] = f"<unreadable: {exc}>"
            continue
        contexts[rel] = text[:per_file_char_limit]
    return contexts


def read_failed_official_logs(log_root: Path, instance_id: str, *, limit: int = 12000) -> Dict[str, str]:
    """Read bounded failed replay logs from the prior official evaluation."""
    root = log_root / instance_id
    out = {}
    for name in ("patch.diff", "test_output.txt", "run_instance.log"):
        path = root / name
        if path.exists():
            out[name] = _tail(path.read_text(errors="replace"), limit)
    return out


def build_repair_prompt(
    case: Mapping[str, Any],
    record: Mapping[str, Any],
    file_contexts: Mapping[str, str],
    failed_logs: Mapping[str, str],
) -> str:
    """Build the model prompt for a single repair attempt."""
    source_blocks = []
    for rel, text in file_contexts.items():
        source_blocks.append(f"--- {rel} ---\n{text}")
    source_context = "\n\n".join(source_blocks) or "<no source files available>"
    failed_patch = failed_logs.get("patch.diff") or case.get("patch_excerpt") or ""
    failed_output = failed_logs.get("test_output.txt") or case.get("representative_log_excerpt") or ""
    run_log = failed_logs.get("run_instance.log", "")
    files = ", ".join(file_contexts) or "<none>"

    return f"""You are Hindsight's SWE-bench repair agent. Return only a unified diff.

Instance: {case.get('instance_id')}
Repository: {record.get('repo')}
Base commit: {record.get('base_commit')}

Problem statement:
{record.get('problem_statement', '')}

Hindsight localization evidence:
- Primary failure category: {case.get('primary_category')}
- Blamed-step files: {', '.join(case.get('blamed_step_files') or []) or '<none>'}
- Failed replay patch files: {', '.join(case.get('files_edited') or []) or '<none>'}
- Candidate source files included below: {files}

Known-failed replay patch:
```diff
{failed_patch[:6000]}
```

Official failing test output after failed replay patch:
```text
{failed_output[-9000:]}
```

Official run log excerpt:
```text
{run_log[-4000:]}
```

Repository source context:
```text
{source_context}
```

Instructions:
- Produce a minimal source-code patch as a unified diff.
- Use paths relative to the repository root.
- Fix the bug described by the problem statement and failing tests.
- The known-failed replay patch above did not resolve the task; do not repeat it unless you
  can identify and correct the root reason it failed.
- If Hindsight's localized file conflicts with the issue/test evidence, prefer the issue,
  failing test, traceback, and repository source context.
- Do not edit tests unless production code cannot express the fix.
- Do not include markdown fences, explanations, or commentary in the final answer.
"""


def _is_accelerated(accelerator: str, command: str = "") -> bool:
    text = f"{accelerator} {command}".lower()
    if any(hint in text for hint in CPU_HINTS):
        return False
    return any(hint in text for hint in ACCELERATOR_HINTS)


def detect_model_backend(
    env: Optional[Mapping[str, str]] = None,
    *,
    require_accelerator: bool = True,
) -> ModelBackend:
    """Resolve the model backend without downloading models or starting inference."""
    env = env or os.environ
    command = env.get("HINDSIGHT_REPAIR_MODEL_CMD")
    accelerator = env.get("HINDSIGHT_REPAIR_ACCELERATOR", "unknown")
    if command:
        if require_accelerator and not _is_accelerated(accelerator, command):
            return ModelBackend(
                name="external_command",
                command=command,
                accelerator=accelerator,
                available=False,
                reason=(
                    "HINDSIGHT_REPAIR_MODEL_CMD is set, but no accelerator hint was found. "
                    "Set HINDSIGHT_REPAIR_ACCELERATOR=mlx, mps, metal, or pass "
                    "--allow-cpu-model if you explicitly accept CPU execution."
                ),
            )
        return ModelBackend(
            name="external_command",
            command=command,
            accelerator=accelerator,
            available=True,
            reason="configured by HINDSIGHT_REPAIR_MODEL_CMD",
        )

    mlx_model = env.get("HINDSIGHT_REPAIR_MLX_MODEL")
    if mlx_model:
        if importlib.util.find_spec("mlx_lm") is None:
            return ModelBackend(
                name="mlx_lm",
                command=None,
                accelerator="mlx",
                mode="mlx_lm",
                available=False,
                reason="HINDSIGHT_REPAIR_MLX_MODEL is set but mlx_lm is not installed",
            )
        return ModelBackend(
            name="mlx_lm",
            command=mlx_model,
            accelerator="mlx",
            mode="mlx_lm",
            available=True,
            reason="configured by HINDSIGHT_REPAIR_MLX_MODEL",
        )

    if shutil.which("ollama") and env.get("HINDSIGHT_REPAIR_OLLAMA_MODEL"):
        model = env["HINDSIGHT_REPAIR_OLLAMA_MODEL"]
        command = f"ollama run {shlex.quote(model)}"
        if require_accelerator:
            return ModelBackend(
                name="ollama",
                command=command,
                accelerator="unknown",
                available=False,
                reason=(
                    "Ollama model found, but accelerator use cannot be proven from environment. "
                    "Set HINDSIGHT_REPAIR_ACCELERATOR=metal or pass --allow-cpu-model."
                ),
            )
        return ModelBackend(
            name="ollama",
            command=command,
            accelerator="unknown",
            available=True,
            reason="configured by HINDSIGHT_REPAIR_OLLAMA_MODEL",
        )

    return ModelBackend(
        name="none",
        command=None,
        accelerator="none",
        available=False,
        reason=(
            "No repair model configured. Set HINDSIGHT_REPAIR_MODEL_CMD with an MLX/MPS/Metal "
            "backend, or set HINDSIGHT_REPAIR_MLX_MODEL if mlx_lm is installed."
        ),
    )


def _extract_candidate_diffs(text: str) -> List[str]:
    candidates = []
    marker = "```"
    if marker in text:
        parts = text.split(marker)
        for i in range(1, len(parts), 2):
            block = parts[i]
            if block.startswith("diff"):
                block = block.split("\n", 1)[1] if "\n" in block else ""
            candidates.append(block)
    idx = text.find("diff --git ")
    if idx >= 0:
        candidates.append(text[idx:])
    candidates.append(text)
    return candidates


def extract_unified_diff(text: str) -> Tuple[str, Optional[str]]:
    """Extract and parse a unified diff from model output."""
    last_error = "no unified diff found"
    for candidate in _extract_candidate_diffs(text):
        patch = candidate.strip() + "\n"
        if "diff --git " not in patch:
            continue
        try:
            parsed = PatchSet(patch.splitlines(True))
            if parsed:
                return patch, None
        except Exception as exc:
            last_error = str(exc)
    return "", last_error


def validate_patch(patch: str) -> Dict[str, Any]:
    """Validate diff syntax and relative paths."""
    result: Dict[str, Any] = {
        "patch_valid": False,
        "relative_paths": False,
        "files": [],
        "parse_error": None,
    }
    try:
        parsed = PatchSet(patch.splitlines(True))
    except Exception as exc:
        result["parse_error"] = str(exc)
        return result
    files = [patched.path for patched in parsed]
    result["files"] = files
    result["patch_valid"] = bool(files)
    result["relative_paths"] = bool(files) and all(_safe_repo_path(path) for path in files)
    return result


def run_model_backend(
    backend: ModelBackend,
    prompt: str,
    *,
    timeout: int,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    seed: Optional[int] = None,
) -> str:
    """Run a configured repair model and return stdout.

    ``temperature``/``seed`` are forwarded to the MLX backend so best-of-N sampling produces
    diverse candidates. mlx_lm applies the model's chat template by default.
    """
    if not backend.available:
        raise RuntimeError(backend.reason)
    if backend.mode == "mlx_lm":
        if backend.command is None:
            raise RuntimeError("missing MLX model id")
        cmd = [
            sys.executable,
            "-m",
            "mlx_lm",
            "generate",
            "--model",
            backend.command,
            "--max-tokens",
            str(max_tokens),
            "--temp",
            str(temperature),
        ]
        if seed is not None:
            cmd.extend(["--seed", str(seed)])
        cmd.extend(["--prompt", prompt])
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout)
    elif backend.command and "{prompt_file}" in backend.command:
        with tempfile.NamedTemporaryFile("w", suffix=".prompt.txt", delete=False) as fh:
            fh.write(prompt)
            prompt_path = fh.name
        try:
            command = backend.command.format(prompt_file=shlex.quote(prompt_path))
            proc = subprocess.run(shlex.split(command), text=True, capture_output=True, timeout=timeout)
        finally:
            Path(prompt_path).unlink(missing_ok=True)
    elif backend.command:
        proc = subprocess.run(
            shlex.split(backend.command),
            input=prompt,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
    else:
        raise RuntimeError("no repair model command configured")

    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-2000:] or f"repair model exited {proc.returncode}")
    return proc.stdout


def git_apply_check(record: Mapping[str, Any], patch: str, work_dir: Path, instance_id: str) -> Tuple[bool, str]:
    worktree = work_dir / instance_id
    checkout_swebench_instance(dict(record), worktree)
    return git_apply_check_in(worktree, patch)


def git_apply_check_in(worktree: Path, patch: str) -> Tuple[bool, str]:
    """Run ``git apply --check`` (non-mutating) inside an already checked-out worktree."""
    proc = subprocess.run(
        ["git", "apply", "--check", "-"],
        cwd=worktree,
        input=patch,
        text=True,
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0, proc.stderr[-2000:]


def _candidate_rank(candidate: Mapping[str, Any]) -> Tuple[bool, bool, bool, int]:
    """Sort key for best-of-N selection; larger is better.

    Preference order: applies cleanly > syntactically valid relative-path diff > non-empty >
    fewer files touched (more localized, as a tie-break).
    """
    applies = candidate.get("apply_check") is True
    valid = bool(candidate.get("patch_valid")) and bool(candidate.get("relative_paths"))
    has_change = bool(str(candidate.get("patch") or "").strip())
    n_files = len(candidate.get("files") or [])
    return (applies, valid, has_change, -n_files)


def select_best_candidate(
    candidates: Sequence[Mapping[str, Any]],
) -> Optional[Mapping[str, Any]]:
    """Pick the single best repair candidate from best-of-N samples.

    SWE-bench accepts one prediction per instance, so when multiple samples are generated we
    keep the most promising one: an apply-clean, valid, minimal diff. Returns ``None`` when no
    sample produced a non-empty patch.
    """
    usable = [c for c in candidates if str(c.get("patch") or "").strip()]
    if not usable:
        return None
    return max(usable, key=_candidate_rank)


def write_predictions(rows: Sequence[Mapping[str, Any]], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for row in rows:
            patch = row.get("patch") or ""
            if not patch:
                continue
            fh.write(json.dumps({
                "instance_id": row["instance_id"],
                "model_name_or_path": MODEL_NAME,
                "model_patch": patch,
            }) + "\n")


def build_summary(rows: Sequence[Mapping[str, Any]], backend: ModelBackend) -> Dict[str, Any]:
    generated = [row for row in rows if row.get("patch")]
    apply_checked = [row for row in rows if row.get("apply_check") is not None]
    samples_per_instance = max((row.get("num_samples", 1) for row in rows), default=1)
    return {
        "cases": len(rows),
        "samples_per_instance": samples_per_instance,
        "backend": backend.name,
        "backend_available": backend.available,
        "accelerator": backend.accelerator,
        "backend_reason": backend.reason,
        "patches_generated": len(generated),
        "valid_patches": sum(row.get("patch_valid") is True for row in rows),
        "relative_path_patches": sum(row.get("relative_paths") is True for row in rows),
        "apply_checked": len(apply_checked),
        "apply_clean": sum(row.get("apply_check") is True for row in rows),
        "note": (
            "Official resolved counts require running the generated predictions through the "
            "SWE-bench Docker evaluator separately."
        ),
    }


def run_repair_agent(
    cases: Sequence[Mapping[str, Any]],
    records: Mapping[str, Mapping[str, Any]],
    *,
    backend: ModelBackend,
    config: RepairAgentConfig,
    log_root: Path = DEFAULT_LOG_ROOT,
) -> List[Dict[str, Any]]:
    """Generate repair candidates for cases."""
    results = []
    config.out_dir.mkdir(parents=True, exist_ok=True)
    for case in cases:
        instance_id = str(case["instance_id"])
        record = records.get(instance_id, {})
        seed_files = candidate_files(case, max_files=config.max_context_files)
        files = seed_files
        file_contexts: Dict[str, str] = {}
        context_worktree: Optional[Path] = None
        if record and backend.available:
            # Avoid repo checkout when only recording "no accelerated model" status.
            worktree = config.work_dir / "context" / instance_id
            checkout_swebench_instance(dict(record), worktree)
            context_worktree = worktree
            failed_logs = read_failed_official_logs(log_root, instance_id)
            terms = extract_search_terms(case, record, failed_logs)
            files = retrieve_relevant_files(
                worktree,
                terms,
                seed_files,
                max_files=config.max_context_files,
            )
            file_contexts = read_file_contexts(
                worktree,
                files,
                per_file_char_limit=config.per_file_char_limit,
            )
        else:
            failed_logs = read_failed_official_logs(log_root, instance_id)
        prompt = build_repair_prompt(case, record, file_contexts, failed_logs)
        prompt_path = config.out_dir / f"{instance_id}.prompt.txt"
        prompt_path.write_text(prompt)
        row: Dict[str, Any] = {
            "instance_id": instance_id,
            "status": "prompt_built",
            "prompt_path": str(prompt_path),
            "candidate_files": files,
            "seed_files": seed_files,
            "backend": backend.name,
            "accelerator": backend.accelerator,
            "patch": "",
            "patch_valid": None,
            "relative_paths": None,
            "files": [],
            "apply_check": None,
            "apply_stderr": "",
        }
        if not backend.available:
            row["status"] = "not_run_no_accelerated_model"
            row["error"] = backend.reason
            results.append(row)
            continue
        num_samples = max(1, config.num_samples)
        # Reuse the already-checked-out context worktree for non-mutating apply-checks so
        # best-of-N selection costs no extra network checkouts.
        do_apply_check = (
            bool(record)
            and context_worktree is not None
            and context_worktree.exists()
            and (config.apply_check or num_samples > 1)
        )
        candidates: List[Dict[str, Any]] = []
        sample_summaries: List[Dict[str, Any]] = []
        for sample_index in range(num_samples):
            seed = config.seed + sample_index
            cand: Dict[str, Any] = {
                "sample": sample_index,
                "seed": seed,
                "patch": "",
                "patch_valid": None,
                "relative_paths": None,
                "files": [],
                "apply_check": None,
                "apply_stderr": "",
            }
            try:
                raw = run_model_backend(
                    backend,
                    prompt,
                    timeout=config.timeout,
                    max_tokens=config.max_tokens,
                    temperature=config.temperature,
                    seed=(seed if (num_samples > 1 or config.temperature > 0) else None),
                )
            except Exception as exc:
                cand["error"] = str(exc)
                candidates.append(cand)
                sample_summaries.append({"sample": sample_index, "error": str(exc)[:300]})
                continue
            raw_path = config.out_dir / f"{instance_id}.sample{sample_index}.raw.txt"
            raw_path.write_text(raw)
            patch, error = extract_unified_diff(raw)
            cand["patch"] = patch
            cand["raw_path"] = str(raw_path)
            validation = validate_patch(patch)
            cand.update(validation)
            if error and not patch:
                cand["parse_error"] = error
            if patch and validation["patch_valid"] and do_apply_check:
                ok, stderr = git_apply_check_in(context_worktree, patch)
                cand["apply_check"] = ok
                cand["apply_stderr"] = stderr
            candidates.append(cand)
            sample_summaries.append({
                "sample": sample_index,
                "patch_valid": cand.get("patch_valid"),
                "relative_paths": cand.get("relative_paths"),
                "apply_check": cand.get("apply_check"),
                "files": cand.get("files"),
            })

        row["num_samples"] = num_samples
        row["samples"] = sample_summaries
        best = select_best_candidate(candidates)
        if best is None:
            row["status"] = "invalid_model_patch"
            errors = [c.get("parse_error") or c.get("error") for c in candidates]
            errors = [e for e in errors if e]
            if errors:
                row["error" if any(c.get("error") for c in candidates) else "parse_error"] = errors[0]
            results.append(row)
            continue

        row["selected_sample"] = best.get("sample")
        row["raw_path"] = best.get("raw_path", "")
        row["patch"] = best.get("patch", "")
        row["patch_valid"] = best.get("patch_valid")
        row["relative_paths"] = best.get("relative_paths")
        row["files"] = best.get("files", [])
        row["apply_check"] = best.get("apply_check")
        row["apply_stderr"] = best.get("apply_stderr", "")
        patch_path = config.out_dir / f"{instance_id}.candidate.diff"
        patch_path.write_text(row["patch"])
        row["patch_path"] = str(patch_path)
        row["status"] = "candidate_generated"
        results.append(row)
    return results


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--log-root", type=Path, default=DEFAULT_LOG_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--prediction-out", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/hindsight-swebench-repair-agent"))
    parser.add_argument("--dataset-name", default="princeton-nlp/SWE-bench")
    parser.add_argument("--split", default="test")
    parser.add_argument("--instance-id", action="append", dest="instance_ids")
    parser.add_argument(
        "--instance-ids-file",
        type=Path,
        default=None,
        help="File of instance ids (JSON list or newline-delimited) to target, e.g. the "
        "resolvable-offline subset from swebench_gold_ceiling. Overrides --limit.",
    )
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-context-files", type=int, default=8)
    parser.add_argument("--per-file-char-limit", type=int, default=12000)
    parser.add_argument("--apply-check", action="store_true")
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1,
        help="Best-of-N: generate this many candidates per instance and keep the best "
        "apply-clean diff. Needs the MLX backend for sampling diversity.",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0, help="Base seed; sample i uses seed+i.")
    parser.add_argument(
        "--allow-cpu-model",
        action="store_true",
        help="Permit CPU-only repair model commands. Not recommended on memory-constrained laptops.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    explicit_ids = list(args.instance_ids or [])
    if args.instance_ids_file:
        explicit_ids.extend(read_instance_ids_file(args.instance_ids_file))
    explicit_ids = _dedupe(explicit_ids)
    cases = load_failed_cases(
        args.audit,
        instance_ids=explicit_ids or None,
        limit=None if explicit_ids else args.limit,
    )
    config = RepairAgentConfig(
        out_dir=args.out_dir,
        work_dir=args.work_dir,
        dataset_name=args.dataset_name,
        split=args.split,
        timeout=args.timeout,
        max_tokens=args.max_tokens,
        per_file_char_limit=args.per_file_char_limit,
        max_context_files=args.max_context_files,
        require_accelerator=not args.allow_cpu_model,
        apply_check=args.apply_check,
        num_samples=args.num_samples,
        temperature=args.temperature,
        seed=args.seed,
    )
    backend = detect_model_backend(require_accelerator=config.require_accelerator)
    records: Mapping[str, Mapping[str, Any]]
    if backend.available:
        records = load_swebench_records(
            dataset_name=args.dataset_name,
            split=args.split,
            instance_ids=[case["instance_id"] for case in cases],
        )
    else:
        # Avoid dataset/cache work when the run is only documenting that no safe model is configured.
        records = {}
    rows = run_repair_agent(cases, records, backend=backend, config=config, log_root=args.log_root)
    prediction_out = args.prediction_out or (args.out_dir / "predictions.jsonl")
    write_predictions(rows, prediction_out)
    output = {
        "prediction_path": str(prediction_out),
        "summary": build_summary(rows, backend),
        "results": rows,
    }
    result_path = args.out_dir / "repair_agent_results.json"
    result_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output["summary"], indent=2))
    print(f"wrote {result_path}")
    print(f"wrote {prediction_out}")


if __name__ == "__main__":
    main()
