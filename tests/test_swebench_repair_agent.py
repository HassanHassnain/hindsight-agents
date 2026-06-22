from pathlib import Path

import hindsight.eval.swebench_repair_agent as ra
from hindsight.eval.swebench_repair_agent import (
    ModelBackend,
    RepairAgentConfig,
    build_repair_prompt,
    candidate_files,
    detect_model_backend,
    extract_search_terms,
    extract_unified_diff,
    read_file_contexts,
    read_instance_ids_file,
    retrieve_relevant_files,
    run_repair_agent,
    select_best_candidate,
    validate_patch,
)


def test_candidate_files_excludes_oracle_gold_files():
    case = {
        "blamed_step_files": ["pkg/core.py"],
        "files_edited": ["pkg/other.py", "/tmp/bad.py", "../bad.py"],
        "gold_files": ["pkg/gold_only.py"],
    }

    assert candidate_files(case) == ["pkg/core.py", "pkg/other.py"]


def test_build_repair_prompt_uses_hindsight_and_not_gold_files():
    case = {
        "instance_id": "repo__proj-1",
        "primary_category": "wrong_file",
        "blamed_step_files": ["pkg/core.py"],
        "files_edited": ["pkg/other.py"],
        "gold_files": ["pkg/secret.py"],
        "patch_excerpt": "diff --git a/pkg/other.py b/pkg/other.py\n",
        "representative_log_excerpt": "AssertionError",
    }
    record = {
        "repo": "repo/proj",
        "base_commit": "abc123",
        "problem_statement": "Fix the thing.",
    }
    prompt = build_repair_prompt(
        case,
        record,
        {"pkg/core.py": "def broken():\n    pass\n"},
        {"test_output.txt": "AssertionError: expected 2"},
    )

    assert "Hindsight's SWE-bench repair agent" in prompt
    assert "pkg/core.py" in prompt
    assert "pkg/secret.py" not in prompt
    assert "Return only a unified diff" in prompt


def test_extract_unified_diff_from_fenced_model_output():
    text = """Here is the fix:

```diff
diff --git a/pkg/core.py b/pkg/core.py
--- a/pkg/core.py
+++ b/pkg/core.py
@@ -1 +1 @@
-old
+new
```
"""

    patch, error = extract_unified_diff(text)
    assert error is None
    assert patch.startswith("diff --git a/pkg/core.py b/pkg/core.py")
    assert validate_patch(patch)["relative_paths"] is True


def test_detect_model_backend_requires_accelerator_by_default():
    backend = detect_model_backend(
        {
            "HINDSIGHT_REPAIR_MODEL_CMD": "python repair.py",
            "HINDSIGHT_REPAIR_ACCELERATOR": "cpu",
        }
    )

    assert backend.available is False
    assert "accelerator" in backend.reason


def test_detect_model_backend_accepts_mlx_hint():
    backend = detect_model_backend(
        {
            "HINDSIGHT_REPAIR_MODEL_CMD": "python repair.py {prompt_file}",
            "HINDSIGHT_REPAIR_ACCELERATOR": "mlx",
        }
    )

    assert backend.available is True
    assert backend.accelerator == "mlx"


def test_read_file_contexts_is_bounded(tmp_path):
    path = tmp_path / "pkg"
    path.mkdir()
    (path / "core.py").write_text("0123456789")

    contexts = read_file_contexts(Path(tmp_path), ["pkg/core.py"], per_file_char_limit=4)

    assert contexts == {"pkg/core.py": "0123"}


def test_retrieve_relevant_files_can_escape_wrong_seed(tmp_path):
    root = Path(tmp_path)
    (root / "django/db/models/sql").mkdir(parents=True)
    (root / "django/db/models").mkdir(parents=True, exist_ok=True)
    (root / "django/db/models/sql/compiler.py").write_text("class SQLCompiler: pass\n")
    (root / "django/db/models/aggregates.py").write_text(
        "class Aggregate:\n"
        "    def as_sql(self):\n"
        "        return 'COUNT(DISTINCT CASE WHEN)'\n"
        "class Count(Aggregate): pass\n"
    )
    case = {"representative_log_excerpt": "OperationalError near WHEN"}
    record = {
        "problem_statement": (
            "A Count annotation containing both a Case condition and distinct=True "
            "produces COUNT(DISTINCTCASE WHEN ...)."
        )
    }

    terms = extract_search_terms(case, record, {})
    files = retrieve_relevant_files(
        root,
        terms,
        ["django/db/models/sql/compiler.py"],
        max_files=3,
    )

    assert "django/db/models/aggregates.py" in files


def test_read_instance_ids_file_json_list(tmp_path):
    path = Path(tmp_path) / "ids.json"
    path.write_text('["a__a-1", "b__b-2", "a__a-1"]')

    assert read_instance_ids_file(path) == ["a__a-1", "b__b-2"]


def test_read_instance_ids_file_text_with_comments(tmp_path):
    path = Path(tmp_path) / "ids.txt"
    path.write_text("# resolvable subset\na__a-1\n\nb__b-2\n# trailing comment\nb__b-2\n")

    assert read_instance_ids_file(path) == ["a__a-1", "b__b-2"]


def test_select_best_candidate_prefers_apply_clean():
    valid_no_apply = {
        "sample": 0,
        "patch": "diff --git a/x b/x\n",
        "patch_valid": True,
        "relative_paths": True,
        "apply_check": False,
        "files": ["x"],
    }
    apply_clean = {
        "sample": 1,
        "patch": "diff --git a/y b/y\n",
        "patch_valid": True,
        "relative_paths": True,
        "apply_check": True,
        "files": ["y", "z"],  # more files, but applies cleanly -> still wins
    }

    best = select_best_candidate([valid_no_apply, apply_clean])
    assert best is not None
    assert best["sample"] == 1


def test_select_best_candidate_tiebreaks_to_minimal_diff():
    one_file = {
        "sample": 0,
        "patch": "diff --git a/x b/x\n",
        "patch_valid": True,
        "relative_paths": True,
        "apply_check": True,
        "files": ["x"],
    }
    three_files = {
        "sample": 1,
        "patch": "diff --git a/a b/a\n",
        "patch_valid": True,
        "relative_paths": True,
        "apply_check": True,
        "files": ["a", "b", "c"],
    }

    best = select_best_candidate([three_files, one_file])
    assert best is not None
    assert best["sample"] == 0


def test_select_best_candidate_none_when_all_empty():
    assert select_best_candidate([{"patch": ""}, {"patch": "   "}]) is None


def test_run_model_backend_mlx_uses_supported_subcommand(monkeypatch):
    # mlx_lm must be invoked as `python -m mlx_lm generate` (supported) and NOT the
    # deprecated `python -m mlx_lm.generate`; temperature/seed must be forwarded for best-of-N.
    captured = {}

    class FakeProc:
        returncode = 0
        stdout = "==========\n```diff\ndiff --git a/x b/x\n```\n=========="
        stderr = ""

    def fake_run(cmd, **kwargs):
        captured["cmd"] = list(cmd)
        return FakeProc()

    monkeypatch.setattr(ra.subprocess, "run", fake_run)
    backend = ModelBackend(
        name="mlx_lm",
        command="mlx-community/Qwen2.5-Coder-14B-Instruct-4bit",
        accelerator="mlx",
        mode="mlx_lm",
        available=True,
        reason="test",
    )

    out = ra.run_model_backend(
        backend, "prompt", timeout=60, max_tokens=128, temperature=0.6, seed=3
    )

    cmd = captured["cmd"]
    assert "mlx_lm.generate" not in cmd  # deprecated module entry point must not be used
    i = cmd.index("-m")
    assert cmd[i + 1 : i + 3] == ["mlx_lm", "generate"]
    assert cmd[cmd.index("--temp") + 1] == "0.6"
    assert cmd[cmd.index("--seed") + 1] == "3"
    assert "--model" in cmd
    assert out  # backend returns stdout for diff extraction


def test_run_repair_agent_best_of_n_selects_valid_candidate(tmp_path, monkeypatch):
    # Sample 0 yields no diff; sample 1 yields a valid one. Best-of-N must keep sample 1.
    outputs = [
        "sorry, I could not produce a patch",
        (
            "```diff\n"
            "diff --git a/pkg/core.py b/pkg/core.py\n"
            "--- a/pkg/core.py\n"
            "+++ b/pkg/core.py\n"
            "@@ -1 +1 @@\n"
            "-old\n"
            "+new\n"
            "```"
        ),
    ]
    calls = {"n": 0}

    def fake_run_model_backend(backend, prompt, *, timeout, max_tokens, temperature=0.0, seed=None):
        out = outputs[calls["n"] % len(outputs)]
        calls["n"] += 1
        return out

    monkeypatch.setattr(ra, "run_model_backend", fake_run_model_backend)

    backend = ModelBackend(
        name="external_command", command="stub", accelerator="mlx",
        mode="stdin", available=True, reason="test",
    )
    config = RepairAgentConfig(out_dir=Path(tmp_path) / "out", num_samples=2)
    case = {"instance_id": "repo__proj-1", "blamed_step_files": ["pkg/core.py"]}

    # Empty records -> no repo checkout/network; generation loop still runs.
    rows = run_repair_agent([case], {}, backend=backend, config=config)
    row = rows[0]

    assert calls["n"] == 2  # both samples were actually generated
    assert row["status"] == "candidate_generated"
    assert row["num_samples"] == 2
    assert row["selected_sample"] == 1
    assert row["patch"].startswith("diff --git a/pkg/core.py")
    assert (Path(config.out_dir) / "repo__proj-1.candidate.diff").exists()
