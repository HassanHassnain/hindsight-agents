"""Tests for the (Docker-gated) SWE-bench replay harness — the non-Docker parts."""

import json
import subprocess

from hindsight.eval.swebench_harness import (
    apply_trace_actions, blocker_classification, docker_available, error_evidence_attribution,
    ground_truth_skip_steps, reconstruct_actions, reconstruct_raw_actions, run_official_evaluation,
    to_swebench_prediction)
from hindsight.eval.traceelephant import _te_to_run
from hindsight.applicability import applicability

_MD = {"task_id": "psf__requests-1724", "task_instruction": "fix", "system_name": "swe-agent",
       "mistake_agent": "bash", "mistake_step": "2", "tests_status": {}}
_STEPS = [
    {"step_id": 1, "agent_name": "str_replace_editor",
     "output": {"choices": [{"message": {"content": "edited file ok"}}]}},
    {"step_id": 2, "agent_name": "bash",
     "output": {"choices": [{"message": {"content": "Traceback (most recent call last): AssertionError"}}]}},
]


def test_docker_available_is_bool():
    assert isinstance(docker_available(), bool)


def test_reconstruct_actions_and_prediction():
    run = _te_to_run(_MD, _STEPS, "swe-agent-runs-swe-bench:psf__requests-1724")
    acts = reconstruct_actions(run)
    assert len(acts) == 2 and acts[0]["agent"] == "str_replace_editor"
    pred = to_swebench_prediction(run)              # instance_id from the run_id suffix (loader convention)
    assert pred["instance_id"] == "psf__requests-1724" and "model_patch" in pred


def test_error_evidence_flags_failure_signal():
    run = _te_to_run(_MD, _STEPS, "swe:2")
    a = error_evidence_attribution(run)
    assert a.predicted_step_index == 1            # step 2 (index 1) has the traceback


def test_blocker_classification_swe_vs_nonrepro():
    swe = _te_to_run(_MD, _STEPS, "swe-agent-runs-swe-bench:psf__requests-1724")
    b = blocker_classification(swe)
    assert b["replayable_in_principle"] is True
    assert applicability(swe)["modes"]["counterfactual_replay"] == "applicable"
    if docker_available():
        assert "docker_unavailable" not in b["blockers_here"]
    else:
        assert "needs_swebench_image" in b["blockers_here"]
    assert "swebench" in b["tool_verified_command"]

    gaia_md = {**_MD, "system_name": "magentic"}
    gaia = _te_to_run(gaia_md, _STEPS, "magentic-runs-gaia:t1")
    g = blocker_classification(gaia)
    assert g["replayable_in_principle"] is False  # web/file tools — not reproducible offline


def _call(name, args):
    return {"function": {"name": name, "arguments": json.dumps(args)}}


def test_reconstruct_raw_actions_prefers_tool_logs():
    steps = [{"step_id": 7, "agent_name": "editor", "tool_logs": [
        _call("str_replace_editor", {"command": "view", "path": "/testbed/pkg.py"})
    ]}]
    actions = reconstruct_raw_actions(steps)
    assert actions == [{
        "step_id": 7,
        "agent": "editor",
        "name": "str_replace_editor",
        "args": {"command": "view", "path": "/testbed/pkg.py"},
    }]


def test_apply_trace_actions_builds_git_diff(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "pkg.py").write_text("VALUE = 'old'\n")
    subprocess.run(["git", "init", "--quiet"], cwd=repo, check=True)
    subprocess.run(["git", "add", "pkg.py"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@example.com", "-c", "user.name=Test",
         "commit", "--quiet", "-m", "base"],
        cwd=repo,
        check=True,
    )

    steps = [
        {"step_id": 1, "tool_logs": [
            _call("str_replace_editor", {
                "command": "str_replace",
                "path": "/testbed/pkg.py",
                "old_str": "VALUE = 'old'",
                "new_str": "VALUE = 'new'",
            })
        ]},
        {"step_id": 2, "tool_logs": [
            _call("str_replace_editor", {
                "command": "insert",
                "path": "/testbed/pkg.py",
                "insert_line": 1,
                "new_str": "EXTRA = True\n",
            })
        ]},
    ]
    stats = apply_trace_actions(repo, steps)
    assert stats["file_mutations"] == 2
    diff = subprocess.run(["git", "diff"], cwd=repo, check=True, text=True,
                          capture_output=True).stdout
    assert "VALUE = 'new'" in diff
    assert "EXTRA = True" in diff


def test_apply_trace_actions_can_skip_counterfactual_step(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "pkg.py").write_text("VALUE = 'old'\n")
    subprocess.run(["git", "init", "--quiet"], cwd=repo, check=True)
    subprocess.run(["git", "add", "pkg.py"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@example.com", "-c", "user.name=Test",
         "commit", "--quiet", "-m", "base"],
        cwd=repo,
        check=True,
    )

    steps = [
        {"step_id": 3, "tool_logs": [
            _call("str_replace_editor", {
                "command": "str_replace",
                "path": "/testbed/pkg.py",
                "old_str": "VALUE = 'old'",
                "new_str": "VALUE = 'new'",
            })
        ]},
        {"step_id": 4, "tool_logs": [
            _call("str_replace_editor", {
                "command": "insert",
                "path": "/testbed/pkg.py",
                "insert_line": 1,
                "new_str": "EXTRA = True\n",
            })
        ]},
    ]
    stats = apply_trace_actions(repo, steps, skip_step_ids=[3])
    assert stats["counterfactual_skipped_calls"] == 1
    diff = subprocess.run(["git", "diff"], cwd=repo, check=True, text=True,
                          capture_output=True).stdout
    assert "VALUE = 'new'" not in diff
    assert "EXTRA = True" in diff


def test_ground_truth_skip_steps_uses_trace_metadata():
    traces = [
        {"instance_id": "a", "metadata": {"mistake_step": "9"}},
        {"instance_id": "b", "metadata": {"mistake_step": None}},
    ]
    assert ground_truth_skip_steps(traces) == {"a": [9]}


def test_run_official_evaluation_resolves_prediction_path(tmp_path, monkeypatch):
    pred = tmp_path / "preds.jsonl"
    pred.write_text("")
    report_dir = tmp_path / "reports"
    captured = {}

    def fake_run(cmd, check, env, cwd):
        captured["cmd"] = cmd
        captured["check"] = check
        captured["env"] = env
        captured["cwd"] = cwd
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("hindsight.eval.swebench_harness.docker_subprocess_env", lambda: {})
    monkeypatch.setattr("hindsight.eval.swebench_harness.subprocess.run", fake_run)

    run_official_evaluation(pred, report_dir=report_dir)

    cmd = captured["cmd"]
    pred_arg = cmd[cmd.index("--predictions_path") + 1]
    assert pred_arg == str(pred.resolve())
    assert captured["cwd"] == report_dir.resolve()
