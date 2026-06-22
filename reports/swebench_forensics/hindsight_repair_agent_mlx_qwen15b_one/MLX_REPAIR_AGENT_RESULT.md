# Hindsight MLX Repair-Agent Probe

## Bottom Line

- `mlx-lm` was installed into the project venv and verified on Apple Metal/GPU.
- One Hindsight repair-agent generation was run with
  `mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit`.
- The model produced a non-empty valid unified diff for `django__django-10880`.
- The patch passed `git apply --check`, so the automated pipeline is no longer empty at
  generation/apply-check time.
- The generated patch repeated the old wrong-file repair pattern in
  `django/db/models/sql/compiler.py`; based on the prior official failure for the same patch
  shape, it is not expected to resolve the task.
- This revealed a real repair-agent context bug: retrieval was over-anchored to the failed
  Hindsight patch/localized file.

## Probe Metrics

| metric | value |
|---|---:|
| cases | 1 |
| backend | `mlx_lm` |
| model | `mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit` |
| patches_generated | 1 |
| valid_patches | 1 |
| relative_path_patches | 1 |
| apply_checked | 1 |
| apply_clean | 1 |
| official_resolved | not run |

## Generated Patch

The generated patch touched:

- `django/db/models/sql/compiler.py`

That is the same wrong file family as the failed replay patch. The correct production file for
this task is expected to be discoverable from issue/test evidence as
`django/db/models/aggregates.py`.

## Fix Applied After Probe

`hindsight.eval.swebench_repair_agent` now:

- prioritizes problem-statement terms before noisy official-run log tokens,
- retrieves repository files using weighted `class <Symbol>` / `def <Symbol>` searches,
- penalizes docs/static/tests matches when ranking source context,
- includes retrieved files alongside Hindsight-localized seed files,
- explicitly tells the model that the replay patch is known-failed and should not be repeated.

A local retrieval check for `django__django-10880` now includes:

- `django/db/models/aggregates.py`

## Current Blocker

The second MLX generation attempt, after the retrieval fix, was blocked by the Codex approval
layer because the thread hit its escalated-action usage limit. I did not bypass that. The next
run should regenerate `django__django-10880` with the patched retrieval, then expand to a
small batch before official Docker evaluation.

