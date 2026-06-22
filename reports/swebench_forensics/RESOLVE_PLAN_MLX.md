# Turning 0/40 into a non-zero resolved rate (MLX / Apple-silicon path)

_Date: 2026-06-21 · Scope: Hindsight SWE-bench repair agent · Target machine: Apple Mac (MLX)_

## 1. Why the repair agent currently resolves 0/40

The 0/40 is **not** one bug. It is three separate things, and only one of them is "the model":

1. **The harness is fine.** From the forensic audit `harness_sanity`, all 40 non-empty predictions are valid unified diffs, **40/40 apply**, and **40/40 execute tests**. Nothing is mechanically broken in prediction format, checkout, or evaluation wiring. The sphinx-doc__sphinx-10323 **gold** patch was run through the official Docker evaluator and **resolved cleanly (41 tests pass)** — proof the pipeline can produce a resolved instance.

2. **Some instances cannot resolve offline — even with the perfect patch.** The psf__requests-1724 **gold** patch applied cleanly but **resolved = false**: 33 of its tests fail with HTTP `503` because they call an external service the sealed Docker sandbox has no network for. No repair model can ever win those. They are not fair targets and must be excluded before judging the model.

3. **The model was far too weak, but localization is already good.** A 1.5B coder model essentially cannot author a correct fix for real Django/SymPy/Sphinx bugs. Crucially though, the failed agents **already edited the correct file in 32/40 cases**, and **29/40 are "right file, wrong fix"** (`insufficient_or_wrong_fix`, `wrong_or_overbroad_fix`, `regression`). So the bottleneck is fix *quality*, not finding the file — exactly what a stronger model plus best-of-N improves.

| Evidence (from `swebench_forensic_audit.json`) | Value |
|---|---|
| Non-empty predictions that apply / run tests | 40 / 40 |
| Gold patch resolves — sphinx-10323 | ✅ resolved |
| Gold patch resolves — requests-1724 | ❌ unresolved (network 503) |
| Failed agent touched the correct file | 32 / 40 |
| "Right file, wrong fix" instances | 29 / 40 |
| Offline-resolvable ceiling across all 40 | **never measured** |

The single most important missing experiment is measuring that **offline-resolvable ceiling**: how many of the 40 resolve when handed their own gold patch. That number is the real denominator. The plan below measures it first, then attacks the winnable subset with a much stronger model.

## 2. Strategy

```
Step A  Gold-ceiling sweep      -> which of the 40 are winnable offline?      (Docker only, no model)
Step B  Pick MLX model by RAM   -> jump from 1.5B to 7B / 14B / 32B coder
Step C  Repair best-of-N        -> run the model only on the winnable subset, keep best apply-clean diff
Step D  Official Docker eval     -> measure real resolved rate
```

## 3. New tooling added (verified by unit tests, ruff-clean)

**`hindsight.eval.swebench_gold_ceiling`** — emits gold predictions for exactly the repair
target set (non-empty, unresolved) and runs the official evaluator, then writes the resolved
("winnable-offline") instance ids to a file the repair agent can consume.

**`hindsight.eval.swebench_repair_agent`** gained three levers:
- `--instance-ids-file PATH` — target only the winnable subset (JSON list or newline text; `#` comments ok). Overrides `--limit`.
- `--num-samples N` + `--temperature T` + `--seed S` — **best-of-N**: generate N candidates per instance and automatically keep the best one (applies cleanly > valid diff > minimal). Diversity needs the MLX backend; `seed` advances per sample. Apply-checks reuse the existing context checkout, so there is no extra network cost.
- MLX calls now forward `--temp`/`--seed` (mlx_lm applies the model's chat template by default).

Pre-computed target lists (written alongside this doc):
- `repair_targets_all.txt` — all 40 target instance ids.
- `repair_targets_priority.txt` — the 29 "right file, wrong fix" best-bets (use after the ceiling sweep narrows it; **drop requests-1724**, which the sweep will flag).

## 4. Runbook (run these on the Mac, inside the project venv with Docker running)

Prereqs: `mlx-lm` installed in `.venv` (already done in a prior session), `swebench` installed, Docker Desktop running. Keep HF/MLX caches inside the repo as before:
`export HF_HOME=$PWD/.cache/huggingface`.

### Step A — Measure the offline-resolvable ceiling (no model)

```bash
python -m hindsight.eval.swebench_gold_ceiling \
  --out reports/swebench_forensics/gold_ceiling/predictions.jsonl \
  --report-dir reports/swebench_forensics/gold_ceiling \
  --resolved-ids-out reports/swebench_forensics/gold_ceiling/resolvable_ids.txt \
  --run-evaluation --run-id gold_ceiling --max-workers 4
```

This prints `resolvable-offline ceiling: K/40` and writes `resolvable_ids.txt`. Expectation: **K is high** — most of these repos (sphinx, sympy, astropy, matplotlib, pytest, sklearn, xarray, most django) run tests offline. requests-1724 will be excluded; watch for a couple of other network/timezone-fragile instances. **K is the true denominator** for the model run.

### Step B — Choose the MLX model by available RAM

Pick the largest you can fit (close other apps first; check with `vm_stat`). All are 4-bit MLX:

| Mac unified memory | Recommended `HINDSIGHT_REPAIR_MLX_MODEL` | ~weights |
|---|---|---|
| 16 GB | `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` | ~4.3 GB |
| 24–32 GB | `mlx-community/Qwen2.5-Coder-14B-Instruct-4bit` (verify repo; else `lmstudio-community/Qwen2.5-Coder-14B-Instruct-MLX-4bit`) | ~8 GB |
| 36 GB+ | `mlx-community/Qwen2.5-Coder-32B-Instruct-4bit` | ~18 GB |

Even the 7B is a large jump from 1.5B and is the realistic floor for ever resolving a SWE-bench instance. Prefer the biggest that fits — quality scales sharply with size here.

### Step C — Repair the winnable subset with best-of-N

```bash
export HF_HOME=$PWD/.cache/huggingface
export HINDSIGHT_REPAIR_MLX_MODEL=mlx-community/Qwen2.5-Coder-7B-Instruct-4bit   # or 14B/32B

python -m hindsight.eval.swebench_repair_agent \
  --instance-ids-file reports/swebench_forensics/gold_ceiling/resolvable_ids.txt \
  --out-dir reports/swebench_forensics/repair_mlx_coder \
  --prediction-out reports/swebench_forensics/repair_mlx_coder/predictions.jsonl \
  --num-samples 5 --temperature 0.6 \
  --max-tokens 2048 --per-file-char-limit 8000 --max-context-files 6 \
  --timeout 1800 --apply-check
```

Notes: `--num-samples 5 --temperature 0.6` gives the weak-ish local model five shots and keeps the best apply-clean diff — the highest-leverage knob for moving off zero. Start with the 8 smallest-fix instances if you want a fast signal first (e.g. django-11206/11333/11451/11490/11265, pytest-10081, sphinx-10466, sklearn-10908, plus the confirmed-winnable sphinx-10323). Drop `--num-samples` to 1 for a quick smoke test.

### Step D — Official Docker evaluation of the generated predictions

```bash
python -m swebench.harness.run_evaluation \
  --dataset_name princeton-nlp/SWE-bench --split test \
  --predictions_path reports/swebench_forensics/repair_mlx_coder/predictions.jsonl \
  --run_id hindsight_repair_mlx --max_workers 4
```

The run summary's `resolved_ids` is your real number. Even a few here turns 0/40 into a defensible end-to-end result: Hindsight localizes → a stronger repair model fixes → official harness confirms.

## 5. Expected outcome and honest framing

- Step A produces a **legitimate harness-validation number** (gold ceiling K/40) you can report as the upper bound — clearly labeled oracle, not a capability claim.
- Step C/D produces the **real** resolved count. A 7B–32B coder with best-of-N, aimed only at winnable "right file, wrong fix" instances, should resolve a handful (a single-digit count is a realistic, honest first result; 32B does meaningfully better than 7B).
- Report it as `resolved / K` (winnable denominator) **and** `resolved / 40`, and state plainly that requests-1724-style instances are excluded because their gold patch cannot resolve offline.

## 6. What was changed in code

`src/hindsight/eval/swebench_gold_ceiling.py` (new), and `swebench_repair_agent.py`
(`--instance-ids-file`, best-of-N selection, MLX temp/seed). Tests:
`tests/test_swebench_gold_ceiling.py` (new) and additions to
`tests/test_swebench_repair_agent.py`. Full suite: 60 passed, 1 skipped; ruff clean.
No oracle leakage: gold file labels are still excluded from repair prompts (covered by an
existing test).
