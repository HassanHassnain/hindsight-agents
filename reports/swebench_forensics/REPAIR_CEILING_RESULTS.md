# SWE-bench repair: oracle ceiling and a measured 14B repair baseline

_Apple silicon (M-series, 24 GB), official SWE-bench Docker harness under a QEMU x86_64
colima VM. Reproduce with [`scripts/resolve_swebench.sh`](../../scripts/resolve_swebench.sh)._

## Summary

| Measurement | Result |
|---|---:|
| Forensic repair targets (non-empty, unresolved) | 40 |
| **Oracle ceiling** — instance resolves offline given its **gold** patch | **39 / 40** |
| Only instance unwinnable offline | `psf__requests-1724` (tests need network) |
| 14B repair baseline — Qwen2.5-Coder-14B-4bit, best-of-5 — patches generated | 32 / 39 |
| &nbsp;&nbsp;… apply cleanly (`git apply --check`) | 29 / 32 |
| &nbsp;&nbsp;… **resolve `FAIL_TO_PASS`** | **0 / 32** |

## What "0/40" actually was

The headline replay number (0/40) is the result of replaying SWE-agent's *own* trajectories —
those edits are known-failed, so 0 is expected and correct. Separately, when this repair
program was first run on this machine the evaluator **errored on every instance**. Root cause
was **not** the model or the harness: colima keeps Docker storage on a persistent disk that
survived `colima delete`, and switching the VM architecture across debugging left an
arch-mismatched overlayfs — every image layer extracted to **0-byte binaries** (`exec format
error`). A clean QEMU x86_64 VM (`rm -rf ~/.colima` + recreate) fixed it; the gold-ceiling
sweep then resolved 39/40.

## Oracle ceiling — 39/40

Running each target's gold patch through the official evaluator:

- **39 resolved.** Most repos (django, sympy, astropy, matplotlib, sphinx, pytest,
  scikit-learn, xarray, seaborn) run their `FAIL_TO_PASS` suites fully offline.
- **1 not resolved:** `psf__requests-1724` — its tests call an external HTTP service the sealed
  sandbox cannot reach (returns 503), so no patch can resolve it offline.

This is an **oracle** number: it is the upper bound / harness validation, not a capability
claim. Winnable subset: [`gold_ceiling/resolvable_ids.txt`](gold_ceiling/resolvable_ids.txt).

> Operational note: the first 4-wide sweep left 16 instances in `error` from transient DNS
> failures during concurrent image pulls plus one stale container — re-running those 16 at
> 2-wide recovered 15 (all but `requests-1724`). Concurrency, not capability.

## 14B repair baseline — 0/32 resolved

Qwen2.5-Coder-14B-Instruct (4-bit MLX), best-of-5 at temperature 0.6, over the 39 winnable
instances, keeping the best apply-clean candidate per instance:

- **32 / 39** instances produced a usable patch; **29** applied cleanly.
- **0 / 32** resolved their `FAIL_TO_PASS` tests. 31 ran the tests and still failed; 1
  (`django__django-11292`) errored.
- Spot-check (`django-11206`, `django-10880`, `sympy-13757`): patch **applied**, but
  `FAIL_TO_PASS` stayed 0 passing — the patches touch the **right file** with a **wrong/
  insufficient fix**.

Example — `django-11206`, a plausible but incorrect fix (guards the scientific-notation branch
but does not handle the `decimal_pos` rounding the gold patch requires):

```diff
--- a/django/utils/numberformat.py
+++ b/django/utils/numberformat.py
@@ -30,7 +30,7 @@ def format(number, decimal_sep, decimal_pos=None, grouping=0, thousand_sep='',
-        if abs(exponent) + len(digits) > 200:
+        if abs(exponent) + len(digits) > 200 and decimal_pos is None:
```

**Interpretation.** Localization is not the bottleneck (the model edits the correct file); fix
*quality* is. A single-shot generate-and-apply-check loop with a 14B model is too weak for real
Django/SymPy/astropy bugs. Next steps (a stronger generator, and an agentic test-feedback loop)
are tracked in [`docs/ROADMAP.md`](../../docs/ROADMAP.md), not asserted here.

## Reproduce

```bash
# A. Oracle ceiling (Docker only, no model) → resolvable_ids.txt
scripts/resolve_swebench.sh ceiling

# B/C. Best-of-5 repair on the winnable subset (MLX; colima stopped to free RAM)
HINDSIGHT_REPAIR_MLX_MODEL=mlx-community/Qwen2.5-Coder-14B-Instruct-4bit \
  scripts/resolve_swebench.sh repair

# D. Official evaluation of the generated predictions
scripts/resolve_swebench.sh eval
```

Artifacts: gold summary `gold_ceiling/gold_ceiling.gold_ceiling.json`; repair predictions and
`repair_agent_results.json` under `repair_mlx_coder/`; eval summary
`repair_mlx_coder/eval_summary.json`.
