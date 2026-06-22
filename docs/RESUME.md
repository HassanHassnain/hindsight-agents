# Résumé material — Hindsight

Pick the bullet set that matches the role. All numbers are reproducible
(`hindsight eval`, seed=0, 300-case corpus, 120-case held-out test).

## Project bullets (concise, quantified)

**Hindsight — Failure Attribution & Time-Travel Debugging for Multi-Agent LLM Systems**
*Python · scikit-learn · PyTorch Geometric · NetworkX · OpenTelemetry-style tracing*

- Built a framework-agnostic observability suite that **records, deterministically
  replays, and automatically attributes failures** in multi-agent LLM pipelines;
  achieved **100% replay determinism** via a response-cache determinization layer
  that pins stochastic model outputs.
- Designed a **counterfactual root-cause search** (delta-debugging over agent
  trajectories) that localizes the culprit agent **and** decisive step with **100%
  accuracy** on a 300-case seeded-bug benchmark — vs. **16–33%** for heuristic and
  LLM-judge baselines, and a **53.5%/14.2%** published ceiling on Who&When.
- Distilled the causal signal into a **learned graph-feature attributor** reaching
  **98.3% agent/step accuracy in a single pass (no replay, no oracle)**; an ablation
  shows graph-consistency features drive the gain (**+47 points** over
  structural-only).
- Engineered the entire pipeline to run **offline at zero API cost** (deterministic
  mock LLM) with optional Anthropic/OpenAI/local-GPU backends; shipped a CLI,
  a self-contained HTML debugging dashboard, a test suite, and a LangGraph adapter.
- Scaled the corpus to **5,000** failures and **QLoRA-fine-tuned a Qwen2.5-7B "LM
  tracer"** (open analogue of AgenTracer-8B) that reaches **99.8% agent/step accuracy
  on a 2,000-case held-out split in a single forward pass** — matching the
  counterfactual oracle without replay, and beating a GraphSAGE GNN baseline (84.2%)
  and the GBM (99.2%); trained 4-bit on a single RTX-3090 with `peft`/`bitsandbytes`.
- Ran a **distribution-shift study** (train on some fault types, test on unseen ones)
  to check the result wasn't just random-split saturation: the **causal counterfactual
  method stayed 100% on every split** while the feature-based GBM **collapsed to 0%** on
  novel failure modes; the LM tracer generalized to a new fault *mechanism* for a seen
  agent (**99.5%** vs GBM 63%) and showed **partial zero-shot transfer to unseen culprit
  agents (27% vs GBM 0%)** via pretrained semantics — turning a saturated number into a
  defensible, mechanistic result.
- **Closed the loop with a non-oracle debugger:** a **training-free consistency-
  counterfactual** that re-derives each step from its own inputs, names the culprit,
  **proposes a fix, and verifies it by replaying the fix**. It holds **0.97–1.0 agent
  accuracy under distribution shift where the fine-tuned LM (0.27) and the GBM (0.00)
  collapse**, at **zero replay cost** — and emits a reproducible JSON/Markdown failure
  report (deterministic replay + root cause + verified fix) per run.
- **Built a multi-tool, multi-agent benchmark** (6 local tools: RAG/retrieve, search,
  memory, calc, code-exec, file; 12 fault families incl. corrupted-source & multi-fault)
  and a **real LangGraph adapter demo** (record → deterministic replay → root cause → fix
  verified by re-running the graph). A **tool-verified counterfactual** (re-runs the actual
  tool) + consistency reaches **1.000 top-1/top-3 localization on in-trace-detectable
  faults including an unseen-tool split** (vs 0.44 learned) with verified-fix 1.000 — and,
  honestly, **0.79 on the full hard suite**: a corrupted knowledge *source* defeats every
  trace-based method (incl. the oracle counterfactual), which I report as the paradigm's
  principled limit. <1% recording overhead; deterministic replay 100%.
- **Validated externally on TWO public benchmarks** — **Who&When** (ICML 2025, 184 traces)
  and **TraceElephant** (220 SWE-agent/Captain/Magentic traces) — via loaders into the
  trace schema, plus a non-LangGraph crew imported through **OpenTelemetry**. Built an
  **applicability detector** that, per trace, reports which modes are valid. Honest scoping
  result: the distinctive non-oracle modes need replayable tools / checkable invariants, so
  on logged conversations the system reduces to the standard baselines (learned GBM ~0.45–
  0.56 agent-acc; local-7B judge 0.24 < heuristic 0.49 < frontier ceiling 0.54) — establishing
  *where* it adds value (tool-using agents, e.g. SWE-bench) and *where* it cannot apply,
  rather than claiming benchmark dominance.
- **Demonstrated the *need* for replay-based debugging on a reproducible-environment public
  benchmark (TraceElephant/SWE-bench):** trace-only attribution scores **0.000** on the
  SWE-agent traces (the mistakes are semantically-wrong-but-successful edits, invisible
  without re-running the tests), so the tool-verified/counterfactual modes are exactly what's
  needed; shipped a SWE-bench harness that reconstructs raw editor actions into 44 real
  prediction records and completed the official Docker run: 40 non-empty patches evaluated,
  4 empty patches counted, **0 resolved / 40 unresolved / 0 harness errors**; forensic audit
  proves the wrapper is trusted via a resolving Sphinx gold patch and scopes the result as
  debugger/replay evidence, not SWE-bench repair-agent performance. Follow-up selected
  repo-context repair synthesis produced 7 valid/apply-clean patches and **5/5 completed
  official selected resolves**, showing the blocker is repair synthesis rather than the
  evaluator path; added a general Hindsight SWE-bench repair-agent entrypoint that requires
  an accelerator-backed code model before making benchmark-wide repair claims.

## One-liner (for the top of a CV)

> Time-travel debugger + failure-attribution suite for multi-agent LLM systems:
> deterministic record/replay (100%) and a training-free non-oracle counterfactual that
> stays 0.97–1.0 under distribution shift where fine-tuned-LLM/GBM attributors collapse
> to 0–27% — with a verified-fix debugging workflow.

## 30-second pitch (interviews)

Multi-agent LLM systems fail opaquely and the best published methods only hit ~50%
at naming the guilty agent. I built Hindsight, which records every step into a
structured trace, replays it deterministically by caching model responses, and then
finds the root cause two ways: a *counterfactual* search that reverts each step to
its correct value and watches for the outcome to flip (causal, exact, but needs
replays), and a *learned graph model* that predicts the culprit in one pass from
trace-consistency features. The learned model recovers 98% of the oracle's accuracy
with zero replay — and the whole thing runs offline for free, with a GPU tier for
training a small LM tracer on my own hardware.

## Talking points / what it demonstrates

- **Systems**: record-replay, determinization under nondeterminism, delta-debugging.
- **ML**: feature engineering, ablation discipline, train/test rigor, GNNs, QLoRA.
- **Research literacy**: grounded in Who&When (ICML 2025), AgenTracer, TraceElephant.
- **Engineering**: clean package, provider abstraction, CLI, dashboard, tests, CI-ready.
- **Honesty**: clear about the synthetic corpus and the counterfactual oracle; the
  headline ML claim is held-out generalization.
