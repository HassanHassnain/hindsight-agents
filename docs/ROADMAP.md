# Roadmap

## Done (v0.1)

- OTel-style trace schema; non-invasive recorder; JSONL store.
- Provider abstraction: `mock` (default/free), `anthropic`, `openai`, `local`.
- Deterministic replay via response-cache determinization (**100%** on recorded runs),
  including a test that proves the cache (not the model) provides determinism.
- 5-agent demo app + 6 programmed fault types + self-verifying corpus generator.
- Execution-graph builder + structural and graph-consistency features.
- Attributors: heuristic, LLM-judge (3 strategies), **counterfactual root-cause
  search**, **learned** (logreg/GBM), and a **GNN** (GPU).
- Eval harness (stratified split, agent/step accuracy, overhead, ablations) +
  Who&When loader.
- Self-contained HTML dashboard; CLI; test suite; LangGraph adapter.

## Done (v0.2 — GPU tier, trained & measured)

- **Scaled the corpus to 5,000** labeled failures (`corpus_5k.jsonl`, seed 0); full
  re-eval is stable (counterfactual 1.000, GBM 0.992 on a 2,000-case held-out split).
- **Trained + evaluated the GraphSAGE GNN** on GPU (`train_gnn`): **0.842** held-out —
  an honest message-passing baseline that underperforms the tabular GBM.
- **QLoRA-fine-tuned an open AgenTracer-style LM tracer** (Qwen2.5-7B, 4-bit) via
  `build_tracer_data` → `train_tracer` → `eval_tracer`: **0.998 agent/step** on the
  held-out split in a single forward pass (no replay) — the top deployable method.

## Near-term

- **Wire the tracer in as a real `llm_judge` backend**: serve the adapter with vLLM
  and point `provider=local` at it, so the LLM-judge path runs the fine-tuned tracer
  at zero API cost.
- **More fault families**: bad tool selection, dropped messages, infinite loops,
  prompt-injection between agents; more agent topologies.
- **Real Who&When numbers** with a local model, reported alongside the synthetic
  corpus.

## Done — trace replay regression checks

- Verify saved traces against changed workflow code in CI.
- Replay decorated model and tool requests from captured evidence and stop at
  the first incompatible call. [Measured replay and attribution results](../analysis/RESULTS.md#part-ix--recorded-tool-replay-and-external-comparison)

## Frontier (the ambitious stretch)

- **Online attribution** — run the counterfactual search *during* execution to
  enable self-healing: detect the decisive step as it happens and re-route.
- **Cross-model counterfactuals** — "would model Y have succeeded here?" by
  substituting a stronger model's output at a candidate step during replay.
- **More frameworks** — first-class adapters beyond LangGraph (OpenAI Agents SDK,
  CrewAI, AutoGen) via the same recorder contract.
- **Oracle-free counterfactuals** — replace the clean-rerun oracle with a learned
  critic / test assertions so counterfactual attribution applies to production runs
  without ground truth.

## SWE-bench program repair (next steps)

Hindsight runs the official SWE-bench evaluator end to end on Apple silicon and measures an
**oracle ceiling of 39/40** winnable offline (README → SWE-bench section;
`reports/swebench_forensics/REPAIR_CEILING_RESULTS.md`). The local repair baseline
(Qwen2.5-Coder-14B 4-bit, best-of-5) generates apply-clean, right-*file* patches but resolves
**0/32** — the remaining gap is fix *quality*, not localization or harness wiring. Closing it,
roughly in increasing leverage and cost:

- **Stronger generator** — Qwen2.5-Coder-32B (4-bit fits 24 GB unified memory with the Docker
  VM stopped), or a frontier API model behind the existing backend interface. Single-shot
  best-of-N likely yields only a low single-digit resolve count — a modest first move off zero.
- **Agentic test-feedback loop** *(the real lever)* — apply the candidate, run its
  `FAIL_TO_PASS` tests inside the instance container, feed failures back, and iterate. This is
  how SWE-bench solvers reach 20–40%; it turns the harness from a one-shot grader into a reward
  signal. Cost: meaningful implementation plus much slower wall-clock under QEMU x86_64
  emulation.
- **Native / cloud eval** — replace emulated colima with `--modal` or an x86 host to remove the
  ~9 min/instance emulation tax and make iterate-and-verify loops practical.
- **Retrieval upgrade** — embed-rank the repository and pull call-site neighbourhoods instead of
  single-shot keyword hits.

**ROI note:** with a single-shot generator the ceiling is low; the test-feedback loop is the
high-leverage investment but is a sub-project in itself — hence tracked here as future work
rather than asserted as a shipped capability.

## Hardware notes (multi-RTX-3090)

- GNN training is minutes on one GPU; the cluster is for corpus scale + sweeps.
- A 7–8B tracer fits in **4-bit on a single 3090** (~18 GB peak at batch 4, seqlen
  2048), so single-GPU QLoRA is the default and needs no NCCL.
- The 3-GPU DDP recipe (`configs/accelerate_3x3090.yaml`, `device_map={"":local_rank}`)
  works on boxes with healthy NVML. **Caveat:** NCCL enumerates *all* physical GPUs
  via NVML at init, so if one GPU has a broken NVML handle (e.g. fell off the bus),
  multi-GPU init fails (`nvmlDeviceGetHandleByIndex … Unknown Error`) and no
  `NCCL_*_DISABLE` flag bypasses it — fall back to single-GPU, which is plenty here.
- **Sharing the box:** always pin to free GPUs by **UUID**
  (`CUDA_VISIBLE_DEVICES=GPU-…`) so a co-tenant's training run is never touched.
- Serve the trained adapter with `vllm ... --tensor-parallel-size N` and point
  `provider=local` at it for zero-cost inference.
