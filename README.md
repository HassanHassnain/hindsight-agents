<h1 align="center">Hindsight</h1>

<p align="center">
  <strong>Record, replay, and automatically attribute failures in multi-agent LLM systems.</strong>
</p>

<p align="center">
  <a href="https://github.com/HassanHassnain/hindsight-agents/actions/workflows/ci.yml"><img src="https://github.com/HassanHassnain/hindsight-agents/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.9%2B-4f46e5" alt="Python 3.9+"></a>
  <a href="#quickstart"><img src="https://img.shields.io/badge/runs-offline%20%C2%B7%20%240%20API%20cost-059669" alt="Runs offline, zero API cost"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-64748b" alt="License: MIT"></a>
</p>

<p align="center">
  <img src="docs/assets/hindsight-pipeline.svg" alt="Hindsight pipeline: record a trace, replay it deterministically, attribute the decisive culprit step, then suggest and verify a fix" width="100%">
</p>

Multi-agent LLM systems fail opaquely: an answer is wrong, but *which* agent, at
*which* step, caused it? The original Who&When study reported best results of
about **53.5%** agent accuracy and **14.2%** exact-step accuracy. Later work has
raised that bar. [Current comparison](analysis/RESULTS.md#part-ix--recorded-tool-replay-and-external-comparison)

Hindsight is a framework-agnostic **observability + debugging suite** that closes
the loop:

1. **Record** every LLM call, tool I/O, and agent step into a structured trace
   (OpenTelemetry-inspired schema).
2. **Replay** an executable workflow with its recorded model responses in occurrence
   order. Compare the resulting tool calls, data flow, final output, and outcome against
   the saved trace. Use the replay check in CI to catch drift.
3. **Attribute** the failure three ways: an **oracle counterfactual search**
   (the upper bound / auto-labeler), **learned** models (GBM/GNN, and a QLoRA
   fine-tuned LM tracer), and - the practical workflow - a **non-oracle
   consistency-counterfactual** that re-derives each step from its own inputs,
   names the culprit, **suggests a fix, and verifies the fix by replaying it**.

Here is the whole loop in one command - real output, fully offline:

<p align="center">
  <img src="docs/assets/hindsight-demo.gif" alt="Animated terminal: hindsight demo records a failing run, replays it with determinism 1.000, the oracle and the non-oracle attributor both name planner step 0 as the culprit, a fix is suggested and verified by counterfactual replay - the outcome flips" width="100%">
</p>

> **The headline finding:** in-distribution, learned attribution *saturates* (≈0.99)
> - but under realistic distribution shift (unseen failure types/agents) it
> **collapses** (GBM → 0.00, a fine-tuned 7B → 0.27). The training-free non-oracle
> consistency-counterfactual **stays 0.97-1.0 under that same shift, at zero replay
> cost** - so the deliverable is a debugging workflow that *keeps working when
> forward-only attribution breaks down*. See [§ distribution-shift](#does-it-generalize-distribution-shift-study).

Everything runs **offline with zero API cost** by default (a deterministic mock
LLM drives the whole pipeline); Anthropic, OpenAI, and **local open-weights**
backends are available behind one interface.

## Contents

- [Quickstart](#quickstart)
- [Headline results](#headline-results)
- [How it works](#how-it-works)
- [Benchmarks & external validation](#benchmarks--external-validation)
  - [Multi-tool benchmark (`tool_agent`)](#multi-tool-benchmark-tool_agent---the-realistic-world)
  - [Realistic case studies + framework integration](#realistic-case-studies--framework-integration)
  - [External validation (Who&When)](#external-validation-public-whowhen-benchmark)
  - [Benchmark leaderboard](#benchmark-leaderboard-internal--public)
  - [TraceElephant / SWE-bench replay](#reproducible-replay-test-traceelephant--swe-bench---the-sharpest-result)
  - [SWE-bench repair ceiling](#swe-bench-repair-oracle-ceiling--a-measured-repair-baseline)
- [Scaling up (GPU tier)](#scaling-up-gpu-tier---trained--measured)
  - [Does it generalize? (distribution-shift study)](#does-it-generalize-distribution-shift-study)
- [Relationship to the literature](#relationship-to-the-literature)
- [Scientific honesty](#scientific-honesty)
- [Repository map](#repository-map) · [Documentation](#documentation) · [Contributing](#contributing--development) · [Citation](#citation)

---

## Quickstart

```bash
pip install -e .            # core only; CPU-only, no API keys, no GPU

hindsight demo              # record -> replay -> attribute -> suggest+verify a fix
hindsight corpus --n 300    # generate the labeled seeded-bug corpus
hindsight eval --n 300      # compare all attributors -> results table
hindsight replay --run data/corpus/corpus.jsonl --check  # fail CI on trace drift
hindsight report --run R.jsonl            # reproducible JSON+Markdown failure report
hindsight view --run R.jsonl --out v.html # self-contained HTML trace viewer (before/after fix)
hindsight patch --run R.jsonl --step calc:0 --value 187.0   # human-in-the-loop fix + replay
hindsight dashboard --n 60  # self-contained HTML results dashboard

# real LangGraph app: record -> deterministic replay -> root cause -> verified fix
python examples/langgraph_demo.py
python examples/nonoracle_debug.py        # the non-oracle debugging workflow
```

Or drive it from Python:

```python
from hindsight.corpus import generate
from hindsight.replay import replay
from hindsight.attribution import CounterfactualAttributor, LearnedAttributor

runs = generate(40)                       # labeled failures from the demo app
print(replay(runs[0]).determinism)        # 1.0  - deterministic time-travel replay

cf = CounterfactualAttributor().attribute(runs[0])
print(cf.predicted_agent, cf.predicted_step_index)   # the culprit + decisive step

learned = LearnedAttributor(model="gbm").fit(runs[10:])
print(learned.attribute(runs[0]).predicted_agent)    # one-pass prediction, no replay
```

`./demo.sh` runs a 60-second tour of all five workflows (non-oracle debug, case
studies, LangGraph, OTel import, applicability detector) - all offline.

### Replay regression checks

`hindsight replay --check` checks every trace in each supplied JSONL file. It exits
with status 1 on divergence or a failed re-execution. Add `--json` for per-run evidence,
including cache misses and the fields that differ at each step. To replay your own
workflow, pass `--runner your_package.workflow:replay_workflow` or call
`replay(recorded_run, runner=replay_workflow)` in Python. [Runner contract](docs/ADAPTERS.md#replay-your-own-workflow)

Add `--recorded-tools` when your workflow uses `@traced_tool` to capture tool calls.
Hindsight serves saved results and supported exceptions in model and tool order.
It stops at the first changed request. In a SQLite-backed workflow benchmark,
**300/300** runs replayed with the database unavailable. With it available, replay
caused **zero** writes across the same 300 runs. [Run the example](docs/ADAPTERS.md#replay-with-recorded-tools)

For the offline multi-tool workflow, `hindsight report --run …` includes the sequence
of attempted repairs and their outcomes. The iterative repair resolved **300/300**
two-detectable-fault runs across two seeds, up from **0/300** with a single patch.
All **500** runs involving corrupted source data stayed unresolved.
[Evaluation and reproduction](analysis/RESULTS.md#part-viii--trace-fidelity-and-iterative-repair)

---

## Headline results

Seeded-bug corpus of 300 labeled multi-agent failures, stratified 60/40
train/test (test = 120), `seed=0`. Reproduce with `hindsight eval`.

<p align="center">
  <img src="docs/assets/hindsight-results.svg" alt="Bar chart of agent-level attribution accuracy on 120 held-out failures: counterfactual oracle 1.000, learned GBM with all features 0.983, logistic regression 0.825, GBM with structural features only 0.508, blame-the-first-step 0.333, LLM judge and blame-the-last-step 0.167, random about 0.15" width="100%">
</p>

| Method | Agent acc | Step acc | Extra runs | Notes |
|---|---:|---:|---:|---|
| `heuristic_random` | ~0.15 | ~0.12 | 0 | lower bound |
| `heuristic_last` | 0.167 | 0.167 | 0 | "blame the last step" |
| `llm_judge_all_at_once` (offline mock) | 0.167 | 0.167 | 0 | recency-bias proxy¹ |
| `heuristic_first` | 0.333 | 0.333 | 0 | "blame the first step" |
| `learned_gbm` *(structural only)* | 0.508 | 0.508 | 0 | **ablation** |
| `learned_logreg` (all features) | 0.825 | 0.825 | 0 | deployable |
| **`learned_gbm`** (all features) | **0.983** | **0.983** | 0 | **deployable, 1 pass** |
| **`counterfactual`** | **1.000** | **1.000** | 4.4 | oracle / auto-labeler |

Three things to read off this table:

- **Counterfactual replay localizes every single-fault failure** (agent *and*
  step), at the cost of ~4.4 extra trajectory replays per run. It is a *causal*
  method - it intervenes on each step and observes the effect - which is why it
  succeeds where forward-only LLM judges fail. This is also a free **auto-labeler**
  (the same recipe AgenTracer uses to build training data).
- **The learned graph model recovers 98.3%** of that accuracy in a **single
  forward pass with no replay and no oracle** - it distills the expensive causal
  signal into a cheap, deployable predictor.
- **The ablation is the proof it's real signal, not leakage:** structural/positional
  features alone get 0.508; adding **graph-consistency features** (is this value an
  outlier among its siblings? does it match what it consumed? does it match an
  aggregation of its inputs?) jumps it to 0.983. Those features are computed purely
  from trace contents - exactly what a deployed attributor sees.

¹ With the default offline mock model there is no real reasoning, so the LLM-judge
baselines fall back to the documented recency bias of judges. Run for real with a
local open model (`python -m hindsight.training.eval_llm_judge`, no API cost on your
own GPUs): **real Qwen2.5-7B judge = 0.589 agent / 0.577 step in-distribution**
(near the original Who&When study's 0.535 result) and **0.406 on the unseen-agent split** - a
legitimate baseline, still far below the non-oracle consistency method (0.972 there).
See [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## How it works

<p align="center">
  <img src="docs/assets/hindsight-architecture.svg" alt="Architecture: a recorder turns any multi-agent app (LangGraph, OpenTelemetry, or custom) into a structured JSONL trace of Run and Events; the trace powers deterministic replay (determinism 1.000), an execution graph with structural and consistency features, and a counterfactual root-cause search; the counterfactual auto-labels training data for the learned attributor (GBM, logreg, GraphSAGE GNN, QLoRA-7B), and the fix loop patches the culprit step and verifies the fix by replay" width="100%">
</p>

- **Schema** (`hindsight.schema`) - `Run` / `Event` data model; the "decisive error
  step" is defined exactly as in Who&When: *the earliest mistake whose correction
  flips failure into success*.
- **Providers** (`hindsight.providers`) - `mock` (default, deterministic, free),
  `anthropic`, `openai`, `local` (vLLM/TGI on your own GPUs → still free).
- **Recorder / Replay** - non-invasive instrumentation; the response cache is the
  determinization layer that makes replay (and counterfactuals) possible.
- **Corpus** (`hindsight.corpus`) - a 5-agent demo app (planner → researcher →
  calculator → writer → critic), 6 programmed fault types, and a self-verifying
  generator (every clean run must pass, every faulty run must fail).
- **Attribution** (`hindsight.attribution`) - `heuristic`, `llm_judge`,
  `counterfactual`, `learned` (sklearn), `gnn` (torch_geometric).
- **Eval** (`hindsight.eval`) - stratified split, `accuracy@agent` / `accuracy@step`,
  overhead, ablations, and a loader for the real **Who&When** benchmark.
- **Dashboard** (`hindsight.dashboard`) - one self-contained HTML file: trace
  timeline, execution graph, and attribution verdict per run.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full design.

---

## Benchmarks & external validation

### Multi-tool benchmark (`tool_agent`) - the realistic world

A planner orchestrating **6 local tools** (retrieve/RAG, search, memory, calc, code,
file) with **10 in-trace-detectable fault families plus hard families** (`source_corrupt`,
`multi_fault`), enabling an **unseen-tool** split. Six attribution modes are kept clearly
separate - **A** learned, **B** consistency, **C** tool-verified (re-run the tool), **D**
local-LLM repair, **E** human-in-the-loop, **F** oracle (upper bound).

- **On in-trace-detectable faults** (incl. unseen tools): pure non-oracle detection
  (B∪C, no replay, no labels) reaches **1.000** vs the learned GBM at 0.44 (unseen tool)
  → 0.00 (held-out fault type), with verified-fix 1.000.
- **On the hard suite (the honest number):** hybrid aggregate **0.786** - because a
  corrupted *knowledge source* (`source_corrupt`) is **undetectable by every trace-based
  method, including the oracle counterfactual (all 0.00)**; only a data-oracle catches it.
  Multi-fault: detection finds both (top-3 recall 1.0) but a single verified fix can't
  repair a two-fault run (verified-flip 0.0). Mode D (local-LLM repair) is honestly weak:
  **0.13 → 0.63** after N-candidate replay-verification, still below deterministic modes.

Full per-fault-type breakdown + claim audit: [analysis/RESULTS.md](analysis/RESULTS.md)
(Parts II-III).

### Realistic case studies + framework integration

```bash
python examples/case_studies_demo.py   # 4 real workflows, full loop, artifacts -> samples/
python examples/langgraph_demo.py      # a real langgraph.StateGraph, end to end
```

- **Case-study suite** (`hindsight.casestudies`): RAG answer-grounding, test-driven code
  repair, config editing, writer/critic/reviser - each records a failing run, replays it,
  localizes the cause via that domain's **invariant**, proposes a fix, and **verifies it by
  replay**. Shows the approach generalizes across domains, not just one synthetic app.
- **Two integration paths:** (1) a polished **LangGraph** `StateGraph` demo; (2) a
  framework-agnostic **OpenTelemetry** import/export (`hindsight.otel.run_to_otel` /
  `otel_to_run`) - round-trip is attribution-preserving, so any OTel-instrumented agent can
  be debugged here. **Adapter API:** instrument your own agent with `GraphTrace`
  (`reason(...)` / `tool(...)`) or `adapters.generic.traced_tool` - see
  [docs/ADAPTERS.md](docs/ADAPTERS.md).
- **Honest hard limits** (RESULTS Part III-IV): a corrupted knowledge *source* defeats
  every trace-based method incl. the oracle (0.00); on a mixed run with one detectable +
  one undetectable fault, the system finds the detectable one but **misses the undetectable
  root** (top-3 recall 0.50, first-causal 0.00).

### External validation (public Who&When benchmark)

```bash
python analysis/whoandwhen_eval.py algorithm     # real public traces (HF Kevin355/Who_and_When)
python examples/otel_import_demo.py              # a non-LangGraph crew, analyzed via OTLP
```

Hindsight loads the **public Who&When** failure-attribution dataset
(`hindsight.eval.whoandwhen`) and runs the *fair* modes on it. Honest finding: on logged
NL conversations there is **no replayable tool or checkable invariant**, so consistency /
tool-verified / counterfactual **cannot run** - Hindsight reduces to the LLM-judge
baseline there (a local 7B judge gets 0.238 agent-acc, below "blame first step" 0.492).
The [full-corpus evaluation](analysis/RESULTS.md#public-attribution-calibration)
compares our local judges with newer published results. Hindsight's
distinctive value is real **where agents call deterministic tools or declare step
invariants**, and it degrades gracefully (to the standard baselines + its record/replay/
report infra) on arbitrary traces. Full analysis: [analysis/RESULTS.md](analysis/RESULTS.md)
(Part V).

### Benchmark leaderboard (internal + public)

Best non-oracle method per benchmark. "Distinctive modes" = consistency / tool-verified /
counterfactual / verified-fix (need replayable tools or checkable invariants).

| benchmark | n | agent acc | step acc | top-3 agent | distinctive modes |
|---|--:|--:|--:|--:|:--:|
| internal toolbench (in-trace faults) | 800 | **1.000** | 1.000 | 1.000 | ✅ supported |
| internal hard suite (incl. source/multi) | 700 | 0.786 | - | - | ✅ (0.00 on source faults) |
| realistic case studies | 4 | 4/4 localized + verified | - | - | ✅ supported |
| **Who&When / algorithm** (public) | 126 | 0.492ʰ / 0.480ᵍ / 0.238ʲ | 0.30ᵍ | 1.00ᵍ | ❌ N/A (logged NL) |
| **Who&When / handcrafted** (public) | 58 | 0.522ᵍ | 0.087 | 0.78ᵍ | ❌ N/A |
| **TraceElephant / swe-agent** (public) | 44 | 0.795ʰ / 0.611ᵍ | 0.11 | 1.00ᵍ | ✅ full Docker run¹ |
| **TraceElephant / all** (public) | 220 | 0.557ᵍ | 0.08 | 0.98ᵍ | ⚠️ only SWE-agent replayable¹ |

ʰ heuristic-first · ᵍ learned GBM (60/40) · ʲ real local 7B LLM-judge.
Top-3 agent is near-trivial when traces have three or fewer agents.
¹ SWE-bench has a test-suite invariant + reproducible repo. The
raw-action harness emits 44 SWE-bench prediction records (40 non-empty patches). The official
Docker evaluator submitted all 44, completed the 40 non-empty patches, counted 4 empty
patches, and reported **0 resolved / 40 unresolved / 0 errors** in
`reports/swebench_full_44/tracereplay.tracereplay_full_44.json`. The forensic audit in
`reports/swebench_forensics/SWE_BENCH_FORENSICS.md` shows this is not a patch-format/apply
bug: the replay patches are failed SWE-agent edits, not generated repairs. Reproduce:
`python analysis/external_eval.py` and `python analysis/swebench_forensics.py`.
Follow-up repair synthesis is intentionally separate from that replay baseline:
`analysis/swebench_synthesized_repairs.py` builds 7 selected repo-context repairs from
failing tests and source inspection. Those patches are 7/7 valid/apply-clean, and the
official SWE-bench run completed 5 before the long-tail batch was stopped; all 5 completed
cases resolved. See
`reports/swebench_forensics/synthesized_repair_loop/SYNTHESIZED_REPAIR_RESULTS.md`.

### Reproducible-replay test (TraceElephant / SWE-bench) - the sharpest result

`python analysis/traceelephant_replay.py` audits all 220 TraceElephant traces and runs the
non-Docker modes. The finding that motivates the whole approach: on the 44 SWE-agent
traces, **trace-only attribution scores 0.000** with an error-evidence detector (the
mistakes are *semantically wrong but syntactically successful* edits - invisible without
re-running the tests), and step accuracy ~0 for every trace-only method. The
tool-verified/counterfactual modes are the ones that *can* catch these; they're applicable
to the 44 SWE-agent traces. The Docker harness (`hindsight.eval.swebench_harness`) now
reconstructs raw editor actions into real SWE-bench patches and completed the full official
Docker evaluation over those predictions: **0/40 non-empty patches resolved, 4 empty patches,
0 harness errors**. A deterministic Sphinx gold patch resolves through the same wrapper, so
the official path is trusted; Hindsight should be described here as a debugger/replay
evaluator, not as a SWE-bench repair agent.
The repair blocker is now isolated more sharply: selected synthesized repairs generated from
repo context and failing tests resolve officially (**5/5 completed selected cases**, with 2
additional apply-clean cases not completed before the interrupted long-tail run). This is a
repair-loop proof point, not a full 44-task automated repair claim.
Full write-up: [PAPER.md](PAPER.md) and [analysis/RESULTS.md](analysis/RESULTS.md) Part VII.

### SWE-bench repair: oracle ceiling + a measured repair baseline

Beyond replaying SWE-agent's own (failed) edits, Hindsight ships a general repair-agent
entrypoint - `python -m hindsight.eval.swebench_repair_agent` - that turns the issue text,
Hindsight's forensic localization, the official failing-test output, and bounded repository
context into a prompt for a code model, validates the returned unified diff, and writes
SWE-bench predictions. A companion tool (`hindsight.eval.swebench_gold_ceiling`) first
measures how many targets are *winnable offline* by running each instance's **gold** patch
through the official Docker evaluator - the honest denominator for any repair model.

Measured on the 40 non-empty forensic targets via the official harness (reproducible end to
end on Apple silicon - QEMU x86_64 Docker - with [scripts/resolve_swebench.sh](scripts/resolve_swebench.sh)):

| Measurement | Result |
|---|---:|
| **Oracle ceiling** - gold patch resolves offline | **39 / 40** |
| 14B repair baseline (Qwen2.5-Coder-14B 4-bit, best-of-5) - patches generated | 32 / 39 |
| &nbsp;&nbsp;… apply cleanly (`git apply`) | 29 / 32 |
| &nbsp;&nbsp;… resolve `FAIL_TO_PASS` | **0 / 32** |

The **oracle ceiling validates the whole pipeline** (localization → harness → eval): 39 of 40
targets are solvable offline - only `psf__requests-1724` needs network its sealed sandbox
lacks. The local 14B repair baseline is deliberately reported as-is: it generates apply-clean,
right-*file* patches that **do not fix the bug** (the "right file, wrong fix" pattern, now
confirmed at model scale rather than as a localization gap). Full write-up:
[reports/swebench_forensics/REPAIR_CEILING_RESULTS.md](reports/swebench_forensics/REPAIR_CEILING_RESULTS.md).

To protect laptop memory the agent refuses CPU-only repair-model commands by default;
configure an Apple-accelerator (MLX) backend and target the winnable subset:

```bash
export HINDSIGHT_REPAIR_MLX_MODEL=mlx-community/Qwen2.5-Coder-14B-Instruct-4bit
python -m hindsight.eval.swebench_repair_agent \
  --instance-ids-file reports/swebench_forensics/gold_ceiling/resolvable_ids.txt \
  --num-samples 5 --temperature 0.6 --apply-check
```

Use `--allow-cpu-model` only when CPU execution and memory pressure are explicitly acceptable.
Official Docker evaluation remains a separate step (`scripts/resolve_swebench.sh eval`).

---

## Scaling up (GPU tier) - trained & measured

The core is CPU-only and free. The GPU tier was **actually trained and evaluated**
on a multi-RTX-3090 box (corpus scaled to **5,000** labeled failures, stratified
60/40, **2,000-case held-out test**, `seed=0`):

| Method | Agent acc | Step acc | Notes |
|---|---:|---:|---|
| `heuristic_last` / `llm_judge` (mock) | 0.167 | 0.167 | recency-bias baselines |
| `heuristic_first` | 0.334 | 0.334 | "blame the first step" |
| `learned_gbm` *(structural only)* | 0.505 | 0.505 | **ablation** |
| **`gnn`** (GraphSAGE over execution graph) | 0.842 | 0.842 | GPU; message-passing baseline |
| `learned_logreg` (all features) | 0.914 | 0.914 | deployable |
| **`learned_gbm`** (all features) | **0.992** | **0.992** | deployable, CPU, 1 pass |
| **`lm_tracer`** (QLoRA Qwen2.5-7B) | **0.998** | **0.998** | **GPU; open AgenTracer analogue** |
| **`counterfactual`** | **1.000** | **1.000** | oracle / auto-labeler (~4.4 replays) |

The **fine-tuned 7B LM tracer matches the counterfactual oracle to within 0.2pt in a
single forward pass with no replay** - the strongest deployable attributor, and an
open, reproducible analogue of AgenTracer-8B. The GraphSAGE GNN (0.842) is an honest
message-passing baseline that *underperforms* the tabular GBM, because mean
aggregation over-smooths the per-node consistency signal the GBM reads directly.

```bash
pip install -e ".[gnn,train]"      # torch_geometric + transformers/peft/bitsandbytes

# 1) scale the corpus (CPU, ~1.6k cases/s) and train the GraphSAGE attributor
hindsight corpus --n 5000 --seed 0 --out data/corpus/corpus_5k.jsonl
python -m hindsight.training.train_gnn --corpus data/corpus/corpus_5k.jsonl \
    --epochs 120 --hidden 96 --out data/results/gnn

# 2) QLoRA fine-tune the LM tracer, then score it on the same held-out split
python -m hindsight.training.build_tracer_data --corpus data/corpus/corpus_5k.jsonl
export CUDA_VISIBLE_DEVICES=GPU-<free-uuid>          # pin a FREE gpu by UUID
python -m hindsight.training.train_tracer --data data/corpus/tracer_train.jsonl \
    --base Qwen/Qwen2.5-7B-Instruct --out data/results/tracer
python -m hindsight.training.eval_tracer --corpus data/corpus/corpus_5k.jsonl \
    --adapter data/results/tracer --base Qwen/Qwen2.5-7B-Instruct
```

**Multi-GPU note (honest):** a 3-GPU DDP recipe ships in
[configs/accelerate_3x3090.yaml](configs/accelerate_3x3090.yaml) and the trainer
supports it (`device_map={"":local_rank}`, with UUID masking so another user's busy
GPU is never touched). The 7B fits in 4-bit on **one** 3090, so single-GPU training
is the default and needs no NCCL - which also sidesteps boxes where a faulty GPU
breaks NVML and therefore NCCL's device enumeration. Serve the adapter with
`vllm ... --tensor-parallel-size N` and point `provider=local` at it for zero-cost
inference. See [docs/ROADMAP.md](docs/ROADMAP.md).

### Does it generalize? (distribution-shift study)

A random split lets a learned model memorize per-fault-type patterns, so we also test
under **fault-type holdout** - train on some fault types, evaluate on *unseen* ones.
The `counterfactual` method trains nothing, so it's the control: it stays **1.000 on
every split**, proving each held-out test is solvable and any learned drop is a real
generalization gap.

<p align="center">
  <img src="docs/assets/hindsight-shift-study.svg" alt="Grouped bar chart: in-distribution, learned GBM 0.992, LM tracer 0.998, consistency 0.983, oracle 1.000; on unseen culprit agents the GBM collapses to 0.000 and the 7B tracer to 0.274 while training-free consistency stays at 0.972 and the oracle at 1.000" width="100%">
</p>

| Held-out at test time | CF (oracle) | **consistency (non-oracle)** | lm_tracer (7B) | learned_gbm |
|---|--:|--:|--:|--:|
| - (random, in-distribution) | 1.000 | 0.983 | 0.998 | 0.992 |
| new mechanism, **seen** culprit agent | 1.000 | **1.000** | 0.995 | 0.634 |
| **unseen** culprit agents (writer+critic) | 1.000 | **0.972** | 0.274 | 0.000 |
| **unseen** agent, needs external truth (researcher) | 1.000 | 1.000* | 0.024 | 0.000 |

\* via a source-outlier heuristic; the *strict* consistency variant is the clean story  -
**1.000 on every fault with an in-trace contradiction (5/6) and a principled 0.000 on the
one fabricated-source fault** no forward method can catch.

The story is *much stronger* than the saturated number. **(1)** Learned attribution
(GBM, and a QLoRA 7B tracer) saturates in-distribution but **collapses under
distribution shift** - GBM → 0.000 on novel failure modes, the 7B tracer → 0.274 on
unseen agents (and a *newer* Qwen3-8B did *worse*, 0.000 - the gap is not a model-size
problem). **(2)** The **training-free non-oracle consistency-counterfactual stays
0.97-1.0 under the same shift, at zero replay cost**, because it re-derives each step
from its inputs instead of memorizing fault types. **(3)** The oracle counterfactual
(1.000 everywhere) is the upper bound and the auto-labeler. So: learned methods are a
fast in-distribution predictor; the **non-oracle consistency method is the robust,
practical debugger**; and the only faults it misses are the ones with no in-trace signal,
exactly where you need the oracle. Other shifts (task-family/op, unseen entities, and
injected irrelevant successful steps) do **not** degrade it. Full study + confusion
matrices: [analysis/RESULTS.md](analysis/RESULTS.md).

---

## Relationship to the literature

Hindsight merges two ideas into one tool and grounds them in the 2025-2026
failure-attribution literature:

- **Who&When** (Zhang et al., ICML 2025 Spotlight) - defines automated failure
  attribution and the decisive-step metric; best method ~53.5% / 14.2%.
- **AgenTracer** (2025) - auto-labels failures via *counterfactual replay + fault
  injection*; Hindsight implements this as an open, deterministic, free pipeline.
- **Seeing the Whole Elephant / TraceElephant** (2026) - argues attribution needs
  the *complete execution narrative*; Hindsight's recorder captures inputs +
  context by design, not just outputs.

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for citations and how to run on the
real Who&When data.

## Scientific honesty

The headline corpus is **synthetic and controlled** so labels are exact and the
pipeline is free and reproducible. The counterfactual attributor's perfect score
is *expected* - it has an oracle (the clean re-execution) and is best understood as
the auto-labeler / upper bound. The interesting result is the **learned model
approaching it without replay or oracle** on a held-out split. Real benchmarks like
Who&When are harder; the same attributors run on them via `hindsight.eval.load_whoandwhen`.

Three caveats we checked and report openly (see [analysis/](analysis/)):

- **`agent` and `step` accuracy are nearly identical because of corpus structure, not
  metric coupling.** They're computed independently (the random baseline gives agent
  0.196 ≠ step 0.138), but 5 of 6 fault types have a culprit agent that acts exactly
  once, so naming the agent forces naming the step. The step metric only adds signal for
  the multi-step `researcher` faults.
- **No label leakage:** the `fault_type` string is in 0/5,000 trace prompts.
- **The in-distribution numbers are optimistic.** Under fault-type holdout the learned
  models degrade or collapse; we report this distribution-shift study above rather than
  only the saturated random-split number.

---

## Repository map

```
src/hindsight/        core library
├── schema.py         Run / Event trace model (OTel-inspired)
├── recorder/         non-invasive instrumentation
├── replay/           response-cache determinization + replay engine
├── attribution/      heuristic · llm_judge · counterfactual · learned · gnn
├── graph/            execution graph + structural/consistency features
├── eval/             harness, metrics, Who&When / TraceElephant / SWE-bench loaders
├── training/         GraphSAGE GNN + QLoRA LM-tracer training & eval
├── providers/        mock (default) · anthropic · openai · local
├── adapters/         GraphTrace / traced_tool + LangGraph, OTel bridges
├── casestudies.py    RAG · code-repair · config · writer-critic suites
└── dashboard/, viewer.py   self-contained HTML reports
examples/             quickstart · langgraph · nonoracle debug · case studies · OTel import
analysis/             RESULTS.md + every eval/audit script (reproduce all claims)
reports/              frozen artifacts: SWE-bench official runs, forensics, repair loops
docs/                 architecture · schema · adapters · benchmarks · roadmap
tests/                15 CI suites; CI also runs the full offline smoke pipeline
```

## Documentation

| Document | What's inside |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | full system design |
| [docs/SCHEMA.md](docs/SCHEMA.md) | the `Run` / `Event` trace format |
| [docs/ADAPTERS.md](docs/ADAPTERS.md) | instrumenting your own agent (`GraphTrace`, `traced_tool`, OTel) |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | citations + running the public benchmarks |
| [docs/ROADMAP.md](docs/ROADMAP.md) | what's next |
| [analysis/RESULTS.md](analysis/RESULTS.md) | Parts I-VII: every number in this README, with confusion matrices |
| [PAPER.md](PAPER.md) | the write-up |

## Contributing & development

```bash
pip install -e ".[dev]"
ruff check src/ tests/    # lint
pytest -q                 # 15 test suites, CPU-only
```

CI runs lint + tests on Python 3.9-3.11, then the offline smoke pipeline
(`hindsight demo` + `hindsight eval --n 120`) - so every claim in the quickstart is
exercised on every push. Issues and PRs are welcome, especially new framework
adapters ([docs/ADAPTERS.md](docs/ADAPTERS.md)) and additional public-benchmark
loaders.

## Citation

If you use Hindsight in your research, please cite:

```bibtex
@software{hasnain_hindsight_2026,
  author = {Hasnain, Hassan},
  title  = {Hindsight: record, replay, and automatically attribute
            failures in multi-agent LLM systems},
  year   = {2026},
  url    = {https://github.com/HassanHassnain/hindsight-agents}
}
```

## License

MIT - see [LICENSE](LICENSE).
