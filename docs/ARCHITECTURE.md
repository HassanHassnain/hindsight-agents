# Architecture

Hindsight is organized as a pipeline: **record → replay → graph/features →
attribute → evaluate**, with a provider abstraction underneath and a dashboard on
top. The core is dependency-light (numpy, networkx, scikit-learn) and CPU-only;
GPU pieces are isolated behind optional extras.

## Data model (`hindsight/schema.py`)

A `Run` is one end-to-end execution of a (multi-)agent system on one task. It holds
an ordered list of `Event`s (OpenTelemetry-style spans). Each `Event` records its
type (`llm_call`, `tool_call`, `agent_step`, `message`, …), the responsible
`agent`, `inputs`/`output`, a `cache_key`, and `consumes` (ids of upstream events
it depends on — the data-flow edges). Labeled failures carry a `GroundTruth`:
`culprit_agent` + `decisive_event_id`/`decisive_step_index` + `fault_type`.

The **decisive error step** is defined exactly as in Who&When — *the earliest
mistake whose correction would change failure into success* — which is precisely
what the counterfactual search computes.

## Providers (`hindsight/providers/`)

One interface, four backends:

- `mock` — deterministic, offline, free. Optionally driven by a *policy* so agent
  reasoning is a pure function of the prompt/role. This is the determinization
  substrate and the default everywhere.
- `anthropic`, `openai` — real APIs (lazy-imported).
- `local` — OpenAI-compatible client for vLLM/TGI on your own GPUs → real model,
  zero API cost.

`compute_cache_key(...)` produces a stable key from the semantic request
(model, prompt, system, temperature, seed, stop, *semantic* tags). Volatile
bookkeeping (e.g. `consumes`, which holds per-run event ids) is deliberately
excluded so replay reproduces identical keys.

## Recorder & replay (`hindsight/recorder/`, `hindsight/replay/`)

`Recorder.wrap(provider)` returns a `RecordingProvider` that logs every completion;
`recorder.tool/step/message/log_llm` capture the rest. Instrumentation is
non-invasive — agent authors write normal code and use the wrapped provider.

Replay re-executes the built-in app or calls a user-supplied runner with a
`CachedProvider`. The cache serves recorded responses for each request in occurrence
order and accepts older traces that only carry a provider cache key. A caller can
supply a fallback provider when exploring a changed branch. Cache misses still fail
strict replay checks.

`ReplayResult.determinism` measures model output agreement. A strict pass also
requires cache hits for every request, matching terminal and expected outputs,
and matching ordered events with their inputs, outputs, errors, and data-flow
links. Timestamp and generated ID changes are ignored. Tools execute in the
runner's environment, so a change in tool behavior appears as replay drift.

Recorded-tool mode adds one ordered cursor over model and tool calls. The model
cache must produce the next recorded model response. Each decorated tool must
match the next recorded tool's identity and arguments before it can receive its
saved result or exception. The check fails if any call is missing, extra, or
incompatible, including errors swallowed by the workflow. [Integration contract](ADAPTERS.md#replay-with-recorded-tools)

## Corpus (`hindsight/corpus/`)

- `agents.py` — a 5-agent demo app (`planner → researcher → calculator → writer →
  critic`) solving a deterministic quantitative-research task. Agent reasoning is a
  deterministic policy on the mock LLM; the same prompts drive a real model.
- `bugs.py` — six fault types, each implicating one agent. A `Fault` corrupts one
  logical `call_id` and honours a `suppressed` set; suppressing a fault at its
  target restores the oracle-correct decision (the counterfactual).
- `generate.py` — a **self-verifying** generator: it asserts the clean run succeeds
  and the faulty run fails before emitting a case, so every label is correct.

## Graph & features (`hindsight/graph/`)

`build_graph(run)` builds a `networkx.DiGraph` (call-hierarchy + data-flow edges).
`featurize_run(run)` produces, per candidate event, two families of *inference-time
observable* features:

- **structural / positional**: agent, role, type, position, graph degree, downstream
  count, output length, token counts.
- **graph-consistency**: sibling-outlier z-score (a hallucinated value among peer
  lookups), `copy_break` (a value that should have matched something it consumed),
  `agg_break` (a value that should have matched an aggregation of its inputs).

The ablation (structural-only 0.508 → full 0.983) shows the consistency family
carries the causal signal.

## Attribution (`hindsight/attribution/`)

All share `Attributor.attribute(run) -> Attribution`:

- `heuristic` — last / first / longest-output / random.
- `llm_judge` — faithful All-at-Once / Step-by-Step / Binary-Search prompting;
  real with a configured model, recency-bias fallback offline.
- `counterfactual` — the novel method. For each candidate step in order, re-execute
  with that step reverted to oracle-correct behavior; the earliest one whose
  correction flips the outcome is the decisive step. Causal, exact, costs ~N extra
  replays.
- `learned` — `DictVectorizer` + LogisticRegression/GradientBoosting over the
  feature dicts; one forward pass, no replay. Supports feature-set ablation.
- `gnn` — GraphSAGE node-classifier over the execution graph (GPU tier, optional).

## Evaluation (`hindsight/eval/`)

Stratified train/test split by fault type; learnable attributors fit on train,
everyone is scored on the held-out test set. Metrics: `accuracy@agent`,
`accuracy@step`, average overhead (ms) and extra replays, plus per-fault-type
breakdowns. `benchmarks.load_whoandwhen` maps the real Who&When logs into `Run`s so
the same attributors run on published data.

## Extending

- **New agent app**: add a function to `corpus.agents.APPS` and (optionally) fault
  types in `corpus.bugs`. Everything downstream (replay, counterfactual, eval,
  dashboard) works unchanged.
- **New attributor**: subclass `Attributor`, register in `attribution.get_attributor`.
- **New framework**: add an adapter under `hindsight/adapters/` (see the LangGraph
  callback handler) — the recorder schema is the only contract.
