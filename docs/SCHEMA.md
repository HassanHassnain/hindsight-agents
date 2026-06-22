# Trace schema (what a `Run` is)

Hindsight's data model (`hindsight.schema`) is OpenTelemetry-inspired. Everything —
attribution, replay, reports, the viewer, the OTel/LangGraph/CrewAI adapters — operates on
a `Run`.

## `Run`
| field | meaning |
|---|---|
| `run_id` | unique id |
| `task` | the user task / question |
| `agents` | list of agent names that appear |
| `events` | ordered list of `Event` |
| `outcome` | `success` / `failure` / `error` / `unknown` |
| `final_output` / `expected_output` | the produced vs. correct result |
| `ground_truth` | (eval only) `culprit_agent`, `decisive_event_id`, `decisive_step_index`, `fault_type` |
| `metadata` | `app` (enables programmatic replay), `params` (env/tools), `tools_used`, … |

## `Event` (one step)
| field | meaning |
|---|---|
| `id` | unique; referenced by `consumes` and by attribution |
| `step_index` | 0-based position |
| `type` | `llm_call` / `tool_call` / `agent_step` / `final` |
| `agent` | who produced it (culprit-agent labels refer to this) |
| `name` | role / tool name (used by invariant checkers) |
| `inputs` | prompt / tool args (`inputs["args"]` for tools) |
| `output` | completion / tool result (number, dict, or text) |
| `consumes` | ids of upstream events this one used → the data-flow graph |
| `metadata` | `call_id` (stable id for replay/override), tokens, model, … |

## Attribution output (`Attribution`)
`run_id`, `method`, `predicted_agent`, `predicted_event_id`, `predicted_step_index`,
`agent_scores`, `overhead_s`, `extra_runs` (replay probes).

## Failure report (`hindsight.report.failure_report`)
JSON/Markdown with: replay determinism, root cause (culprit/step/reason), suggested fix,
`fix_flips_outcome`, the trace timeline, and (eval) the ground-truth verdict.

## Getting a `Run`
Build one via the recorder/adapters (`docs/ADAPTERS.md`), import OTel spans
(`hindsight.otel.otel_to_run`), or load a public benchmark
(`hindsight.eval.whoandwhen.load_whoandwhen`, `hindsight.eval.traceelephant.load_traceelephant`).
