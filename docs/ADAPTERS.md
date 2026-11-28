# Instrumenting your own agent

Hindsight debugs any agent that produces a `Run` (the OTel-style trace schema). There
are four ways to get one — pick the lightest that fits.

## 1. LangGraph (polished demo)
See [examples/langgraph_demo.py](../examples/langgraph_demo.py). Use `GraphTrace` inside
your nodes:

```python
from hindsight.adapters.langgraph import GraphTrace
tr = GraphTrace(task, app="my_graph", params={"doc_store": kb})   # params power tool-verify
pid = tr.reason("planner", "plan", "plan:0", {"steps": [...]})            # an LLM/reasoning step
tid = tr.tool("calculator", "calc", "calc:0", {"op": "sum", "values": v}, result, consumes=[pid])
run = tr.finish(outcome, final_output={...}, expected_output={...})
```
`reason(agent, role, call_id, output_obj, consumes)` records an LLM step; `tool(agent,
name, call_id, args, result, consumes)` records a tool call. Stable `call_id`s + `consumes`
are what make replay, counterfactual fix-injection, and attribution work.

## 2. OpenTelemetry import/export (framework-agnostic)
If your stack already emits OTel spans (LangSmith / Phoenix / Arize / an OTel collector),
convert without a bespoke adapter:

```python
from hindsight.otel import otel_to_run, run_to_otel
run = otel_to_run(otlp_json)        # spans -> Run  (then attribute / report / view)
otlp_json = run_to_otel(run)        # Run  -> spans (export your Hindsight runs)
```
One span per event; round-trip is attribution-preserving.

## 3. LangChain callbacks (zero-touch)
```python
from hindsight import Recorder
from hindsight.adapters.langgraph import HindsightCallbackHandler
rec = Recorder(task="...", app="my_app")
graph.invoke(inputs, config={"callbacks": [HindsightCallbackHandler(rec)]})
run = rec.finish(outcome=..., final_output=result)
```

## 4. Hand-written agents
```python
from hindsight import Recorder
from hindsight.adapters.generic import traced_tool
rec = Recorder(task="...", app="my_app")
@traced_tool(rec, agent="searcher", name="web_search")
def web_search(q): ...
```

## Defining attribution invariants (the non-oracle part)
Non-oracle attribution needs to know what each step's output *should* follow from. For the
built-in apps this is in `hindsight/toolbench/attribution.py` and `hindsight/casestudies.py`
(`invariants(run) -> [Violation(call_id, agent, step_index, event_id, reason, fix)]`). To
support a new app, write a checker that returns the earliest step whose output doesn't
follow from its inputs/spec/tests, plus a re-derived `fix`. Hindsight supplies the rest:
deterministic replay, counterfactual fix-injection (`verify_fix`), reports, and the viewer.
If you have no invariant for a step, that step is simply not localizable by the non-oracle
method (and, if it's an input/source fault, by *any* trace-based method) — which the
results report honestly.

## Replay your own workflow

Wrap the workflow's provider with `Recorder.wrap` when recording and replaying. Keep
the inputs needed to execute the same task in the saved run. The runner receives the
recorded run and a provider that supplies the recorded completions.

```python
from hindsight import replay


def replay_workflow(recorded, provider):
    # execute() creates its own Recorder, wraps provider, and returns a Run.
    return execute(recorded.metadata["params"], provider=provider)


result = replay(recorded_run, runner=replay_workflow)
assert result.is_deterministic, result.summary()
```

For CI, make the runner importable in the test environment and use
`hindsight replay --run acceptance.jsonl --runner your_package.workflow:replay_workflow --check`.
Saved traces carry request and response evidence. The workflow code and tool dependencies
come from the current test environment. Use sandboxed fixtures for tools that make network
requests or write to external systems. Concurrent workflows need stable recording and
replay event order for an exact comparison.

### Replay with recorded tools

`@traced_tool(recorder)` records arguments, returned values, and supported exceptions.
Use `replay(run, runner=runner, recorded_tools=True)` or `--recorded-tools` to consume
those records without invoking the decorated tool bodies. The replay check verifies
the ordered model and tool requests. It reports the first missing or changed request
and the corresponding recorded step when one exists.

```bash
python -m examples.ledger_replay /tmp/ledger.jsonl
python -m hindsight.cli replay --run /tmp/ledger.jsonl --check --recorded-tools \
  --runner examples.ledger_replay:replay_workflow
```

The recorder accepts synchronous tools and awaited async tools with JSON-native
arguments and results. Use one active tool call at a time per recorder. For worker
threads, create the decorated tools inside the replay runner before handing them
to the workers. The mode rejects logging-only tool spans, unsupported exception
types, and tools that mutate caller inputs or record nested events.

Keep external actions inside traced tool bodies. Code outside those boundaries,
including the runner's module import, executes normally. Keep replay
fixtures private when their prompts, arguments, or outputs contain sensitive data.
Use standard replay to check current tool implementations in a test environment.
Use recorded-tool replay to check workflow decisions against captured evidence.
