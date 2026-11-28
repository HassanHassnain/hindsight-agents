# Hindsight — evaluation & credibility study

Combined N3 (time-travel debugger) + N8 (failure attribution). Corpus: 5,000
self-verified seeded-bug multi-agent failures (`corpus_5k.jsonl`, seed 0), 6 fault
types balanced (~833 each). All numbers reproducible via the scripts in `analysis/`
and the `hindsight` CLI. Metrics follow Who&When: **agent-level** and **step-level**
accuracy. `replay determinism = 1.000` on every recorded run (100% — the response
cache is the determinization layer).

## 1. In-distribution (random stratified 60/40 split, 2,000-case test)

| Method | Agent | Step | Replays/run | Notes |
|---|---:|---:|---:|---|
| `counterfactual` (oracle) | 1.000 | 1.000 | 4.4 | upper bound / auto-labeler |
| `lm_tracer` (QLoRA Qwen2.5-7B) | 0.998 | 0.998 | 0 | learned, 1 fwd pass |
| `learned_gbm` (all features) | 0.992 | 0.992 | 0 | learned, tabular |
| **`consistency`** (non-oracle) | **0.983** | **0.983** | **0** | training-free |
| `learned_logreg` | 0.914 | 0.914 | 0 | learned |
| `gnn` (GraphSAGE) | 0.842 | 0.842 | 0 | learned |
| `consistency_strict` (non-oracle) | 0.833 | 0.833 | 0 | no source-outlier heuristic |
| `llm_judge_local` (real Qwen2.5-7B, all-at-once) | 0.589 | 0.577 | 0 | real LLM-as-judge |
| `learned_gbm` *(structural only)* | 0.505 | 0.505 | 0 | **ablation** |
| `heuristic_first` | 0.334 | 0.334 | 0 | baseline |
| `heuristic_random` | 0.189 | 0.133 | 0 | lower bound |
| `llm_judge` (offline mock) / `heuristic_last` | 0.167 | 0.167 | 0 | recency-bias proxy |

In-distribution, **every serious method saturates** (learned 0.91–0.99, consistency
0.98, oracle 1.0). The real LLM-judge (0.589) tracks the published Who&When ceiling
(~0.535 agent). This is the "easy" regime; the interesting question is distribution shift.

## 2. Credibility audit
- **Metrics are independent**: `heuristic_random` gives agent 0.189 ≠ step 0.133 (125
  "right agent / wrong step" cases on the split). `agent ≈ step` for strong methods is a
  *corpus-structure* artifact — 5/6 fault types have a culprit agent that acts exactly
  once, so naming the agent forces naming the step (only the multi-step `researcher`
  decouples them; see RH below).
- **No label leakage**: the `fault_type` string is in 0/5,000 trace prompts.

## 3. Distribution-shift study (the headline)

Fault-type holdout: train on some fault types, test on **unseen** ones. `counterfactual`
trains nothing → it's the control (1.000 everywhere proves each test is solvable).

| Held-out at test | CF (oracle) | **consistency** | **strict** | lm_tracer 7B | Qwen3-8B | judge (real) | GBM |
|---|--:|--:|--:|--:|--:|--:|--:|
| — (random) | 1.000 | 0.983 | 0.833 | 0.998 | — | 0.589 | 0.992 |
| `planner_wrong_op` (seen agent) | 1.000 | 1.000 | 1.000 | 0.995 | — | — | 0.634 |
| `planner_drop_step` | 1.000 | 1.000 | 1.000 | — | — | — | 0.904 |
| `calculator_error` | 1.000 | 0.966 | 1.000 | — | — | — | 0.000 |
| **`writer`+`critic`** (unseen agents) | 1.000 | **0.972** | **1.000** | 0.274 | 0.000 | 0.406 | **0.000** |
| `researcher_hallucination` | 1.000 | 1.000¹ | 0.000 | 0.024 | — | — | 0.000 |
| task-family `op=min` | 1.000 | 0.978 | 1.000 | — | — | — | 1.000 |
| scenario (unseen entities E00–E09) | 1.000 | 0.987 | 0.833 | — | — | — | 0.992 |

¹ via a source-outlier heuristic; `strict` is 0.000 (principled — see §6).

**Findings.**
1. **Learned attribution collapses under shift.** The GBM → 0.000 on novel failure
   mechanisms (researcher, calculator) and on unseen culprit agents (writer+critic). A
   QLoRA 7B tracer is better (0.274 on unseen agents via pretrained semantics — it names
   `writer`/`critic` though it only saw them in traces, never as labels) but still weak;
   a **newer Qwen3-8B does *worse* (0.000)** — sharper instruction-fit collapses it to the
   dominant training label. So the gap is not a model-size problem.
2. **The real LLM-judge generalizes a bit better than the fine-tuned tracer** OOD
   (0.406 vs 0.274) precisely because it *didn't* train on the fault distribution — but
   it's still mediocre and far below the non-oracle method.
3. **The training-free non-oracle consistency-counterfactual stays 0.97–1.0 under the
   same shift, at zero replay cost**, because it re-derives each step from its inputs
   rather than memorizing fault types. `strict` consistency is the cleanest statement:
   **1.000 on every fault with an in-trace contradiction (5/6) and 0.000 on the one
   fabricated-source fault** no forward method can catch.
4. **Only fault-type/agent shift is hard.** Task-family (op), unseen-entity scenario, and
   injected noise (below) do not degrade any method.

## 4. Non-oracle debugging workflow
`consistency` / `nonoracle_cf` localize the culprit **and** emit a re-derived
**suggested fix**, which `verify_fix` confirms by replaying it (the outcome flips to
success). This is the practical loop: *fail → deterministic replay → root cause →
suggested fix → verified fix → JSON/Markdown failure report* (`hindsight demo`,
`hindsight report --run R.jsonl`, `examples/nonoracle_debug.py`).

## 5. Robustness to noisy traces
Injecting k irrelevant **successful** steps into each test trace (`inject_distractors`):

| k distractors | consistency | consistency_strict | learned_gbm |
|---:|--:|--:|--:|
| 0 | 0.983 | 0.833 | 0.992 |
| 3 | 0.983 | 0.833 | 0.992 |
| 6 | 0.983 | 0.833 | 0.992 |

All methods are unaffected — irrelevant successful steps do not create false positives.

## 6. Limitations (stated plainly)
- **`researcher_hallucination` is undetectable by any forward/non-oracle method**: a
  fabricated *source* value has no in-trace contradiction. Only the oracle (clean
  re-execution) or an external knowledge base can catch it. The outlier heuristic recovers
  it *only* under the assumption that magnitudes are homogeneous.
- **The `consistency` checker encodes the demo app's invariants** (an output should follow
  from its inputs / the task). It is the non-oracle analogue of a contract/assertion; for a
  new app you provide its invariants (or use the generic numeric copy/aggregation rule).
- **Synthetic corpus** with exact labels — chosen for a free, reproducible pipeline; the
  same attributors run on real Who&When via `hindsight.eval.load_whoandwhen`.
- **Single-GPU training** on this box (its NVML is broken, so NCCL multi-GPU init fails);
  a 7B fits in 4-bit on one 3090, so this is not limiting.

## 7. Overhead & cost
Replay determinism 1.000. Per-run attribution overhead: `consistency` ~0.1 ms and **0
replays**; `counterfactual` ~1.3 ms + **4.4 replays**; `lm_tracer` ~230 ms (7B gen);
`llm_judge_local` ~180 ms. The non-oracle method is both the most robust under shift and
the cheapest.

---

# Part II — Hindsight v1.0: multi-tool, multi-agent benchmark

The single-tool world above can't test an **unseen-tool** split or **tool-verified**
repair. The `tool_agent` benchmark (`toolbench_800.jsonl`, 800 runs, ~11 steps each) has
a planner orchestrating six local tools — **retrieve** (RAG over a doc store), **search**
(mock web), **memory** (KV), **calc**, **code** (python exec), **file** (r/w) — and **10
fault families** spanning tool corruption (stale retrieval, wrong search, bad calc/code,
corrupt file/memory) and agent reasoning (wrong op, dropped step, malformed args, bad
synthesis). Each run uses a *subset* of tools → an honest unseen-tool split.

## 8. Attribution modes (kept separate — no inflation)
| Mode | What it uses | Oracle? |
|---|---|:--:|
| A `learned_gbm` | trace features, trained | no (but trained) |
| B `tool_consistency` | re-derive each step from upstream outputs + task | **no** |
| C `tool_verified` | **re-run each tool** on its recorded inputs | **no** |
| `hyb_det` (B∪C) | earliest step flagged by B or C — **no replay, no labels** | **no** |
| `HYBRID` | B∪C + replay-verify the re-derived fix | no¹ |
| D `local_repair` | a **local LLM** proposes a fix; replay verifies it | no |
| E `patch` (HITL) | a human overrides a step; replay shows the effect | no |
| F `counterfactual` | re-runs with the fault suppressed | **yes (upper bound)** |

¹ The fix is non-oracle (re-derived); verification *replays the recorded run*, which —
like all replay here — reproduces tool-level behavior via the recorded execution. It uses
no ground-truth label. `hyb_det` already hits 1.000 with **no replay at all**, so the
verification is not what drives the accuracy.

## 9. Agent-accuracy (top-1) across splits — multi-tool benchmark
| Split | first | gbm | consB | toolC | **hyb_det** | HYBRID | oracle |
|---|--:|--:|--:|--:|--:|--:|--:|
| random (in-dist) | 0.300 | 0.469 | 0.600 | 0.600 | **1.000** | 1.000 | 1.000 |
| holdout `calc_error` | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| holdout `synthesis_error` | 0.000 | 0.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 |
| holdout `retriever_stale` | 0.000 | 0.125 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| holdout synth+file (2 agents) | 0.000 | 0.000 | 0.500 | 0.500 | 1.000 | 1.000 | 1.000 |
| **UNSEEN-TOOL: code** | 0.308 | 0.443 | 0.630 | 0.578 | **1.000** | 1.000 | 1.000 |
| **UNSEEN-TOOL: search** | 0.333 | 0.440 | 0.607 | 0.578 | **1.000** | 1.000 | 1.000 |
| task-family `op=min` | 0.206 | 0.495 | 0.841 | 0.570 | 1.000 | 1.000 | 1.000 |
| noisy traces (k=4 distractors) | — | 0.472 | — | — | — | 1.000 | — |

**The result:** the learned GBM saturates nowhere near the top here (0.47 in-dist; **0.00**
on held-out fault families; **0.44** on unseen tools), but **pure non-oracle detection
(B∪C, no replay, no labels) = 1.000 on every split, including both unseen-tool splits.**
The standalone B (0.60) and C (0.60) show the *complementarity*: B catches reasoning faults,
C catches tool corruption; neither alone is enough, their union is. Distractor steps and
task-family/op shift don't move any method.

## 10. Debugging-utility metrics (hybrid, non-oracle)
| | random | UNSEEN-TOOL: code |
|---|--:|--:|
| top-1 agent | 1.000 | 1.000 |
| top-1 step | 1.000 | 1.000 |
| top-3 | 1.000 | 1.000 |
| **verified-fix success rate** | **1.000** | **1.000** |
| false-accusation rate | 0.000 | 0.000 |
| replay probes / bug | 1.00 | 1.00 |

A debugger should *help fix* failures, not just name them: every proposed fix, when
replayed, repairs the run. **Mode D (local 7B repair)** is the honest counterpoint —
0.125 replay-verified on this benchmark, because the model rarely reproduces the exact
required value/format; it is a fallback for *non-deterministic* steps, not a replacement
for deterministic re-derivation.

## 11. Recording overhead & determinism
Recorder cost ≈ **0.15 ms / 11-event run** (~14 µs/event); for real agent runs dominated by
LLM latency this is **<1%** overhead. Replay determinism **1.000**.

## 12. Honest boundary (what non-oracle *cannot* do)
Every `tool_agent` fault leaves an in-trace contradiction or a reproducible tool mismatch,
so non-oracle detection catches all 10. A corrupted **knowledge source** (the doc store
itself wrong) would be invisible to any forward/non-oracle method — re-running the tool
reproduces it — exactly as `researcher_hallucination` demonstrates in Part I
(`consistency_strict` 0.000, oracle 1.000). That is the principled limit, and it motivates
keeping the oracle/counterfactual mode as the upper bound.

## Reproduce
```bash
hindsight corpus --n 5000 --seed 0 --out data/corpus/corpus_5k.jsonl   # Part I corpus
python -m hindsight.eval ...                                            # (see analysis/*.py)
python analysis/audit.py data/corpus/corpus_5k.jsonl
python analysis/nonoracle_eval.py data/corpus/corpus_5k.jsonl
python analysis/toolbench_eval.py data/corpus/toolbench_800.jsonl       # Part II matrix
python examples/langgraph_demo.py        # real LangGraph: record->replay->attribute->fix
python examples/nonoracle_debug.py       # non-oracle debugging workflow
```

---

# Part III — stress tests, honest limits & claim audit

Parts I–II only contain faults that are *in-trace-detectable by construction*, so the
1.000 non-oracle numbers are real but **not representative of the worst case**. Part III
adds fault families the system is *expected to miss*, to produce believable curves.
`python analysis/hard_suite_eval.py`.

## 13. Hard suite — per-fault-type localization (top-1 agent), 700 runs
| fault family | n | heuristic | gbm | consB | toolC | **hybrid** | oracleCF | dataOracle |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| calc_error | 40 | 0.00 | 0.58 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| code_error | 40 | 0.00 | 0.20 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| file_corrupt | 40 | 0.00 | 0.03 | 0.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| malformed_args | 40 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 |
| memory_stale | 40 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| planner_drop_step | 40 | 1.00 | 0.95 | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 |
| planner_wrong_op | 40 | 1.00 | 0.53 | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 |
| retriever_stale | 40 | 0.00 | 0.15 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| search_wrong | 40 | 0.00 | 0.20 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| synthesis_error | 40 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 |
| **`source_corrupt`** | 150 | 0.00 | 0.29 | **0.00** | **0.00** | **0.00** | **0.00** | **1.00** |
| **`multi_fault`** (top-1=first causal) | 150 | 0.29 | 0.28 | 0.39 | 0.71 | **1.00** | **0.00** | 0.40 |
| **AGGREGATE** | 700 | 0.23 | 0.39 | 0.43 | 0.50 | **0.79** | 0.57 | 0.41 |

### Reading the table (this is the credible part)
- **No method is universally best.** `consB` catches reasoning faults but misses
  storage/source (file/memory/retriever = 0.00); `toolC` is the mirror image
  (misses planner/synth). Their **union (hybrid) = 1.00 on all 10 in-trace faults**,
  but the **aggregate is 0.79**, not 1.0, because of the two hard families.
- **`source_corrupt` defeats the entire paradigm.** When the knowledge *source* is wrong,
  the trace is internally consistent — consistency, tool-verified, **and the oracle
  counterfactual all score 0.00**. Only the `data_oracle` (which holds ground-truth data)
  catches it. This is the principled limit: counterfactual replay localizes faults in the
  agent's *processing*, never in its *inputs/environment*.
- **`multi_fault` breaks the oracle CF (0.00)** — suppressing one fault can't flip a
  two-fault run — yet hybrid *detection* finds the first cause (top-1 1.00) and **both**
  faults (top-3 recall 1.00, exact-match-all 1.00); the single verified fix correctly
  fails (verified-flip 0.00), which is itself a useful "≥2 faults" signal.

## 14. Verified-fix rate per family (hybrid)
1.000 for every single, in-trace-detectable fault; **0.000 for `source_corrupt` and
`multi_fault`** (you cannot replay-repair what you cannot localize, and one patch cannot
fix two bugs). Honest by construction — a fix only counts if replay confirms it.

## 15. Mode D (local-LLM repair) — improved, still a fallback
| variant | replay-verified repair rate |
|---|--:|
| original (greedy, 1 candidate, dict-only coercion) | 0.125 |
| + schema-hinted prompt + dict-and-number coercion (N=1) | 0.542 |
| + 8 sampled candidates, replay-verify each (N=8) | **0.625** |

A 5× improvement, but still well below the deterministic tool/consistency modes (1.0 on
detectable faults). **Conclusion:** for steps with a deterministic re-derivation, rule/
tool-verified repair is strongly preferred; LLM-repair is the fallback for
non-deterministic / free-text steps, and it is only trustworthy *because every candidate
is replay-verified*.

## 16. Claim audit (what we say vs what we can defend)
| Claim | Verdict | Honest phrasing |
|---|---|---|
| "1.000 accuracy" | ⚠️ context-dependent | "1.000 **on in-trace-detectable faults**; **0.79** on the hard suite; **0.00** on corrupted-source faults" |
| "OOD robustness" | ✅ with scope | robust to fault-type/unseen-tool/task-family/noise shift; **not** to input-data faults |
| "non-oracle" | ✅ | detection uses no labels/oracle; `data_oracle`/`oracle_CF` are clearly separated upper bounds |
| "verified fix" | ✅ | every reported fix is replay-verified; rate is 1.0 (single detectable) / 0.0 (source, multi) |
| "real framework integration" | ✅ | a real `langgraph.StateGraph`; replay works from the recorded run, attribution + verified fix on the graph |
| "multi-agent / multi-tool" | ✅ | 8 agent roles, 6 tools, ~11-step traces |
| "general debugger" | ❌ avoid | scoped to instrumented apps with checkable step invariants; say "a debugger for tool-using agents", not "general" |
| "local-first" | ✅ | mock + local HF models only; zero API cost |
| "counterfactual root-cause" | ✅ | intervene-and-replay; honest that it can't catch input-data faults |
| "unseen tools" | ✅ | held-out-tool split; tool-verified re-runs the unseen tool |

---

# Part IV — realistic case studies, OpenTelemetry path & multi-fault depth

## 17. Realistic case-study suite (4 non-toy workflows)
`python examples/case_studies_demo.py` runs the full loop (record → deterministic replay →
non-oracle root cause → suggested fix → replay-verified → JSON/MD report + HTML viewer) on
four recognizable agent patterns, each with its own *invariant*:

| workflow | invariant used (non-oracle) | localized | fix verified | determinism |
|---|---|:--:|:--:|:--:|
| `rag_qa` (RAG answer grounding) | answer value must be grounded in a retrieved passage | ✅ | ✅ | 1.0 |
| `code_repair` (test-driven) | the agent's own unit tests must pass (re-run the code) | ✅ | ✅ | 1.0 |
| `file_config` (config editing) | written value must match the requested spec | ✅ | ✅ | 1.0 |
| `writer_critic` (writer/critic/reviser) | reviser must not change a critic-approved value | ✅ | ✅ | 1.0 |

These are illustrative, not a large benchmark — the point is that the same record/replay/
counterfactual/verify machinery applies across domains once you declare each app's
step-invariants. Artifacts committed under `samples/casestudies/`.

## 18. OpenTelemetry import/export (framework-agnostic ingestion)
`hindsight.otel.run_to_otel` / `otel_to_run` map a `Run` to/from OTLP-style JSON spans
(one span per event). Round-trip is **attribution-preserving on 5/5 fault types** — so any
agent already emitting OTel spans (LangSmith/Phoenix/Arize/OTel collectors) can be debugged
here without a bespoke adapter. This is the second, framework-agnostic integration path
alongside the polished LangGraph adapter.

## 19. Multi-fault depth — incl. the honest "finds first, not all"
| scenario | top-3 recall | exact-all | first-causal top-1 | verified-fix |
|---|--:|--:|--:|--:|
| 2 **detectable** faults | 1.00 | 1.00 | 1.00 | 0.00¹ |
| 1 detectable + 1 **undetectable source** (`mixed_multi`) | **0.50** | **0.00** | **0.00** | 0.00 |

¹ Detection finds both, but a *single* verified fix can't repair a two-fault run — an
honest "≥2 faults present" signal. In `mixed_multi` the system finds the detectable
(calc) fault but **misses the earlier undetectable source root entirely** (first-causal
0.00): the clearest statement of where trace-based debugging stops.

---

# Part V — External validation (public Who&When benchmark)

Does Hindsight work beyond our own benchmark and the LangGraph demo? We integrate the
**public Who&When** dataset (Zhang et al., ICML 2025; HF `Kevin355/Who_and_When`) — real
annotated multi-agent failure traces — via `hindsight.eval.whoandwhen.load_whoandwhen`.
`python analysis/whoandwhen_eval.py algorithm`.

## 20. Feasibility audit
| benchmark | accessible? | format | agent+step labels | full prompts/IO | tools replayable? | adapter built |
|---|---|---|:--:|:--:|:--:|---|
| **Who&When** | ✅ HF (126 alg + 58 hand) | per-instance JSON: `question`, `history[]` (role/name/content), `mistake_agent`, `mistake_step` | ✅ | ✅ (conversation text) | ❌ (logged NL, external files/web) | ✅ `load_whoandwhen` |
| **TraceElephant** | ✅ HF (220 traces) | SWE-agent/Captain/Magentic traces with `mistake_agent` / `mistake_step` / `tests_status` | ✅ | ✅ | ⚠️ only SWE-agent has reproducible SWE-bench env | ✅ `load_traceelephant` |

## 21. Fair-mode table on Who&When
| mode | runs here? | why |
|---|:--:|---|
| heuristic (first/last/random) | ✅ automatic | picks a step from the trace |
| LLM-judge (real local) | ✅ automatic | the paper's method; reads the conversation |
| learned GBM (split) | ✅ automatic | generic structural features (weak; no numeric data-flow) |
| fine-tuned tracer | ⚠️ not run | dataset too small to fine-tune meaningfully |
| **consistency / tool-verified** | ❌ N/A | **no checkable numeric invariant** in NL conversations |
| **counterfactual (oracle)** | ❌ N/A | **no replayable environment/tools** to re-execute |
| verified-fix | ❌ N/A | cannot replay a patched step |

## 22. Results (Who&When, algorithm split, 126 traces)
| method | agent_acc | step_acc |
|---|--:|--:|
| heuristic_first | **0.492** | 0.159 |
| learned_gbm (60/40) | 0.480 | 0.300 |
| heuristic_last | 0.357 | 0.008 |
| heuristic_random | 0.349 | 0.127 |
| **real local LLM-judge (Qwen2.5-7B)** | 0.238 | 0.095 |
| *published ceiling (GPT-4-class, paper)* | ~0.535 | ~0.142 |

## 23. What this means (the honest answer to "does it work externally?")
- **The infrastructure transfers**: the loader, recorder schema, heuristic/judge/learned
  baselines, reports and viewer all run on real external traces unchanged.
- **The distinctive non-oracle methods do NOT transfer** to Who&When, because they require
  either a **checkable invariant** (an output derivable from inputs) or a **replayable
  tool/environment** — neither exists in logged NL conversations. This is the core scoping
  result: Hindsight's advantage is real **where agents call deterministic tools or have
  declarable step-invariants** (our toolbench, the case studies, the LangGraph/CrewAI
  demos), and it reduces to the (weak) LLM-judge baseline on arbitrary logged traces.
- **Honest negative**: a local 7B judge (0.238) is *worse than "blame the first step"*
  (0.492) on Who&When — small open judges are poor failure attributors, matching the
  literature; the ~0.535 ceiling needs frontier models. We do **not** claim to beat
  Who&When.

## 24. Second integration path — non-LangGraph via OpenTelemetry
`python examples/otel_import_demo.py`: a CrewAI-style crew (plain Python, instrumented with
the generic `GraphTrace` adapter — no LangGraph) runs and fails → **exported to OTLP spans**
→ **re-imported** with `otel_to_run` (as if from an external OTel collector) → root cause
attributed on the imported run → **fix verified by replay** → report + viewer. Proves traces
from a non-LangGraph source are analyzable. (Artifacts: `samples/otel/`.)

---

# Part VI — second public benchmark, leaderboard, judge, applicability

## 25. TraceElephant (second public benchmark)
HF `TraceElephant/TraceElephant` — **220 real agent failure traces** (SWE-agent / Captain /
Magentic on SWE-bench / GAIA / AssistantBench) with `mistake_agent` / `mistake_step` /
`tests_status` labels. Loader: `hindsight.eval.traceelephant.load_traceelephant`. This is
the *ideal* setting for the distinctive modes — real tools + (for SWE-bench) a test-suite
invariant. Part VII runs the SWE-bench Docker harness for the replayed SWE-agent patches and
then audits why the replayed verified repair count is still 0/44. A follow-up selected
repair batch synthesizes new patches from repo context and failing tests, resolving 5/5
completed official selected evaluations.

## 26. External leaderboard (`python analysis/external_eval.py`)
Trace-only fair modes (top-1; learned GBM on 60/40). Distinctive modes = N/A on logged traces.

| benchmark | n | heuristic-first | learned GBM | GBM top-3 | GBM step |
|---|--:|--:|--:|--:|--:|
| Who&When / algorithm | 126 | 0.492 | 0.480 | 1.00 | 0.300 |
| Who&When / handcrafted | 58 | 0.000 | 0.522 | 0.78 | 0.087 |
| Who&When / COMBINED | 184 | 0.337 | 0.446 | 0.92 | 0.257 |
| TraceElephant / swe-agent | 44 | 0.795 | 0.611 | 1.00 | 0.111 |
| TraceElephant / captain-gaia | 73 | 0.192 | 0.517 | 1.00 | 0.138 |
| TraceElephant / magentic-gaia | 74 | 0.351 | 0.700 | 1.00 | 0.100 |
| TraceElephant / COMBINED | 220 | 0.350 | 0.557 | 0.98 | 0.080 |

Notes: agent-name normalization fixes hand-crafted coverage to 1.0. **top-3 agent is near-
trivial** when traces have ≤3 agents — read **top-1**. No single heuristic dominates
(first=0.795 on swe-agent vs 0.000 on Who&When handcrafted), and the learned GBM is the
most consistent trace-only baseline (0.45–0.56 combined).

## 27. Improving the local LLM-judge (no paid APIs) — before/after
Who&When algorithm, local Qwen2.5-7B (`python analysis/judge_improve.py`):

| judge | agent acc | step acc |
|---|--:|--:|
| baseline (plain all-at-once) | 0.244 | 0.098 |
| **+ few-shot + chain-of-evidence + self-consistency (N=5 majority)** | **0.358** | **0.179** |

A real, honest gain (+47% / +83% relative) from local-only techniques; step accuracy now
exceeds the published 0.142 ceiling. Still below the ~0.535 frontier-model ceiling — small
open judges remain limited, which we report rather than hide.

## 28. Applicability detector
`hindsight applicable --run R.jsonl` (or `hindsight.applicability.applicability`) inspects a
trace and reports, as JSON/Markdown, which modes are valid: tool-I/O present? tools
replayable? checkable invariant? source/env-fault possible? → per-mode status + a
recommendation. On a toolbench run it reports the full counterfactual workflow; on a
Who&When trace it reports trace-only (consistency/tool-verified/counterfactual = N/A). This
operationalizes the central scoping rule.

## 29. Framework breadth
Three integration paths: **LangGraph** (`examples/langgraph_demo.py`, real `StateGraph`),
**OpenTelemetry** import/export (`examples/otel_import_demo.py`, a non-LangGraph crew),
and a **CrewAI** adapter wrapper (`hindsight.adapters.crewai.CrewAITracer`, duck-typed
`step_callback`/`task_callback` — documented; CrewAI not installed here to avoid dependency
churn). Adapter API: `docs/ADAPTERS.md`; schema: `docs/SCHEMA.md`.

---

# Part VII — TraceElephant reproducible-replay evaluation

The load-bearing research question: **when a public benchmark provides reproducible
environments, do Hindsight's replay-based modes add value beyond trace-only judges?**
`python analysis/traceelephant_replay.py`.

## 30. Environment audit (all 220 traces)
| collection | n | reproducible env | replayable in principle | status here |
|---|--:|---|:--:|---|
| SWE-agent / SWE-bench | 44 | SWE-bench Docker image + test suite | ✅ | Docker available; full official run completed |
| Captain/Magentic / GAIA | 147 | live web/file tools | ❌ | non-reproducible external tools |
| Captain/Magentic / AssistantBench | 29 | live web tools | ❌ | non-reproducible external tools |

So **44/220 are replayable in principle** (the SWE-bench subset — real tools + a test-suite
invariant); the GAIA/AssistantBench traces depend on live web/file state and are not
reproducible offline at all. The original local blocker (no Docker daemon access and no
space for SWE-bench images) has been removed on this host with a Docker/Colima x86_64
runtime, and the official SWE-bench evaluator completed the full submitted prediction set.

## 31. Modes runnable WITHOUT Docker — SWE-agent subset (trace-only)
| method | n=5 agent | n=20 agent | n=44 agent | n=44 step |
|---|--:|--:|--:|--:|
| heuristic_first | 0.400 | 0.800 | 0.795 | 0.000 |
| heuristic_last | 0.600 | 0.500 | 0.432 | 0.000 |
| **error_evidence** (reads tool outputs) | 0.000 | 0.000 | **0.000** | 0.000 |
| learned_gbm (60/40) | — | 0.625 | 0.611 | 0.111 |

**The key empirical result.** `error_evidence` — a non-oracle mode that scans the recorded
tool outputs for failure signals (tracebacks, failed edits) — scores **0.000**. The
SWE-bench mistakes are **semantically wrong but syntactically successful edits**: nothing in
the trace flags them; only *re-running the test suite* reveals them. Step accuracy is ~0 for
every trace-only method (pinpointing the exact decisive edit among ~35 steps is hopeless
from the trace alone). This is direct evidence that **trace-only attribution is insufficient
on reproducible-environment benchmarks**, and that the value must come from the tool-verified
(test re-run) and counterfactual modes — which is exactly what Hindsight adds.

## 32. Distinctive modes (tool-verified / counterfactual) — status & harness
- **Applicable in principle:** all 44 SWE-agent traces (each maps to a SWE-bench instance;
  the test suite is the checkable invariant; the per-task Docker image is the reproducible
  environment).
- **Harness delivered and executed** (`hindsight/eval/swebench_harness.py`): reconstructs
  the agent's raw editor actions from each trace, checks out the SWE-bench base commit,
  emits real `model_patch` prediction records, and can invoke the official Docker
  evaluator.
- **Current execution:** emitted 44 prediction records (40 non-empty patches, 1,006 patch
  lines total). The official SWE-bench evaluator submitted all 44 predictions, completed the
  40 non-empty patches, counted 4 empty patches (`django__django-11299`,
  `pytest-dev__pytest-5262`, `sphinx-doc__sphinx-11510`, `sphinx-doc__sphinx-7440`), and
  reported **0 resolved / 40 unresolved / 0 errors** in
  `reports/swebench_full_44/tracereplay.tracereplay_full_44.json`.

```bash
python -m hindsight.eval.swebench_harness \
    --traces swe-agent --out data/swebench_trace_preds.jsonl --keep-going

python - <<'PY'
from pathlib import Path
from hindsight.eval.swebench_harness import run_official_evaluation
run_official_evaluation(
    Path("data/swebench_trace_preds.jsonl"),
    run_id="tracereplay_full_44",
    max_workers=1,
    cache_level="env",
    report_dir=Path("reports/swebench_full_44"),
)
PY
```

## 33. Comparison across benchmarks (where Hindsight's distinctive modes apply)
| benchmark | reproducible env? | distinctive modes | non-oracle result |
|---|:--:|:--:|---|
| internal toolbench | ✅ (deterministic tools) | ✅ run | **1.000** in-trace / 0.79 hard-suite |
| realistic case studies | ✅ (declared invariants) | ✅ run | 4/4 localized + verified |
| Who&When | ❌ (logged NL) | ❌ N/A | trace-only only (GBM 0.45) |
| **TraceElephant / SWE-agent replay** | ✅ (test suite) | ✅ full Docker run | trace-only fails (error-evidence 0.00); full Docker run confirms replay patches/tests execute, but resolves 0/40 non-empty patches |
| **TraceElephant / selected synthesized repairs** | ✅ (test suite) | ✅ partial official run | 7/7 valid/apply-clean selected repairs; official run completed 5 and resolved all 5 |

## 34. Limitations (plainly)
- The full submitted TraceElephant/SWE-bench Docker run completed here. It is still a
  negative outcome on task repair quality: the reconstructed patches evaluate cleanly through
  the harness, but resolve 0/40 non-empty SWE-bench tasks.
- The selected synthesized repair batch is a positive proof point, not a benchmark-wide
  claim: 7 selected repo-context repairs apply cleanly, and the official evaluator resolved
  all 5 completed selected cases before the long-tail run was stopped.
- Only 44/220 TraceElephant traces have a reproducible environment at all; the rest depend on
  live web/file state.
- The error-evidence mode is a deliberately simple trace-only signal; its 0.00 is the point
  (semantic mistakes need the test suite), not a tuning failure.

## 35. Answer to the research question
**Trace-only attribution is empirically insufficient on a reproducible-environment benchmark**
(error-evidence 0.00, step ~0.00 on SWE-agent): the mistakes are semantic and invisible
without re-running the tests. Hindsight's tool-verified/counterfactual modes are precisely
the methods that *can* catch them. The SWE-bench harness now emits real patches for all 44
SWE-agent traces and has completed the official Docker evaluation without harness errors.
So: the *need* for replay-based debugging on reproducible benchmarks is demonstrated, and
the Docker execution path is implemented and executed. The completed full run gives the
stronger, honest result: reconstructed TraceElephant patches do not resolve these SWE-bench
tasks even though the harness can replay and evaluate them without Docker errors.

## 36. Forensic audit after the 0/44 verified-repair result
`python analysis/swebench_forensics.py` writes
`reports/swebench_forensics/SWE_BENCH_FORENSICS.md` and
`reports/swebench_forensics/swebench_forensic_audit.json`.

Key findings:

- **Harness trusted:** 44 prediction rows, 40 non-empty valid unified diffs, 40 relative-path
  patches, 40/40 submitted patches match the official `patch.diff` logs, 40/40 apply
  cleanly, 40/40 execute tests, 4 empty patches are counted separately.
- **Known-good sanity:** a deterministic Sphinx gold patch resolves through the same wrapper
  (`submitted=1 completed=1 resolved=1 errors=0`). A Requests gold patch is not a valid
  sanity target here because the legacy test suite hits external `httpbin` and returns 503s.
- **Failure taxonomy:** 16 insufficient/wrong fixes, 11 wrong-or-overbroad fixes with
  regressions, 7 wrong-file/localization cases, 2 syntax errors, 2 comment/no-op edits, 2
  regression-only edits, and 4 empty patches.
- **Localization vs repair:** trace-only localization is weak at step level
  (`heuristic_first` agent 0.795 / step 0.000; `error_evidence` 0.000 / 0.000), but file
  overlap is often reasonable: 32/40 non-empty patches touch a gold-patch file and 34/40
  touch the blamed-step file. The dominant problem is not diff format or Docker; it is that
  the current "patch generator" replays failed SWE-agent edits instead of generating a new
  repair.
- **Automated repair-agent status:** Hindsight now includes
  `python -m hindsight.eval.swebench_repair_agent`, a general SWE-bench repair-agent
  entrypoint that builds prompts from issue text, Hindsight localization, failed replay
  patches, official failing logs, and bounded repository context, then writes SWE-bench
  prediction JSONL from a configured code model. It refuses CPU-only model execution by
  default; use an MLX/MPS/Metal-backed command (or explicitly pass `--allow-cpu-model`).
  This is an implementation path for automated repair, not yet a benchmark-wide resolved
  claim.
- **Synthesized repair follow-up:** `python analysis/swebench_synthesized_repairs.py`
  generated 7 selected repo-context repairs. They are 7/7 valid unified diffs and 7/7
  apply-clean. The official SWE-bench run `synthesized_repair_v1_7` completed 5 selected
  cases and resolved all 5 (`astropy__astropy-12907`, `django__django-10880`,
  `django__django-11206`, `django__django-11848`, `pydata__xarray-2905`). The remaining
  selected Sphinx/Pytest patches are apply-clean but were not completed before the interrupted
  long-tail run. See
  `reports/swebench_forensics/synthesized_repair_loop/SYNTHESIZED_REPAIR_RESULTS.md`.

---

# Part VIII — trace fidelity and iterative repair

Run `python analysis/replay_repair_eval.py` in the installed environment. The
evaluation generates 800 traces per seed (0 and 73), serializes them to the saved
trace format, and checks replay and repair on the same samples.

| Tool-agent fault family | Runs | Single-patch baseline | Iterative verified | Patch attempts per run |
|---|---:|---:|---:|---:|
| Single detectable fault | 800 | 800 | 800 | 1 |
| Two detectable faults | 300 | 0 | 300 | 2 |
| Corrupted source | 300 | 0 | 0 | 0 |
| Detectable fault plus corrupted source | 200 | 0 | 0 | 1 |

The repair loop derives a patch from an observed invariant violation and checks the
next violation on the updated execution. Verification requires a matching unmodified
baseline, a successful patched run, evidence that the patches took effect, and no
remaining detected violations. The counts reflect the simulated tool-agent workflow
and its deterministic checks. Each patch-attempt count excludes the baseline rerun.

Strict replay reproduced **1,600/1,600** saved traces. On the same traces, it
detected **1,600/1,600** tool-output changes and **1,600/1,600** final-output changes
in separate perturbation checks. The previous model-output and outcome comparison
accepted all 3,200 altered traces as deterministic. The new comparison also passed
on **5,800/5,800** existing local JSONL records from the legacy 5k research and 800-run
tool-agent corpora.

On the local Python 3.12 run, the higher of the two seeds' p95 times was **0.179 ms**
per strict replay and **0.333 ms** per iterative repair. These timings cover the
offline in-process benchmark after loading each trace.

---

# Part IX — recorded-tool replay and external comparison

## What changed from the original checkout

| Capability and measured workload | Original `1bb3a61` | V1 · Strict Trace Replay | V2 · Recorded Tool Replay |
|---|---:|---:|---:|
| Detect tool-output and final-output changes on seeded traces | 0/3,200 | 3,200/3,200 | 3,200/3,200 |
| Verify a repair on the detectable two-fault suite | 0/300 with a single patch | 300/300 | 300/300 |
| Reproduce custom SQLite-backed workflows with the database unavailable | Custom runners unsupported | 0/300 | **300/300** |
| Repeat committed writes when replaying 300 workflows against the available database | Custom runners unsupported | 300 | **0** |
| Stop at the first changed model or tool request in the injected cases | No ordered I/O check | No ordered I/O check | **1,050/1,050**, zero writes |

`python -m analysis.recorded_tool_eval` generates the SQLite workflow traces and
compares live-tool V1 behavior against V2 on the same recordings. Each successful
original execution commits one real SQLite row. The 300 recordings have 1,000
tool calls, including 100 retries after a recorded timeout. In the unavailable
backend condition the replay runner points at a missing database. V2 checks the
complete trace while serving recorded model and tool evidence. The 1,050 negative
cases cover changed tool arguments, an extra tool call, an unexpected model
request, and a skipped tool. Each reports the expected boundary error.

In the local paired run with the database available, p95 elapsed replay time was
**0.830 ms** with live tools and **0.097 ms** with recorded tools. These times cover
the same small SQLite workload within one process. The offline example and the
model-only V1 check both run in CI. [Recorded-tool runner contract](../docs/ADAPTERS.md#replay-with-recorded-tools)

## Replay peer comparison

Temporal reuses completed Activity results from workflow history and checks the
workflow's commands against that history. It is a deployed reference for replay
without repeat effects. Hindsight applies the recorded-result pattern to decorated
Python agent tools and exposes the first differing model or tool request in a
portable JSONL regression check. Temporal permits changes to Activity arguments
when the command sequence stays compatible. Hindsight's exact-argument check
detected all 150 changed tool-argument cases. [Temporal workflow replay](https://docs.temporal.io/workflows) · [Temporal Activity argument rules](https://docs.temporal.io/workflow-definition#changing-activity-arguments-and-options)

LangGraph checkpoint time travel resumes from a point in the graph and re-executes
the following nodes. That supports new outcomes and state forks. Hindsight's
recorded-tool check holds external evidence fixed and tests what changed in the
workflow code. This is a comparison of documented semantics. The SQLite latency
numbers above measure Hindsight modes only. [LangGraph time travel](https://docs.langchain.com/oss/python/langgraph/use-time-travel)

## Public attribution calibration

Both local judges saw all **184** official Who&When cases at revision
`1bcbbd96ba563400cededae6189833b8ea59dcae`. They received the question and reference
answer, and used the same greedy decoder and model snapshot within each pair.
The original V1 prompt uses short excerpts and a character cap. The experimental
V2 prompt allocates excerpts across all numbered turns, preserves speaker identity,
and asks the judge to trace the wrong result back to its earliest consequential
decision. The gold agent and step were used only for scoring.
[Who&When dataset at the pinned revision](https://github.com/ag2ai/Agents_Failure_Attribution/tree/1bcbbd96ba563400cededae6189833b8ea59dcae)

| Method | Backbone | Agent accuracy | Exact step | Joint exact |
|---|---|---:|---:|---:|
| Hindsight V1 prompt, reference answer supplied | Qwen2.5-Coder 1.5B, 4-bit | 79/184 (42.9%) | 18/184 (9.8%) | 7/184 (3.8%) |
| Hindsight V2 evidence prompt | Same 1.5B snapshot | 86/184 (46.7%) | 21/184 (11.4%) | 13/184 (7.1%) |
| AgentDebugX DeepDebug, published | Qwen3.5-9B | 56.0% | 28.8% | 28.8% |
| DeFA, published | GLM-5.2 | 72.3% | 52.7% | — |

The 1.5B prompt experiment gained 15 exact-step matches and lost 12, with an
exact paired-test p-value of **0.70**. Three more exact matches provide weak
evidence of a repeatable improvement. [Per-case predictions and paired counts](../reports/whoandwhen_v2_evaluation.json)

The published systems use different backbones and analysis pipelines, so the table
shows the size of the gap on the same corpus. It does not isolate the effect of
the attribution algorithm. The SQLite results establish workload-specific replay
fidelity and side-effect avoidance. Who&When scores measure attribution accuracy.
[AgentDebugX Table 2](https://arxiv.org/html/2607.18754v1#S4.T2) · [DeFA Table 1](https://arxiv.org/html/2610.01256v1#S4.T1)

The cached 14B model exhausted Metal memory at batch size 4. A smaller-batch
retry completed 14 paired cases before it was stopped due to throughput and
memory pressure. The table uses only completed full-corpus evaluations.

Run the local public benchmark with the pinned dataset checkout and a local
MLX model snapshot.

```bash
python -m analysis.whoandwhen_frontier_eval /path/to/WhoAndWhen/Who\&When \
  --model /path/to/model/snapshot --predictions /tmp/whoandwhen-predictions.jsonl
```
