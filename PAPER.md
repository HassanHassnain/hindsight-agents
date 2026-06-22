# Hindsight: Counterfactual Time-Travel Debugging for Tool-Using LLM Agents

*A technical report. All numbers are reproducible offline (`analysis/`, `examples/`); GPU
results use local open models only. Companion data: `analysis/RESULTS.md` (Parts I–VII).*

## 1. Problem
Multi-agent / tool-using LLM systems fail opaquely: an answer is wrong, but *which* agent,
at *which* step, caused it? Published automatic attribution tops out around **53.5% agent /
14.2% step** on Who&When (frontier models). We ask a sharper question: *when can we do
better than a forward LLM-judge, and when can we not?* — and build a debugger around the
answer.

## 2. System design
Hindsight records every LLM/tool/agent step into an OTel-style `Run` (`hindsight.schema`),
**replays** it deterministically from a response cache (100% determinism; the cache is the
determinization layer), and **attributes + repairs** failures. A failure report (JSON/MD) and
a self-contained HTML viewer make each result inspectable; recording overhead is <1%.

## 3. Attribution modes A–F (kept strictly separate)
| | mode | uses | oracle? |
|---|---|---|:--:|
| A | learned (GBM/GNN, QLoRA tracer) | trace features, trained | no (trained) |
| B | consistency | re-derive a step from its inputs/task | **no** |
| C | tool-verified | **re-run the tool** on recorded inputs | **no** |
| D | local-LLM repair | local model proposes a fix; replay-verify | no |
| E | human-in-the-loop | manual patch + replay | no |
| F | counterfactual | re-run with the fault suppressed | **yes (upper bound)** |
The practical method is **B∪C + replay-verified fix**; F is the upper bound; the LLM-judge
is the external baseline.

## 4. Applicability detector
`hindsight applicable` inspects a trace and reports which modes are valid (tool I/O present?
tools replayable? checkable invariant? source/env fault possible?). This operationalizes the
central rule: **the distinctive non-oracle modes need replayable tools or a checkable
invariant.** It correctly flags full-workflow on toolbench traces and trace-only on Who&When.

## 5. Internal benchmark (multi-tool, 800 runs, 10 fault families)
Pure non-oracle detection (B∪C, no replay, no labels) = **1.000 top-1/top-3** on every
in-trace-detectable split *including an unseen-tool split*, vs learned GBM 0.44 (unseen tool)
→ 0.00 (held-out fault type); verified-fix 1.000, false-accusation 0.000, 1 probe/bug.

## 6. Stress tests (the honest curves, hard suite of 700)
Aggregate hybrid **0.786** (not 1.0). A corrupted knowledge *source* defeats **every**
trace-based method incl. the oracle counterfactual (0.00) — only a data-oracle catches it.
Multi-fault: detection finds both (top-3 recall 1.0) but a single verified fix can't repair a
two-fault run (0.0); a mixed detectable+undetectable run finds the detectable fault but
**misses the undetectable root** (first-causal 0.00). Noise/task-family/scenario shift don't
degrade.

## 7. Who&When (public, 184 traces)
Loaded via `hindsight.eval.whoandwhen` (agent-name normalization → 100% coverage). Trace-only
modes only (no replayable tools): learned GBM 0.446 combined; heuristic-first 0.337; local
7B judge 0.244 → **0.358** with few-shot + chain-of-evidence + self-consistency (step
0.098 → 0.179, above the 0.142 ceiling). Frontier ceiling ~0.535/0.142. Honest: a small open
judge is a weak attributor; the distinctive modes are **N/A** here (logged NL).

## 8. TraceElephant (public, 220 traces) — the reproducible-environment test
Loaded via `hindsight.eval.traceelephant`. 44/220 are replayable in principle (SWE-agent on
SWE-bench — real tools + a test-suite invariant); 176 depend on live web/file state.
**Trace-only attribution is empirically insufficient**: an error-evidence mode that scans the
recorded tool outputs scores **0.000** on SWE-agent, because the mistakes are *semantically
wrong but syntactically successful* edits that only a test re-run reveals (step accuracy ~0
for all trace-only methods). The tool-verified/counterfactual modes are the ones that *can*
catch these and are applicable in principle to all 44; the SWE-bench Docker harness
(`hindsight.eval.swebench_harness`) reconstructs raw editor actions into real SWE-bench
patches. It emitted 44 prediction records (40 non-empty) and the official Docker evaluator
submitted all 44, completed the 40 non-empty patches, counted 4 empty patches, and reported
**0 resolved / 40 unresolved / 0 errors**. A forensic audit shows the official path is
trusted: a deterministic Sphinx gold patch resolves through the same wrapper. The 0/40 replay
result is a repair-quality failure, not a diff-format/apply/test-execution failure.
A follow-up synthesized repair batch confirms that diagnosis on selected cases:
`analysis/swebench_synthesized_repairs.py` generated 7 repo-context repairs from source and
failing tests; all 7 are valid/apply-clean, and the official SWE-bench evaluator completed 5
before the long-tail run was stopped. All 5 completed cases resolved. This is not a full
44-task repair-agent result, but it shows the missing piece is repair synthesis, not replay
or evaluator plumbing.

## 9. Limitations
The distinctive modes were executed on the internal benchmark + case studies, and the
TraceElephant/SWE-bench path now has a completed official Docker run over the 44 reconstructed
predictions. The resulting 0/40 resolution rate is a useful negative result: replay/testing
works, but these reconstructed TraceElephant patches do not solve the SWE-bench tasks.
They are failed SWE-agent edits replayed from a failure trace, not fresh repairs generated
from repository context and failing tests.
The selected synthesized batch adds a positive repair proof point: 5/5 completed official
selected evaluations resolved, with 2 additional selected patches apply-clean but not
completed before the interrupted long-tail run. Hindsight now includes an optional general
SWE-bench repair-agent entrypoint that assembles issue text, forensic localization, failed
logs, and bounded repository context into model prompts, but benchmark-wide automated repair
still requires running it with an accelerated local code model and official evaluation.
The consistency/tool-verified modes need per-app invariants or re-runnable tools — they
don't apply to arbitrary logged NL traces (Who&When). Source/environment faults are
undetectable by any forward/trace-based method. The local LLM judge/tracer is far below
frontier models.

## 10. Case studies
Four realistic local workflows (RAG grounding, test-driven code repair, config editing,
writer/critic/reviser) run the full loop — record → replay → root cause → suggested fix →
**replay-verified** — at 4/4 localized + verified (`examples/case_studies_demo.py`). Two
non-internal integration paths: a real LangGraph `StateGraph` and a non-LangGraph crew via
OpenTelemetry import/export; plus a CrewAI adapter wrapper.

## Takeaway
Hindsight is a **local-first time-travel debugger for tool-using LLM agents**. Its
distinctive contribution — replay-verified, counterfactual, tool-verified attribution — is
provably valuable exactly where agents call deterministic tools or expose checkable
invariants (internal benchmark, case studies), and is **shown to be necessary** on a
reproducible public benchmark (TraceElephant/SWE-bench: trace-only = 0.00). It degrades
gracefully to standard baselines on arbitrary logged traces (Who&When), and an applicability
detector tells you, per trace, which regime you are in.
