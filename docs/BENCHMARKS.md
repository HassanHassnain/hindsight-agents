# Benchmarks & related work

Hindsight is anchored to the 2025–2026 failure-attribution literature.

## The benchmarks

### Who&When (Zhang et al., ICML 2025 Spotlight)
*Which Agent Causes Task Failures and When? On Automated Failure Attribution of
LLM Multi-Agent Systems.*
- arXiv: https://arxiv.org/abs/2505.00212
- Code/data: https://github.com/ag2ai/Agents_Failure_Attribution
- 127 multi-agent failure logs, each annotated with the **failure-responsible
  agent** and the **decisive error step** (the earliest mistake whose correction
  flips failure to success).
- Three prompting strategies: **All-at-Once**, **Binary Search**, **Step-by-Step**.
- **Best results in the original study were 53.5% agent accuracy and 14.2% exact
  step accuracy.** [DeFA](https://arxiv.org/html/2610.01256v1#S4.T1) later reported
  72.3% agent accuracy and 52.7% exact-step accuracy with GLM-5.2.

### AgenTracer (2025)
*AgenTracer: Who Is Inducing Failure in the LLM Agentic Systems?*
- arXiv: https://arxiv.org/abs/2509.03312
- First automated framework to annotate failed trajectories via **counterfactual
  replay + programmed fault injection** (the dataset TracerTraj); trains
  AgenTracer-8B with multi-granular RL, beating proprietary LLMs by up to ~18% on
  Who&When. Notes SOTA reasoning LLMs are often **<10%** accurate at attribution.
- Hindsight implements the *counterfactual-replay + fault-injection* recipe as an
  open, deterministic, free pipeline (`hindsight.corpus`, `attribution.counterfactual`).

### Seeing the Whole Elephant / TraceElephant (2026)
*A Benchmark for Failure Attribution in LLM-based Multi-Agent Systems.*
- arXiv: https://arxiv.org/abs/2604.22708
- Argues attribution needs the **complete execution narrative** (inputs + context,
  not just agent outputs). Hindsight's recorder captures inputs/context by design.

## Metrics

Following the above, we report two headline numbers:
- **agent-level accuracy** — fraction of failures whose culprit agent is correctly
  named.
- **step-level accuracy** — fraction whose exact decisive step is pinpointed.

We additionally report **overhead** (ms and extra trajectory replays), since the
counterfactual method trades compute for accuracy and the learned model is designed
to avoid that cost.

## Hindsight's seeded-bug corpus

A controlled, synthetic corpus where labels are exact (the fault is injected, then
the generator verifies clean=success / faulty=failure). It is free and reproducible
(`hindsight corpus`). Results (`seed=0`, test=120):

| Method | Agent | Step |
|---|---:|---:|
| heuristic / offline LLM-judge | 0.15 – 0.33 | 0.12 – 0.33 |
| learned (structural only, ablation) | 0.508 | 0.508 |
| learned (logreg, all features) | 0.825 | 0.825 |
| learned (GBM, all features) | 0.983 | 0.983 |
| counterfactual (oracle) | 1.000 | 1.000 |

The counterfactual number is an upper bound (it uses an oracle); the learned number
is genuine held-out generalization.

## Running on the real Who&When data

```bash
git clone https://github.com/ag2ai/Agents_Failure_Attribution
python - <<'PY'
from hindsight.eval import load_whoandwhen, evaluate
from hindsight.attribution import HeuristicAttributor, LLMJudgeAttributor, LearnedAttributor
from hindsight.providers import get_provider

runs = load_whoandwhen("Agents_Failure_Attribution/data")   # maps logs -> Run
# Real LLM judge on your own GPU (zero API cost): serve a model with vLLM first.
judge = LLMJudgeAttributor(provider=get_provider("local",
            model="Qwen/Qwen2.5-7B-Instruct", base_url="http://localhost:8000/v1"))
# ... score with hindsight.eval.score against the dataset's labels.
PY
```

Note: the **counterfactual** attributor needs a *replayable* app, so it does not
apply to static logs like Who&When — that is the inherent trade-off between the two
halves of the project (replay-based causal attribution vs. log-only learned/judge
attribution). On Who&When, run the heuristic / LLM-judge / learned attributors.

## A note on the offline LLM-judge baseline

With the default **mock** model there is no real reasoning, so the judge falls back
to the documented recency bias of LLM judges (≈ "blame the last step"). To
reproduce paper-style judge accuracy, point it at a real model via
`get_provider("local"|"anthropic"|"openai")`. The headline comparison in this repo
(heuristic vs. counterfactual vs. learned) does **not** depend on the judge being
weak — all of those methods run for real, offline.
