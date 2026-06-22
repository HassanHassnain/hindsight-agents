"""Hindsight quickstart — record, replay, and attribute a failure (offline, free).

    python examples/quickstart.py
"""

from hindsight.corpus import generate
from hindsight.replay import replay
from hindsight.attribution import CounterfactualAttributor, LearnedAttributor


def main() -> None:
    # 1) Generate a few labeled failing runs from the demo multi-agent app.
    runs = generate(40, seed=0)
    run = runs[0]
    print(f"Run {run.run_id}: {run.task}")
    print(f"  outcome={run.outcome.value}  final={run.final_output}  expected={run.expected_output}")

    # 2) Deterministic time-travel replay.
    rr = replay(run)
    print(f"\nReplay determinism: {rr.determinism:.3f} (hits={rr.hits}, misses={rr.misses})")

    # 3) Counterfactual root-cause search (oracle; localizes the decisive step).
    cf = CounterfactualAttributor().attribute(run)
    gt = run.ground_truth
    print(f"\nCounterfactual: culprit={cf.predicted_agent} step={cf.predicted_step_index} "
          f"({cf.extra_runs} replays)")
    print(f"Ground truth:   culprit={gt.culprit_agent} step={gt.decisive_step_index} "
          f"fault={gt.fault_type}")

    # 4) Learned attributor (single pass, no replay): train then predict.
    learned = LearnedAttributor(model="gbm").fit(runs[10:])
    pred = learned.attribute(run)
    print(f"\nLearned model:  culprit={pred.predicted_agent} step={pred.predicted_step_index}")


if __name__ == "__main__":
    main()
