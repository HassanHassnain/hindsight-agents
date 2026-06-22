from hindsight.corpus import generate
from hindsight.eval import evaluate


def test_evaluate_orders_and_scores():
    runs = generate(120, seed=9)
    res = evaluate(runs, train_frac=0.6, seed=9)
    by = {r.method: r for r in res.rows}

    # counterfactual is the oracle upper bound
    assert by["counterfactual"].agent_acc == 1.0
    assert by["counterfactual"].step_acc == 1.0
    assert by["counterfactual"].avg_extra_runs > 0

    # learned model clearly beats the naive baselines
    assert by["learned_gbm"].agent_acc > by["heuristic_last"].agent_acc + 0.3
    assert by["learned_gbm"].agent_acc > by["llm_judge_all_at_once"].agent_acc + 0.3

    # train/test split is non-trivial
    assert res.train_size > 0 and res.test_size > 0
