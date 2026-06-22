from hindsight.attribution import (
    CounterfactualAttributor,
    HeuristicAttributor,
    LearnedAttributor,
)
from hindsight.corpus import generate


def test_counterfactual_recovers_ground_truth():
    runs = generate(18, seed=5)
    cf = CounterfactualAttributor()
    hits = 0
    for r in runs:
        a = cf.attribute(r)
        if a.predicted_agent == r.ground_truth.culprit_agent:
            hits += 1
        assert a.extra_runs > 0  # it actually searched
    assert hits == len(runs)  # oracle method localizes every single-fault case


def test_counterfactual_step_level():
    runs = generate(12, seed=6)
    cf = CounterfactualAttributor()
    for r in runs:
        a = cf.attribute(r)
        assert a.predicted_event_id == r.ground_truth.decisive_event_id


def test_learned_beats_random():
    runs = generate(120, seed=7)
    train, test = runs[:80], runs[80:]
    learned = LearnedAttributor(model="gbm", feature_set="all").fit(train)
    rnd = HeuristicAttributor("random")

    def agent_acc(attr, rs):
        return sum(attr.attribute(r).predicted_agent == r.ground_truth.culprit_agent
                   for r in rs) / len(rs)

    assert agent_acc(learned, test) > agent_acc(rnd, test) + 0.2


def test_consistency_features_help():
    runs = generate(150, seed=8)
    train, test = runs[:100], runs[100:]
    full = LearnedAttributor(model="gbm", feature_set="all").fit(train)
    struct = LearnedAttributor(model="gbm", feature_set="structural").fit(train)

    def acc(attr):
        return sum(attr.attribute(r).predicted_agent == r.ground_truth.culprit_agent
                   for r in test) / len(test)

    assert acc(full) > acc(struct)  # the ablation: consistency features add real signal
