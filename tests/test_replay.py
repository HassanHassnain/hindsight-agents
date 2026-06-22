from hindsight.corpus import generate
from hindsight.providers.base import LLMProvider, LLMResponse
from hindsight.replay import replay


def test_replay_is_deterministic():
    runs = generate(24, seed=2)
    det = sum(1 for r in runs if replay(r).is_deterministic)
    assert det == len(runs)  # 100% reproduction on recorded runs


def test_replay_report_fields():
    run = generate(6, seed=3)[0]
    res = replay(run)
    assert res.determinism >= 0.999
    assert res.misses == 0
    assert res.outcome_match


class _Flaky(LLMProvider):
    """Stochastic provider: proves the cache (not the model) provides determinism."""
    name = "flaky"

    def __init__(self):
        self.calls = 0

    def complete(self, prompt, **kw):
        self.calls += 1
        return LLMResponse(text=f"noise-{self.calls}", model="flaky")


def test_determinization_layer_pins_responses():
    # Even with a flaky fallback, replay serves recorded outputs from the cache,
    # so the run reproduces exactly and the fallback is never consulted.
    run = generate(6, seed=4)[0]
    flaky = _Flaky()
    res = replay(run, fallback=flaky)
    assert res.is_deterministic
    assert flaky.calls == 0
