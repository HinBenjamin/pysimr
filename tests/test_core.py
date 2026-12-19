import numpy as np
import pandas as pd
import pytest
from statsmodels.regression.mixed_linear_model import MixedLM

from pysimr import power_sim


def make_fit(effect=0.6, seed=0):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(12), 8)
    x = rng.normal(size=len(groups))
    u = rng.normal(0.0, 0.5, groups.max() + 1)[groups]
    y = 1.0 + effect * x + u + rng.normal(0.0, 1.0, len(groups))
    return MixedLM(y, np.column_stack([np.ones_like(x), x]), groups=groups).fit()


def test_power_detects_a_clear_effect():
    result = power_sim(make_fit(), "x1", n_sims=20, seed=1)
    assert result.term == "x1"
    assert 0.0 <= result.power <= 1.0
    assert result.power > 0.5


def test_alpha_zero_never_rejects():
    assert power_sim(make_fit(), "x1", n_sims=3, alpha=0.0, seed=0).power == 0.0


def test_unknown_term_is_an_error():
    with pytest.raises(ValueError, match="unknown term"):
        power_sim(make_fit(), "nope", n_sims=1)


def test_power_grows_with_effect_size():
    weak = power_sim(make_fit(effect=0.2), "x1", n_sims=20, seed=2).power
    strong = power_sim(make_fit(effect=0.9), "x1", n_sims=20, seed=2).power
    assert strong > weak


def test_invalid_n_sims_is_an_error():
    with pytest.raises(ValueError, match="n_sims"):
        power_sim(make_fit(), "x1", n_sims=0)


def test_refit_keeps_ml_or_reml(monkeypatch):
    fit = make_fit()
    ml_fit = fit.model.fit(reml=False)
    seen = []
    original = MixedLM.fit

    def spy(self, *args, **kwargs):
        seen.append(kwargs.get("reml", True))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(MixedLM, "fit", spy)
    power_sim(ml_fit, "x1", n_sims=2, seed=0)
    power_sim(fit, "x1", n_sims=2, seed=0)
    assert seen == [False, False, True, True]
