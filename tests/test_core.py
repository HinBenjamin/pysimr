import numpy as np
import pandas as pd
import pytest
from statsmodels.regression.mixed_linear_model import MixedLM

from pysimr import power_sim
from pysimr._engine import wald_z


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


@pytest.mark.parametrize("reml", [True, False])
@pytest.mark.parametrize("k_re", [1, 2])
def test_engine_matches_statsmodels(reml, k_re):
    rng = np.random.default_rng(5)
    groups = np.repeat(np.arange(15), rng.integers(3, 12, 15))  # unbalanced
    n = len(groups)
    x = np.column_stack([np.ones(n), rng.normal(size=n), rng.normal(size=15)[groups]])
    z = x[:, :k_re]
    beta = np.array([1000.0, 0.4, 0.3])
    errors = rng.normal(size=n) + (z * rng.normal(size=(15, k_re))[groups]).sum(axis=1)
    fit = MixedLM(x @ beta + errors, x, groups=groups, exog_re=z).fit(reml=reml)
    ours = [wald_z(x, z, groups, errors[None], reml, col, beta[col])[0] for col in range(3)]
    np.testing.assert_allclose(ours, np.asarray(fit.tvalues)[:3], rtol=1e-3)


def test_engine_when_the_group_variance_is_zero():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(10), 6)
    x = np.column_stack([np.ones(60), np.tile([0.0, 1.0], 30)])
    e = rng.normal(size=60)
    e -= (np.bincount(groups, e) / 6)[groups]  # identical group means
    beta = np.linalg.lstsq(x, e, rcond=None)[0]
    # x is balanced within groups, so the optimum is ordinary least squares
    se = np.sqrt(((e - x @ beta) ** 2).sum() / 58 * np.linalg.inv(x.T @ x)[1, 1])
    assert wald_z(x, x[:, :1], groups, e[None], True, 1, 0.0)[0] == pytest.approx(beta[1] / se)


def test_engine_reports_failed_fits():
    x = np.ones((6, 1))
    errors = np.array([np.full(6, np.nan), [0.1, -0.3, 0.5, 0.2, -0.9, 0.4]])
    first, second = wald_z(x, x, np.array([0, 0, 1, 1, 2, 2]), errors, True, 0, 0.0)
    assert first is None
    assert second is not None


def test_variance_components_still_use_statsmodels(monkeypatch):
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"g": np.repeat(np.arange(8), 6), "c": np.tile([0, 0, 1, 1, 2, 2], 8)})
    df["x"] = rng.normal(size=48)
    df["y"] = df.x + rng.normal(size=8)[df.g] + rng.normal(size=48)
    model = MixedLM.from_formula("y ~ x", groups="g", vc_formula={"c": "0 + C(c)"}, data=df)
    fits = [model.fit(reml=False), model.fit(reml=True)]
    seen = []
    original = MixedLM.fit

    def spy(self, *args, **kwargs):
        seen.append(kwargs.get("reml", True))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(MixedLM, "fit", spy)
    for fit in fits:
        power_sim(fit, "x", n_sims=1, seed=0)
    assert seen == [False, True]


def test_readme_formula_with_string_ids():
    rng = np.random.default_rng(3)
    subject = np.repeat([f"s{i}" for i in range(12)], 6)
    treatment = np.tile([0, 1], 36)
    y = 2.0 * treatment + np.repeat(rng.normal(size=12), 6) + rng.normal(size=72)
    df = pd.DataFrame({"y": y, "treatment": treatment, "subject": subject})
    fit = MixedLM.from_formula("y ~ treatment", groups="subject", data=df).fit()
    result = power_sim(fit, n_sims=5, seed=0)
    assert result.term == "treatment"
    assert result.power == 1.0
