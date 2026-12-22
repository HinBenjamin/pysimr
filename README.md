# pysimr

[![ci](https://github.com/HinBenjamin/pysimr/actions/workflows/ci.yml/badge.svg)](https://github.com/HinBenjamin/pysimr/actions/workflows/ci.yml)

Simulation-based power analysis for mixed models in Python — a small take on R's
[`simr`](https://github.com/pitakakariki/simr), which has no Python equivalent.

You fit your model once, `pysimr` simulates responses from that fit, refits, and
counts how often the effect you care about is significant.

## Install

```bash
pip install pysimr
```

For development: `pip install -e ".[dev]"` (needs a [Rust](https://rustup.rs) toolchain).

## Use

```python
from statsmodels.regression.mixed_linear_model import MixedLM
from pysimr import power_sim

# groups= sets the random intercept; statsmodels does not read lme4's "(1 | subject)"
fit = MixedLM.from_formula("y ~ treatment", groups="subject", data=df).fit()
print(power_sim(fit, term="treatment", n_sims=200, seed=0))
# power for 'treatment': 0.845 (200 simulations, 0 failed fits, alpha=0.05)
```

`term` defaults to the first non-intercept fixed effect. `alpha=0.05` is the
Wald-test threshold. Returns a `PowerResult` with `.power`, `.n_sims`,
`.n_failed`.

Simulation uses the **fitted** coefficients, as `simr` does: if your observed
effect is large by chance, the estimated power will be large too. To plan a
study around a hypothesised effect size, fit the model on data simulated with
that effect size.

## Speed and accuracy

Refits run in a Rust engine, in parallel on all cores. On random-intercept and
random-slope models with 12 to 200 groups of 10, it used 150 to 700 times less CPU
time per simulation than refitting with `statsmodels`.

It maximises the same ML or REML likelihood and computes the same Wald tests.
When the between-group variance is close to zero, the `statsmodels` optimizer
sometimes stops short of the optimum, so p-values can differ slightly there.

## What it does not do (yet)

- Crossed or structured random effects (`exog_vc`) stay at their fitted values;
  only the main random effects are redrawn from the fitted covariance. These
  models are refitted with `statsmodels`, at its speed.
- Only `statsmodels` `MixedLM` is supported.
- No power curve helper: call `power_sim` in a loop over sample sizes.

## Tests

```bash
pytest
```

MIT — Benjamin HIN.
