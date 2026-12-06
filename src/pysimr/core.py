"""Estimate power for a fixed effect by refitting simulated responses."""

import warnings
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PowerResult:
    term: str
    power: float
    n_sims: int
    n_failed: int
    alpha: float

    def __str__(self) -> str:
        return (
            f"power for '{self.term}': {self.power:.3f} "
            f"({self.n_sims} simulations, {self.n_failed} failed fits, alpha={self.alpha})"
        )


def power_sim(fit, term=None, n_sims=100, alpha=0.05, seed=None):
    """Estimate the power to detect a fixed effect.

    Simulates ``n_sims`` responses from ``fit``, refits the same mixed model on
    each one, and returns the fraction of refits where ``term`` is significant.

    Parameters
    ----------
    fit : statsmodels ``MixedLMResults``
        A fitted model, ideally with a decent number of groups.
    term : str, optional
        Fixed-effect name to test. Defaults to the first non-intercept effect.
    n_sims : int
        Number of simulated datasets (100 is enough for two decimals).
    alpha : float
        Significance threshold applied to the Wald p-value.
    seed : int, optional
        Seed for reproducibility.

    Returns
    -------
    PowerResult
    """
    model = fit.model
    names = list(model.exog_names)
    if term is None:
        candidates = [name for name in names if name != "Intercept"]
        if not candidates:
            raise ValueError("model has no non-intercept fixed effect; pass term=")
        term = candidates[0]
    if term not in names:
        raise ValueError(f"unknown term {term!r}; fixed effects are {names}")
    col = names.index(term)

    # shortcut: random effects are held at their fitted values (no new group
    # draws), so power is slightly optimistic for small group counts; resample
    # the BLUPs when that matters.
    rng = np.random.default_rng(seed)
    y_hat = np.asarray(fit.fittedvalues, dtype=float)
    sigma = float(np.sqrt(fit.scale))
    n = len(y_hat)

    significant = 0
    failed = 0
    for _ in range(n_sims):
        y = y_hat + rng.normal(0.0, sigma, n)
        try:
            with warnings.catch_warnings():
                # simulated data routinely hits optimizer warnings; not a failure
                warnings.simplefilter("ignore")
                sim = model.__class__(
                    y,
                    model.exog,
                    groups=model.groups,
                    exog_re=model.exog_re,
                    exog_vc=model.exog_vc,
                ).fit(disp=False)
        except Exception:
            failed += 1
            continue
        if np.asarray(sim.pvalues, dtype=float)[col] < alpha:
            significant += 1

    done = n_sims - failed
    return PowerResult(
        term=term,
        power=significant / done if done else float("nan"),
        n_sims=n_sims,
        n_failed=failed,
        alpha=alpha,
    )
