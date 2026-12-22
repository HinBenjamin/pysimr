"""Estimate power for a fixed effect by refitting simulated responses."""

import math
import warnings
from dataclasses import dataclass

import numpy as np
from statsmodels.regression.mixed_linear_model import MixedLM

from ._engine import wald_z


_BATCH = 256  # simulated responses held in memory at once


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


def _chol(cov):
    """Lower-triangular factor of a covariance matrix, tolerant to non-PSD fits."""
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        values, vectors = np.linalg.eigh(cov)
        return vectors * np.sqrt(np.clip(values, 0.0, None))


def _refit_pvalue(model, y, reml, col):
    """Wald p-value of a statsmodels refit, or None if the fit fails."""
    try:
        with warnings.catch_warnings():
            # simulated data routinely triggers optimizer warnings; not a failure
            warnings.simplefilter("ignore")
            sim = model.__class__(
                y,
                model.exog,
                groups=model.groups,
                exog_re=model.exog_re,
                exog_vc=model.exog_vc,
            ).fit(reml=reml, disp=False)
    except Exception:
        return None
    return np.asarray(sim.pvalues, dtype=float)[col]


def power_sim(fit, term=None, n_sims=100, alpha=0.05, seed=None):
    """Estimate the power to detect a fixed effect.

    Simulates ``n_sims`` responses from ``fit``, refits the same mixed model on
    each one, and returns the fraction of refits where ``term`` is significant.
    Random effects are redrawn from the fitted covariance, so between-group
    variability is simulated rather than held fixed.

    Parameters
    ----------
    fit : statsmodels ``MixedLMResults``
        A fitted model.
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
    if n_sims < 1:
        raise ValueError(f"n_sims must be at least 1, got {n_sims}")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    col = names.index(term)

    rng = np.random.default_rng(seed)
    y_hat = np.asarray(fit.fittedvalues, dtype=float)
    sigma = float(np.sqrt(fit.scale))
    n = len(y_hat)

    # Per-row group codes and BLUPs, so random effects can be redrawn.
    labels = list(model.group_labels)
    codes = np.empty(n, dtype=np.int64)
    for code, label in enumerate(labels):
        codes[model.row_indices[label]] = code
    z_re = None if getattr(model, "exog_re", None) is None else np.asarray(model.exog_re, dtype=float)
    if z_re is not None and z_re.ndim == 1:
        z_re = z_re[:, None]
    # shortcut: crossed/structured variance components (exog_vc) stay at their
    # fitted values, only the main random effects are redrawn.
    resample_re = z_re is not None and getattr(model, "k_vc", 0) == 0
    if resample_re:
        chol = _chol(np.asarray(fit.cov_re, dtype=float))
        k_re = chol.shape[0]
        blups = np.array([np.asarray(fit.random_effects[label], dtype=float)[:k_re] for label in labels])

    def simulate():
        y = y_hat + rng.normal(0.0, sigma, n)
        if resample_re:
            u = rng.normal(size=(len(labels), k_re)) @ chol.T - blups
            y += np.einsum("ij,ij->i", z_re, u[codes])
        return y

    reml = fit.method == "REML"
    if type(model) is MixedLM and resample_re:
        exog = np.asarray(model.exog, dtype=float)
        beta = np.asarray(fit.fe_params, dtype=float)
        zs = []
        for start in range(0, n_sims, _BATCH):
            errors = np.array([simulate() for _ in range(min(_BATCH, n_sims - start))]) - exog @ beta
            zs += wald_z(exog, z_re, codes, errors, reml, col, beta[col])
        pvalues = [None if z is None else math.erfc(abs(z) / math.sqrt(2.0)) for z in zs]
    else:
        pvalues = [_refit_pvalue(model, simulate(), reml, col) for _ in range(n_sims)]
    failed = pvalues.count(None)
    significant = sum(p is not None and p < alpha for p in pvalues)

    done = n_sims - failed
    return PowerResult(
        term=term,
        power=significant / done if done else float("nan"),
        n_sims=n_sims,
        n_failed=failed,
        alpha=alpha,
    )
