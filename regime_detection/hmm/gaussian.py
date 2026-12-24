"""Deterministic diagonal-covariance Gaussian HMM (Baum-Welch, Viterbi, BIC).

Pure numpy; no database or service imports. All recursions run in log space. Smoothed posteriors
use the whole sequence and are for research diagnostics only; ``filtered_proba`` conditions each
step on past observations alone and is the point-in-time-safe signal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# The array aliases and recursions moved to ``_common``; the redundant aliases keep every name
# that used to live here importable from this module (explicit re-exports under mypy strict).
from regime_detection.hmm._common import _MIN_LOG as _MIN_LOG
from regime_detection.hmm._common import FloatArray as FloatArray
from regime_detection.hmm._common import IntArray as IntArray
from regime_detection.hmm._common import _backward as _backward
from regime_detection.hmm._common import (
    _e_step,
    _filtered,
    _forward,
    _initial_markov_chain,
    _safe_log,
    _smoothed,
    _update_markov_chain,
    _validate,
    _viterbi,
)
from regime_detection.hmm._common import _logsumexp as _logsumexp

_LOG_2PI = float(np.log(2.0 * np.pi))


@dataclass(frozen=True)
class GaussianHMM:
    """Fitted parameters. States are ordered by ascending variance of feature 0."""

    startprob: FloatArray
    transmat: FloatArray
    means: FloatArray
    variances: FloatArray
    log_likelihood: float
    n_iter: int
    converged: bool
    n_observations: int

    @property
    def n_states(self) -> int:
        return int(self.means.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.means.shape[1])

    @property
    def n_parameters(self) -> int:
        k, d = self.n_states, self.n_features
        return (k - 1) + k * (k - 1) + 2 * k * d

    @property
    def bic(self) -> float:
        return float(-2.0 * self.log_likelihood + self.n_parameters * np.log(self.n_observations))


def _emission_logprob(
    observations: FloatArray, means: FloatArray, variances: FloatArray
) -> FloatArray:
    diff = observations[:, None, :] - means[None, :, :]
    quad = np.sum(diff**2 / variances[None, :, :], axis=2)
    log_det = np.sum(np.log(variances), axis=1)
    return -0.5 * (observations.shape[1] * _LOG_2PI + log_det[None, :] + quad)  # type: ignore[no-any-return]


def _order(
    startprob: FloatArray, transmat: FloatArray, means: FloatArray, variances: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    order = np.argsort(variances[:, 0], kind="stable")
    return startprob[order], transmat[np.ix_(order, order)], means[order], variances[order]


def _initialize(
    observations: FloatArray, n_states: int, rng: np.random.Generator, variance_floor: float
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    steps, _ = observations.shape
    picks = rng.choice(steps, size=n_states, replace=False)
    means = observations[picks].copy()
    variances = np.tile(np.maximum(observations.var(axis=0), variance_floor), (n_states, 1))
    # Spread initial scales so restarts can separate low- and high-variance states.
    variances = variances * rng.uniform(0.3, 2.0, size=(n_states, 1))
    startprob, transmat = _initial_markov_chain(n_states)
    return startprob, transmat, means, np.maximum(variances, variance_floor)


def _fit_once(
    observations: FloatArray,
    n_states: int,
    rng: np.random.Generator,
    max_iter: int,
    tol: float,
    variance_floor: float,
) -> GaussianHMM:
    steps, _ = observations.shape
    pi, a, means, variances = _initialize(observations, n_states, rng, variance_floor)
    previous = -np.inf
    converged = False
    log_likelihood = -np.inf
    iterations = 0
    for iterations in range(1, max_iter + 1):
        log_b = _emission_logprob(observations, means, variances)
        gamma, xi_sum, log_likelihood = _e_step(log_b, _safe_log(pi), _safe_log(a))
        pi, a = _update_markov_chain(gamma, xi_sum)
        weight = gamma.sum(axis=0)[:, None]
        safe_weight = np.maximum(weight, 1e-12)
        means = gamma.T @ observations / safe_weight
        diff2 = (observations[:, None, :] - means[None, :, :]) ** 2
        variances = np.maximum(np.einsum("tk,tkd->kd", gamma, diff2) / safe_weight, variance_floor)
        if log_likelihood - previous < tol and iterations > 1:
            converged = True
            break
        previous = log_likelihood
    # Score the final parameters so reported likelihood matches the stored model exactly.
    log_b = _emission_logprob(observations, means, variances)
    _, log_likelihood = _forward(log_b, _safe_log(pi), _safe_log(a))
    pi, a, means, variances = _order(pi, a, means, variances)
    return GaussianHMM(pi, a, means, variances, log_likelihood, iterations, converged, steps)


def fit_gaussian_hmm(
    observations: FloatArray,
    n_states: int,
    *,
    n_restarts: int = 10,
    seed: int = 0,
    max_iter: int = 200,
    tol: float = 1e-6,
    variance_floor: float = 1e-8,
) -> GaussianHMM:
    """Fit by multi-restart EM and keep the highest-likelihood solution.

    Deterministic for fixed inputs and seed. Restart ``i`` uses child stream ``i`` of the seed.
    """

    data = _validate(observations)
    if n_states < 1 or n_restarts < 1:
        raise ValueError("n_states and n_restarts must be at least 1")
    if data.shape[0] < max(2 * n_states, 2):
        raise ValueError("too few observations for the requested number of states")
    best: GaussianHMM | None = None
    for stream in np.random.SeedSequence(seed).spawn(n_restarts):
        candidate = _fit_once(
            data, n_states, np.random.default_rng(stream), max_iter, tol, variance_floor
        )
        if best is None or candidate.log_likelihood > best.log_likelihood:
            best = candidate
    assert best is not None
    return best


def select_n_states_by_bic(
    observations: FloatArray,
    candidates: range = range(1, 6),
    **fit_kwargs: float | int,
) -> tuple[GaussianHMM, dict[int, float]]:
    """Fit each candidate state count; return the lowest-BIC model and the BIC table."""

    scores: dict[int, float] = {}
    models: dict[int, GaussianHMM] = {}
    for n_states in candidates:
        model = fit_gaussian_hmm(observations, n_states, **fit_kwargs)  # type: ignore[arg-type]
        models[n_states] = model
        scores[n_states] = model.bic
    winner = min(scores, key=lambda key: scores[key])
    return models[winner], scores


def score(model: GaussianHMM, observations: FloatArray) -> float:
    """Log-likelihood of ``observations`` under fixed parameters (for held-out evaluation)."""

    data = _validate(observations)
    log_b = _emission_logprob(data, model.means, model.variances)
    return _forward(log_b, _safe_log(model.startprob), _safe_log(model.transmat))[1]


def filtered_proba(model: GaussianHMM, observations: FloatArray) -> FloatArray:
    """P(state_t | x_1..x_t): uses no future observations, so safe for point-in-time use."""

    data = _validate(observations)
    log_b = _emission_logprob(data, model.means, model.variances)
    return _filtered(log_b, _safe_log(model.startprob), _safe_log(model.transmat))


def smoothed_proba(model: GaussianHMM, observations: FloatArray) -> FloatArray:
    """P(state_t | x_1..x_T): retrospective; do not feed to anything simulating live use."""

    data = _validate(observations)
    log_b = _emission_logprob(data, model.means, model.variances)
    return _smoothed(log_b, _safe_log(model.startprob), _safe_log(model.transmat))


def viterbi(model: GaussianHMM, observations: FloatArray) -> IntArray:
    """Most likely state path."""

    data = _validate(observations)
    log_b = _emission_logprob(data, model.means, model.variances)
    return _viterbi(log_b, _safe_log(model.startprob), _safe_log(model.transmat))
