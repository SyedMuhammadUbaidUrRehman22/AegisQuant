"""Deterministic diagonal-covariance Gaussian HMM (Baum-Welch, Viterbi, BIC).

Pure numpy; no database or service imports. All recursions run in log space. Smoothed posteriors
use the whole sequence and are for research diagnostics only; ``filtered_proba`` conditions each
step on past observations alone and is the point-in-time-safe signal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

_LOG_2PI = float(np.log(2.0 * np.pi))
_MIN_LOG = -1e300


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


def _logsumexp(values: FloatArray, axis: int) -> FloatArray:
    peak = np.max(values, axis=axis, keepdims=True)
    peak = np.where(np.isfinite(peak), peak, 0.0)
    total = np.log(np.sum(np.exp(values - peak), axis=axis, keepdims=True)) + peak
    return np.squeeze(total, axis=axis)


def _safe_log(values: FloatArray) -> FloatArray:
    with np.errstate(divide="ignore"):
        return np.maximum(np.log(values), _MIN_LOG)


def _validate(observations: FloatArray) -> FloatArray:
    array = np.asarray(observations, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("observations must be a 2-D (time, features) array")
    if not np.all(np.isfinite(array)):
        raise ValueError("observations must be finite; handle missing values upstream")
    return array


def _emission_logprob(
    observations: FloatArray, means: FloatArray, variances: FloatArray
) -> FloatArray:
    diff = observations[:, None, :] - means[None, :, :]
    quad = np.sum(diff**2 / variances[None, :, :], axis=2)
    log_det = np.sum(np.log(variances), axis=1)
    return -0.5 * (observations.shape[1] * _LOG_2PI + log_det[None, :] + quad)  # type: ignore[no-any-return]


def _forward(log_b: FloatArray, log_pi: FloatArray, log_a: FloatArray) -> tuple[FloatArray, float]:
    steps, states = log_b.shape
    alpha = np.empty((steps, states))
    transmat = np.exp(log_a)
    alpha[0] = log_pi + log_b[0]
    for t in range(1, steps):
        peak = alpha[t - 1].max()
        alpha[t] = _safe_log(np.exp(alpha[t - 1] - peak) @ transmat) + peak + log_b[t]
    return alpha, float(_logsumexp(alpha[-1], axis=0))


def _backward(log_b: FloatArray, log_a: FloatArray) -> FloatArray:
    steps, states = log_b.shape
    beta = np.zeros((steps, states))
    transmat = np.exp(log_a)
    for t in range(steps - 2, -1, -1):
        nxt = log_b[t + 1] + beta[t + 1]
        peak = nxt.max()
        beta[t] = _safe_log(transmat @ np.exp(nxt - peak)) + peak
    return beta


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
    stay = 0.9
    transmat = np.full((n_states, n_states), (1.0 - stay) / max(n_states - 1, 1))
    np.fill_diagonal(transmat, stay if n_states > 1 else 1.0)
    startprob = np.full(n_states, 1.0 / n_states)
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
        log_pi, log_a = _safe_log(pi), _safe_log(a)
        alpha, log_likelihood = _forward(log_b, log_pi, log_a)
        beta = _backward(log_b, log_a)
        gamma = np.exp(alpha + beta - log_likelihood)
        if steps > 1:
            log_xi = (
                alpha[:-1, :, None] + log_a[None] + (log_b[1:] + beta[1:])[:, None, :]
            ) - log_likelihood
            xi_sum = np.exp(_logsumexp(log_xi, axis=0))
        else:
            xi_sum = np.zeros((n_states, n_states))
        pi = gamma[0] / gamma[0].sum()
        row = xi_sum.sum(axis=1, keepdims=True)
        a = np.where(row > 0, xi_sum / np.where(row > 0, row, 1.0), 1.0 / n_states)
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
    alpha, _ = _forward(log_b, _safe_log(model.startprob), _safe_log(model.transmat))
    return np.exp(alpha - _logsumexp(alpha, axis=1)[:, None])


def smoothed_proba(model: GaussianHMM, observations: FloatArray) -> FloatArray:
    """P(state_t | x_1..x_T): retrospective; do not feed to anything simulating live use."""

    data = _validate(observations)
    log_b = _emission_logprob(data, model.means, model.variances)
    log_a = _safe_log(model.transmat)
    alpha, total = _forward(log_b, _safe_log(model.startprob), log_a)
    beta = _backward(log_b, log_a)
    return np.exp(alpha + beta - total)


def viterbi(model: GaussianHMM, observations: FloatArray) -> IntArray:
    """Most likely state path."""

    data = _validate(observations)
    log_b = _emission_logprob(data, model.means, model.variances)
    log_a = _safe_log(model.transmat)
    steps, states = log_b.shape
    delta = np.empty((steps, states))
    back = np.zeros((steps, states), dtype=np.int64)
    delta[0] = _safe_log(model.startprob) + log_b[0]
    for t in range(1, steps):
        scores = delta[t - 1][:, None] + log_a
        back[t] = np.argmax(scores, axis=0)
        delta[t] = np.max(scores, axis=0) + log_b[t]
    path = np.empty(steps, dtype=np.int64)
    path[-1] = int(np.argmax(delta[-1]))
    for t in range(steps - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]
    return path
