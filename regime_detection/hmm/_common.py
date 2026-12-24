"""Emission-agnostic HMM recursions shared by every emission family.

Each function takes per-state emission log-densities ``log_b`` of shape (time, states) and the
log start/transition probabilities, so an emission family only supplies ``log_b`` and its own
M-step. Everything runs in log space.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

_MIN_LOG = -1e300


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


def _initial_markov_chain(n_states: int) -> tuple[FloatArray, FloatArray]:
    """Uniform start probabilities and a sticky (0.9 diagonal) transition matrix."""

    stay = 0.9
    transmat = np.full((n_states, n_states), (1.0 - stay) / max(n_states - 1, 1))
    np.fill_diagonal(transmat, stay if n_states > 1 else 1.0)
    startprob = np.full(n_states, 1.0 / n_states)
    return startprob, transmat


def _e_step(
    log_b: FloatArray, log_pi: FloatArray, log_a: FloatArray
) -> tuple[FloatArray, FloatArray, float]:
    """State posteriors (time, states), expected transition counts and the log-likelihood."""

    steps, n_states = log_b.shape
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
    return gamma, xi_sum, log_likelihood


def _update_markov_chain(gamma: FloatArray, xi_sum: FloatArray) -> tuple[FloatArray, FloatArray]:
    """M-step for the start and transition probabilities; empty rows fall back to uniform."""

    n_states = gamma.shape[1]
    pi = gamma[0] / gamma[0].sum()
    row = xi_sum.sum(axis=1, keepdims=True)
    a = np.where(row > 0, xi_sum / np.where(row > 0, row, 1.0), 1.0 / n_states)
    return pi, a


def _filtered(log_b: FloatArray, log_pi: FloatArray, log_a: FloatArray) -> FloatArray:
    alpha, _ = _forward(log_b, log_pi, log_a)
    return np.exp(alpha - _logsumexp(alpha, axis=1)[:, None])


def _smoothed(log_b: FloatArray, log_pi: FloatArray, log_a: FloatArray) -> FloatArray:
    alpha, total = _forward(log_b, log_pi, log_a)
    beta = _backward(log_b, log_a)
    return np.exp(alpha + beta - total)


def _viterbi(log_b: FloatArray, log_pi: FloatArray, log_a: FloatArray) -> IntArray:
    steps, states = log_b.shape
    delta = np.empty((steps, states))
    back = np.zeros((steps, states), dtype=np.int64)
    delta[0] = log_pi + log_b[0]
    for t in range(1, steps):
        scores = delta[t - 1][:, None] + log_a
        back[t] = np.argmax(scores, axis=0)
        delta[t] = np.max(scores, axis=0) + log_b[t]
    path = np.empty(steps, dtype=np.int64)
    path[-1] = int(np.argmax(delta[-1]))
    for t in range(steps - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]
    return path
