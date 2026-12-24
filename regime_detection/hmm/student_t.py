"""Deterministic diagonal-scale multivariate Student-t HMM (EM/ECME, Viterbi, BIC).

State ``k`` emits ``x_t ~ t_d(means[k], diag(scales[k]), dofs[k])``: a Gaussian whose precision is
multiplied by a latent weight ``u ~ Gamma(dof/2, rate=dof/2)`` shared by every feature of the
observation (Peel & McLachlan, 2000). One weight per observation, rather than independent
per-feature t's, keeps the location/scale update in closed form, adds only one tail parameter per
state, and treats an outlying day as outlying in all features at once. The cost is one tail weight
per state, so features with very different kurtosis must share it.

Fitting is EM over the hidden states. The E-step is the shared forward/backward pass. The M-step
increases each state's posterior-weighted t log-likelihood ``sum_t gamma_tk log t(x_t | state k)``
with a few ECME cycles (Liu & Rubin, 1995): one EM step over the latent weights for locations and
scales (closed form, given ``E[u]``), then dof by a bounded golden-section search on that same
weighted log-likelihood, keeping the previous dof unless a candidate is strictly better. Every
cycle raises the M-step objective, so this is a generalized EM and the observed log-likelihood never
decreases (up to floating-point noise). The dof step deliberately avoids the textbook ECM update on
the complete-data function (``E[log u]``, a digamma root). On 1,000 synthetic Gaussian-regime
rows that update had moved dof only from 10 to about 21 and 31 after 100 iterations, unconverged
and below the Gaussian fit's likelihood; this search converged (tol 1e-6) in 11 iterations, with
one state at ``DOF_MAX`` and the other near 58, to within 0.12 nats of it.

Degrees of freedom are confined to ``[DOF_MIN, DOF_MAX]``. The lower bound keeps every state's
variance finite, which the canonical state order needs. Above ``DOF_MAX`` a t is practically
Gaussian at daily sample sizes (excess kurtosis ``6 / (dof - 4)`` is 0.03) while the likelihood is
nearly flat in dof, so the cap stops an unidentified drift toward infinity. Scales are floored like
Gaussian variances.

States are ordered by ascending implied variance of feature 0, ``scale * dof / (dof - 2)``, the
same rule as the Gaussian model. Restarts start from the Gaussian initialization for the same seed,
so family comparisons differ only in the emission model. Smoothed posteriors use the whole sequence
and are research-only; ``filtered_proba`` is the point-in-time-safe signal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from regime_detection.hmm._common import (
    FloatArray,
    IntArray,
    _e_step,
    _filtered,
    _forward,
    _safe_log,
    _smoothed,
    _update_markov_chain,
    _validate,
    _viterbi,
)
from regime_detection.hmm.gaussian import _initialize

DOF_MIN = 2.1
DOF_MAX = 200.0

_DOF_START = 10.0
_DOF_SEARCH_STEPS = 40  # golden-section on log dof; final bracket below 1e-8 wide
_GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0
_M_STEP_CYCLES = 3  # measured: fewest EM iterations per second on synthetic regimes
_M_STEP_TOL = 1e-9
_MIN_OCCUPANCY = 1e-8


@dataclass(frozen=True)
class StudentTHMM:
    """Fitted parameters. States are ordered by ascending implied variance of feature 0.

    ``means`` are the state locations (equal to the means because ``dofs > 2``). ``scales`` is the
    diagonal of each state's scale matrix in squared units, the analogue of
    ``GaussianHMM.variances``; the implied emission variances are ``variances``.
    """

    startprob: FloatArray
    transmat: FloatArray
    means: FloatArray
    scales: FloatArray
    dofs: FloatArray
    log_likelihood: float
    n_iter: int
    converged: bool
    n_observations: int

    def __post_init__(self) -> None:
        k, d = self.means.shape
        if self.scales.shape != (k, d) or self.dofs.shape != (k,):
            raise ValueError("scales must be (states, features) and dofs (states,)")
        if self.startprob.shape != (k,) or self.transmat.shape != (k, k):
            raise ValueError("startprob must be (states,) and transmat (states, states)")
        if not (
            np.all(self.scales > 0) and np.all(self.dofs > 2) and np.all(np.isfinite(self.dofs))
        ):
            raise ValueError("scales must be positive and dofs finite and above 2")

    @property
    def n_states(self) -> int:
        return int(self.means.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.means.shape[1])

    @property
    def n_parameters(self) -> int:
        """Free parameters for BIC; each state's dof counts even when it sits on a bound."""

        k, d = self.n_states, self.n_features
        return (k - 1) + k * (k - 1) + 2 * k * d + k

    @property
    def bic(self) -> float:
        return float(-2.0 * self.log_likelihood + self.n_parameters * np.log(self.n_observations))

    @property
    def variances(self) -> FloatArray:
        """Implied per-feature emission variances, ``scales * dof / (dof - 2)``."""

        return self.scales * (self.dofs / (self.dofs - 2.0))[:, None]


def _lgamma(values: FloatArray) -> FloatArray:
    return np.array([math.lgamma(float(value)) for value in values], dtype=np.float64)


def _mahalanobis(observations: FloatArray, means: FloatArray, scales: FloatArray) -> FloatArray:
    diff = observations[:, None, :] - means[None, :, :]
    return np.sum(diff**2 / scales[None, :, :], axis=2)


def _emission_from_mahalanobis(
    delta: FloatArray, scales: FloatArray, dofs: FloatArray, n_features: int
) -> FloatArray:
    half = 0.5 * (dofs + n_features)
    log_norm = (
        _lgamma(half)
        - _lgamma(0.5 * dofs)
        - 0.5 * n_features * np.log(np.pi * dofs)
        - 0.5 * np.sum(np.log(scales), axis=1)
    )
    return log_norm[None, :] - half[None, :] * np.log1p(delta / dofs[None, :])


def _emission_logprob(
    observations: FloatArray, means: FloatArray, scales: FloatArray, dofs: FloatArray
) -> FloatArray:
    delta = _mahalanobis(observations, means, scales)
    return _emission_from_mahalanobis(delta, scales, dofs, observations.shape[1])


def _dof_objective(
    gamma: FloatArray, delta: FloatArray, mass: float, dof: float, n_features: int
) -> float:
    """One state's weighted t log-likelihood in dof, dropping terms that do not involve dof."""

    half = 0.5 * (dof + n_features)
    log_norm = math.lgamma(half) - math.lgamma(0.5 * dof) - 0.5 * n_features * math.log(dof)
    return mass * log_norm - half * float(gamma @ np.log1p(delta / dof))


def _update_dof(
    gamma: FloatArray,
    delta: FloatArray,
    dof: float,
    low: float,
    high: float,
    n_features: int,
) -> float:
    """Best of the golden-section optimum on log dof, both bounds and the current dof.

    The current dof wins ties, so the weighted log-likelihood can never decrease even where it is
    not unimodal in dof.
    """

    mass = float(gamma.sum())

    def objective(log_dof: float) -> float:
        return _dof_objective(gamma, delta, mass, math.exp(log_dof), n_features)

    lower, upper = math.log(low), math.log(high)
    left, right = upper - _GOLDEN * (upper - lower), lower + _GOLDEN * (upper - lower)
    f_left, f_right = objective(left), objective(right)
    for _ in range(_DOF_SEARCH_STEPS):
        if f_left >= f_right:
            upper, right, f_right = right, left, f_left
            left = upper - _GOLDEN * (upper - lower)
            f_left = objective(left)
        else:
            lower, left, f_left = left, right, f_right
            right = lower + _GOLDEN * (upper - lower)
            f_right = objective(right)
    best_value, best = objective(math.log(dof)), dof
    for value, candidate in (
        (f_left, math.exp(left)),
        (f_right, math.exp(right)),
        (objective(math.log(low)), low),
        (objective(math.log(high)), high),
    ):
        if value > best_value:
            best_value, best = value, candidate
    return best


def _m_step_emissions(
    observations: FloatArray,
    gamma: FloatArray,
    means: FloatArray,
    scales: FloatArray,
    dofs: FloatArray,
    scale_floor: float,
    dof_bounds: tuple[float, float],
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Raise every state's weighted t log-likelihood with ECME cycles (see the module docstring)."""

    n_features = observations.shape[1]
    low, high = dof_bounds
    occupancy = gamma.sum(axis=0)
    active = occupancy > _MIN_OCCUPANCY
    delta = _mahalanobis(observations, means, scales)
    previous = -np.inf
    for _ in range(_M_STEP_CYCLES):
        # EM step over the latent weights: E[u | x, state] = (dof + d) / (dof + delta).
        weighted = gamma * ((dofs + n_features)[None, :] / (dofs[None, :] + delta))
        means = weighted.T @ observations / np.maximum(weighted.sum(axis=0), 1e-12)[:, None]
        diff2 = (observations[:, None, :] - means[None, :, :]) ** 2
        scales = np.maximum(
            np.einsum("tk,tkd->kd", weighted, diff2) / np.maximum(occupancy, 1e-12)[:, None],
            scale_floor,
        )
        delta = _mahalanobis(observations, means, scales)
        # A state with no posterior mass keeps its dof; its term carries no information.
        dofs = np.array(
            [
                _update_dof(gamma[:, k], delta[:, k], float(dofs[k]), low, high, n_features)
                if active[k]
                else float(dofs[k])
                for k in range(dofs.size)
            ]
        )
        objective = float(
            np.sum(gamma * _emission_from_mahalanobis(delta, scales, dofs, n_features))
        )
        if objective - previous < _M_STEP_TOL:
            break
        previous = objective
    return means, scales, dofs


def _order(
    startprob: FloatArray,
    transmat: FloatArray,
    means: FloatArray,
    scales: FloatArray,
    dofs: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    order = np.argsort(scales[:, 0] * dofs / (dofs - 2.0), kind="stable")
    return (
        startprob[order],
        transmat[np.ix_(order, order)],
        means[order],
        scales[order],
        dofs[order],
    )


def _fit_once(
    observations: FloatArray,
    n_states: int,
    rng: np.random.Generator,
    max_iter: int,
    tol: float,
    scale_floor: float,
    dof_bounds: tuple[float, float],
    trace: list[float] | None = None,
) -> StudentTHMM | None:
    """One EM run; ``None`` if it ended with non-finite parameters or likelihood (e.g. overflow)."""

    steps, _ = observations.shape
    low, high = dof_bounds
    pi, a, means, scales = _initialize(observations, n_states, rng, scale_floor)
    dofs = np.full(n_states, min(max(_DOF_START, low), high))
    previous = -np.inf
    converged = False
    log_likelihood = -np.inf
    iterations = 0
    for iterations in range(1, max_iter + 1):
        log_b = _emission_logprob(observations, means, scales, dofs)
        gamma, xi_sum, log_likelihood = _e_step(log_b, _safe_log(pi), _safe_log(a))
        if trace is not None:
            trace.append(log_likelihood)
        pi, a = _update_markov_chain(gamma, xi_sum)
        means, scales, dofs = _m_step_emissions(
            observations, gamma, means, scales, dofs, scale_floor, dof_bounds
        )
        if log_likelihood - previous < tol and iterations > 1:
            converged = True
            break
        previous = log_likelihood
    # Score the final parameters so reported likelihood matches the stored model exactly.
    log_b = _emission_logprob(observations, means, scales, dofs)
    _, log_likelihood = _forward(log_b, _safe_log(pi), _safe_log(a))
    parameters = (pi, a, means, scales, dofs)
    if not (np.isfinite(log_likelihood) and all(np.all(np.isfinite(p)) for p in parameters)):
        return None
    pi, a, means, scales, dofs = _order(*parameters)
    return StudentTHMM(pi, a, means, scales, dofs, log_likelihood, iterations, converged, steps)


def _check_dof_bounds(dof_bounds: tuple[float, float]) -> tuple[float, float]:
    low, high = (float(value) for value in dof_bounds)
    if not (math.isfinite(low) and math.isfinite(high) and 2.0 < low < high):
        raise ValueError("dof_bounds must be finite with 2 < low < high")
    return low, high


def fit_student_t_hmm(
    observations: FloatArray,
    n_states: int,
    *,
    n_restarts: int = 10,
    seed: int = 0,
    max_iter: int = 200,
    tol: float = 1e-6,
    scale_floor: float = 1e-8,
    dof_bounds: tuple[float, float] = (DOF_MIN, DOF_MAX),
) -> StudentTHMM:
    """Fit by multi-restart EM and keep the highest-likelihood solution.

    Deterministic for fixed inputs and seed. Restart ``i`` uses child stream ``i`` of the seed and
    starts from the same locations and scales as the matching Gaussian restart, with every state's
    dof at 10 (clipped into ``dof_bounds``). Restarts that end with a non-finite likelihood or
    parameters (float overflow on badly scaled data) are discarded; if all do, this raises.
    """

    data = _validate(observations)
    if n_states < 1 or n_restarts < 1:
        raise ValueError("n_states and n_restarts must be at least 1")
    if data.shape[0] < max(2 * n_states, 2):
        raise ValueError("too few observations for the requested number of states")
    if not (math.isfinite(scale_floor) and scale_floor > 0):
        raise ValueError("scale_floor must be positive and finite")
    bounds = _check_dof_bounds(dof_bounds)
    best: StudentTHMM | None = None
    for stream in np.random.SeedSequence(seed).spawn(n_restarts):
        candidate = _fit_once(
            data, n_states, np.random.default_rng(stream), max_iter, tol, scale_floor, bounds
        )
        if candidate is not None and (
            best is None or candidate.log_likelihood > best.log_likelihood
        ):
            best = candidate
    if best is None:
        raise ValueError("no restart reached a finite log-likelihood; rescale the observations")
    return best


def select_n_states_by_bic(
    observations: FloatArray,
    candidates: range = range(1, 6),
    *,
    n_restarts: int = 10,
    seed: int = 0,
    max_iter: int = 200,
    tol: float = 1e-6,
    scale_floor: float = 1e-8,
    dof_bounds: tuple[float, float] = (DOF_MIN, DOF_MAX),
) -> tuple[StudentTHMM, dict[int, float]]:
    """Fit each candidate state count; return the lowest-BIC model and the BIC table."""

    scores: dict[int, float] = {}
    models: dict[int, StudentTHMM] = {}
    for n_states in candidates:
        model = fit_student_t_hmm(
            observations,
            n_states,
            n_restarts=n_restarts,
            seed=seed,
            max_iter=max_iter,
            tol=tol,
            scale_floor=scale_floor,
            dof_bounds=dof_bounds,
        )
        models[n_states] = model
        scores[n_states] = model.bic
    winner = min(scores, key=lambda key: scores[key])
    return models[winner], scores


def _log_emissions(model: StudentTHMM, observations: FloatArray) -> FloatArray:
    return _emission_logprob(_validate(observations), model.means, model.scales, model.dofs)


def score(model: StudentTHMM, observations: FloatArray) -> float:
    """Log-likelihood of ``observations`` under fixed parameters (for held-out evaluation)."""

    log_b = _log_emissions(model, observations)
    return _forward(log_b, _safe_log(model.startprob), _safe_log(model.transmat))[1]


def filtered_proba(model: StudentTHMM, observations: FloatArray) -> FloatArray:
    """P(state_t | x_1..x_t): uses no future observations, so safe for point-in-time use."""

    log_b = _log_emissions(model, observations)
    return _filtered(log_b, _safe_log(model.startprob), _safe_log(model.transmat))


def smoothed_proba(model: StudentTHMM, observations: FloatArray) -> FloatArray:
    """P(state_t | x_1..x_T): retrospective; do not feed to anything simulating live use."""

    log_b = _log_emissions(model, observations)
    return _smoothed(log_b, _safe_log(model.startprob), _safe_log(model.transmat))


def viterbi(model: StudentTHMM, observations: FloatArray) -> IntArray:
    """Most likely state path."""

    log_b = _log_emissions(model, observations)
    return _viterbi(log_b, _safe_log(model.startprob), _safe_log(model.transmat))
