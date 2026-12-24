"""Shared Stage 5 contract: parameters, simulation settings and scenario layout.

Units are one trading session. Log-price increments are Gaussian with mean ``log_mean`` and
covariance ``covariance``. In geometric Brownian motion terms the per-session drift is
``mu = log_mean + diag(covariance) / 2``, so ``E[S_t] = S_0 * exp(mu * t)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class MarketParameters:
    """One regime-free market: assets in ``instrument_ids`` order."""

    instrument_ids: tuple[int, ...]
    log_mean: FloatArray
    covariance: FloatArray

    def __post_init__(self) -> None:
        count = len(self.instrument_ids)
        if count == 0 or len(set(self.instrument_ids)) != count:
            raise ValueError("instrument_ids must be nonempty and unique")
        if self.log_mean.shape != (count,) or self.covariance.shape != (count, count):
            raise ValueError("log_mean and covariance must match instrument_ids")
        if not (np.all(np.isfinite(self.log_mean)) and np.all(np.isfinite(self.covariance))):
            raise ValueError("parameters must be finite")
        if not np.allclose(self.covariance, self.covariance.T, rtol=1e-10, atol=0.0):
            raise ValueError("covariance must be symmetric")
        scale = float(np.max(np.diag(self.covariance)))
        if scale <= 0 or np.linalg.eigvalsh(self.covariance)[0] < -1e-10 * scale:
            raise ValueError("covariance must be positive semidefinite with positive variance")


@dataclass(frozen=True)
class RegimeParameters:
    """Markov-switching market. ``regimes[k]`` applies to sessions spent in state ``k``.

    ``initial[k]`` is the probability of state ``k`` at the last observed session (Stage 3 filtered
    probability). The first simulated session's state is drawn from ``initial @ transition``.
    """

    initial: FloatArray
    transition: FloatArray
    regimes: tuple[MarketParameters, ...]

    def __post_init__(self) -> None:
        count = len(self.regimes)
        if count == 0 or self.initial.shape != (count,) or self.transition.shape != (count, count):
            raise ValueError("initial and transition must match the number of regimes")
        if len({item.instrument_ids for item in self.regimes}) != 1:
            raise ValueError("regimes must share the same instruments in the same order")
        for probabilities in (self.initial[None, :], self.transition):
            if not np.all(probabilities >= 0) or not np.allclose(probabilities.sum(axis=1), 1.0):
                raise ValueError("probabilities must be nonnegative and sum to one")

    @property
    def instrument_ids(self) -> tuple[int, ...]:
        return self.regimes[0].instrument_ids


@dataclass(frozen=True)
class SimulationConfig:
    """``n_paths`` counts every path, including antithetic partners, and must then be even."""

    n_paths: int
    n_steps: int
    seed: int
    antithetic: bool = True

    def __post_init__(self) -> None:
        if self.n_paths < 1 or self.n_steps < 1 or self.seed < 0:
            raise ValueError("n_paths and n_steps must be positive and seed nonnegative")
        if self.antithetic and self.n_paths % 2:
            raise ValueError("antithetic sampling needs an even n_paths")


@dataclass(frozen=True)
class ScenarioSet:
    """Simulated log returns, shape ``(n_paths, n_steps, n_assets)``.

    With antithetic sampling, paths ``i`` and ``i + n_paths / 2`` are partners. ``regimes`` holds
    the simulated state of each path and session, or None for a regime-free simulation.
    """

    instrument_ids: tuple[int, ...]
    log_returns: FloatArray
    config: SimulationConfig
    regimes: IntArray | None = None

    def __post_init__(self) -> None:
        expected = (self.config.n_paths, self.config.n_steps, len(self.instrument_ids))
        if self.log_returns.shape != expected:
            raise ValueError("log_returns must be (n_paths, n_steps, n_assets)")
        if self.regimes is not None and self.regimes.shape != expected[:2]:
            raise ValueError("regimes must be (n_paths, n_steps)")

    def terminal_returns(self) -> FloatArray:
        """Simple return of each asset over the whole horizon, shape ``(n_paths, n_assets)``."""

        return np.asarray(np.expm1(self.log_returns.sum(axis=1)), dtype=np.float64)
