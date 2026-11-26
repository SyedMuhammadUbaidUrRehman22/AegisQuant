"""Rolling-origin held-out evaluation of HMM state counts against a one-state baseline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from regime_detection.hmm.gaussian import FloatArray, filtered_proba, fit_gaussian_hmm, score


@dataclass(frozen=True)
class FoldResult:
    train_end: int
    test_end: int
    predictive_ll_per_obs: dict[int, float]
    test_occupancy: dict[int, FloatArray]

    def gain_over_baseline(self, n_states: int) -> float:
        return self.predictive_ll_per_obs[n_states] - self.predictive_ll_per_obs[1]


@dataclass(frozen=True)
class RollingEvaluation:
    folds: tuple[FoldResult, ...]

    def mean_gain(self, n_states: int) -> float:
        return float(np.mean([fold.gain_over_baseline(n_states) for fold in self.folds]))

    def improved_fraction(self, n_states: int) -> float:
        return float(np.mean([fold.gain_over_baseline(n_states) > 0 for fold in self.folds]))


def rolling_origin_evaluate(
    observations: FloatArray,
    state_counts: tuple[int, ...] = (2, 3),
    *,
    initial_train: int,
    test_size: int,
    step: int | None = None,
    n_restarts: int = 3,
    seed: int = 0,
    max_iter: int = 100,
    tol: float = 1e-4,
) -> RollingEvaluation:
    """Expanding-window evaluation; each fold fits only on rows before its test block.

    Standardization statistics come from the training rows only. Predictive log-likelihood is
    ``log p(train + test) - log p(train)`` under the fixed training parameters, so the test block
    is scored conditional on its history rather than as a fresh sequence. A one-state baseline is
    always fit. Occupancy is the mean filtered (past-only) probability over the test block.
    """

    data = np.asarray(observations, dtype=np.float64)
    if data.ndim != 2 or not np.all(np.isfinite(data)):
        raise ValueError("observations must be a finite 2-D array")
    if initial_train < 2 or test_size < 1 or (step is not None and step < 1):
        raise ValueError("initial_train must be >= 2; test_size and step must be >= 1")
    advance = step or test_size
    counts = tuple(sorted(set(state_counts) | {1}))
    folds: list[FoldResult] = []
    train_end = initial_train
    while train_end + test_size <= data.shape[0]:
        train = data[:train_end]
        mean, std = train.mean(axis=0), np.maximum(train.std(axis=0), 1e-12)
        scaled_train = (train - mean) / std
        scaled_window = (data[: train_end + test_size] - mean) / std
        lls: dict[int, float] = {}
        occupancy: dict[int, FloatArray] = {}
        for n_states in counts:
            model = fit_gaussian_hmm(
                scaled_train, n_states, n_restarts=n_restarts, seed=seed, max_iter=max_iter, tol=tol
            )
            gain = score(model, scaled_window) - score(model, scaled_train)
            lls[n_states] = gain / test_size
            occupancy[n_states] = filtered_proba(model, scaled_window)[train_end:].mean(axis=0)
        folds.append(FoldResult(train_end, train_end + test_size, lls, occupancy))
        train_end += advance
    if not folds:
        raise ValueError("series too short for one train/test fold")
    return RollingEvaluation(tuple(folds))
