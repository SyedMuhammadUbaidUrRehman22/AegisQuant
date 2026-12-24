"""Persistence, training-mean and ridge baselines implementing the ``Forecaster`` protocol."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from representation_learning.contracts import FloatArray, WindowedDataset

DEFAULT_ALPHAS: tuple[float, ...] = tuple(10.0**power for power in range(-6, 3))
# A column whose spread is at rounding level relative to its magnitude carries no information.
_CONSTANT_TOLERANCE = 1e-12


class PersistenceForecaster:
    """Forecast the trailing ``H``-session value of the target quantity."""

    name = "persistence"

    def fit(self, train: WindowedDataset, validation: WindowedDataset) -> None:
        del train, validation

    def predict(self, windows: WindowedDataset) -> FloatArray:
        return windows.persistence.copy()


class TrainingMeanForecaster:
    """Forecast the mean training target, pooled over instruments."""

    name = "training_mean"

    def __init__(self) -> None:
        self._mean: float | None = None

    def fit(self, train: WindowedDataset, validation: WindowedDataset) -> None:
        del validation
        self._mean = float(train.targets.mean())

    def predict(self, windows: WindowedDataset) -> FloatArray:
        if self._mean is None:
            raise RuntimeError("fit must be called before predict")
        return np.full(len(windows), self._mean, dtype=np.float64)


class RidgeForecaster:
    """Ridge regression on the flattened window plus the persistence value.

    Minimizes ``mean((y - b - Zw)^2) + alpha * |w|^2`` with an unpenalized intercept, where ``Z`` is
    standardized with training rows only. ``alpha`` minimizes validation MSE (ties prefer stronger
    shrinkage); the model is not refitted on validation rows. Columns that are constant in
    training, such as SPY's correlation with itself, get zero weight.
    """

    name = "ridge"

    def __init__(self, alphas: Sequence[float] = DEFAULT_ALPHAS) -> None:
        self._alphas = tuple(sorted(set(alphas), reverse=True))
        if not self._alphas or not all(0 < alpha < np.inf for alpha in self._alphas):
            raise ValueError("alphas must be nonempty, positive and finite")
        self.alpha: float | None = None
        self._center: FloatArray | None = None
        self._weights: FloatArray | None = None
        self._intercept = 0.0

    @staticmethod
    def _design(windows: WindowedDataset) -> FloatArray:
        flat = windows.windows.reshape(len(windows), -1)
        return np.column_stack((flat, windows.persistence))

    def fit(self, train: WindowedDataset, validation: WindowedDataset) -> None:
        design = self._design(train)
        center, spread = design.mean(axis=0), design.std(axis=0)
        varies = spread > _CONSTANT_TOLERANCE * np.maximum(1.0, np.abs(center))
        inverse_scale = np.zeros_like(spread)
        inverse_scale[varies] = 1.0 / spread[varies]
        scaled = (design - center) * inverse_scale
        intercept = float(train.targets.mean())
        eigenvalues, vectors = np.linalg.eigh(scaled.T @ scaled / len(train))
        eigenvalues = np.maximum(eigenvalues, 0.0)
        projected = vectors.T @ (scaled.T @ (train.targets - intercept) / len(train))

        held_out = self._design(validation) - center
        best_mse = np.inf
        for alpha in self._alphas:
            weights = vectors @ (projected / (eigenvalues + alpha)) * inverse_scale
            mse = float(np.mean((intercept + held_out @ weights - validation.targets) ** 2))
            if mse < best_mse:
                best_mse, self.alpha, self._weights = mse, alpha, weights
        if not np.isfinite(best_mse):
            raise ValueError("ridge validation error is not finite")
        self._center, self._intercept = center, intercept

    def predict(self, windows: WindowedDataset) -> FloatArray:
        if self._weights is None or self._center is None:
            raise RuntimeError("fit must be called before predict")
        predictions = self._intercept + (self._design(windows) - self._center) @ self._weights
        return np.asarray(predictions, dtype=np.float64)
