"""Shared Stage 4 contract: the predeclared task, sample layout, folds and forecaster interface.

Predeclared task, fixed before any model was evaluated: at the close of session ``t``, forecast
``log(sqrt(252 * mean(r[t+1..t+H]^2)))``, the log annualized root-mean-square of the next ``H``
adjusted daily log returns, with ``H = 5``. The primary metric is mean squared error on that target
over held-out rolling-origin folds. A model is promoted only if it beats both the persistence and
the linear baseline on that metric.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
TimeArray = NDArray[np.datetime64]

TARGET_NAME = "log_rms_volatility"
TARGET_HORIZON_SESSIONS = 5


@dataclass(frozen=True)
class WindowedDataset:
    """Samples sorted by ``(origin, instrument_id)``.

    ``windows[i]`` is ``(sequence_length, n_features)``, oldest row first, ending at ``origins[i]``.
    ``label_ends[i]`` is the last session used by ``targets[i]``. ``persistence[i]`` is the trailing
    ``H``-session value of the target quantity at the origin. Times are UTC ``datetime64[ns]``.
    Windows are unscaled: each forecaster scales with its own training rows only.
    """

    windows: FloatArray
    targets: FloatArray
    persistence: FloatArray
    instrument_ids: IntArray
    origins: TimeArray
    label_ends: TimeArray
    feature_names: tuple[str, ...]

    def __post_init__(self) -> None:
        count = self.windows.shape[0]
        if self.windows.ndim != 3 or self.windows.shape[2] != len(self.feature_names):
            raise ValueError("windows must be (samples, sequence_length, features)")
        columns = (
            self.targets,
            self.persistence,
            self.instrument_ids,
            self.origins,
            self.label_ends,
        )
        if any(column.shape != (count,) for column in columns):
            raise ValueError("per-sample arrays must align with windows")
        numeric = (self.windows, self.targets, self.persistence)
        if not all(np.all(np.isfinite(values)) for values in numeric):
            raise ValueError("dataset values must be finite")
        if np.any(self.label_ends <= self.origins):
            raise ValueError("labels must end after their origin")

    def __len__(self) -> int:
        return int(self.windows.shape[0])

    def take(self, indices: IntArray) -> WindowedDataset:
        return WindowedDataset(
            self.windows[indices],
            self.targets[indices],
            self.persistence[indices],
            self.instrument_ids[indices],
            self.origins[indices],
            self.label_ends[indices],
            self.feature_names,
        )


@dataclass(frozen=True)
class Fold:
    """Sample indices of one purged rolling-origin fold: train, then validation, then test."""

    number: int
    train: IntArray
    validation: IntArray
    test: IntArray


class Forecaster(Protocol):
    """A model the evaluation harness can fit per fold and score."""

    @property
    def name(self) -> str: ...

    def fit(self, train: WindowedDataset, validation: WindowedDataset) -> None:
        """Fit from scratch; use validation only for early stopping or hyperparameters."""

    def predict(self, windows: WindowedDataset) -> FloatArray:
        """Return one forecast per sample; must not read ``targets`` or ``label_ends``."""
