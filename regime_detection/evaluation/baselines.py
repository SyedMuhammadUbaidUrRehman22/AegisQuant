"""Persistence-aware held-out baseline for regime models.

The one-state HMM baseline treats rows as iid, so any model with memory beats it on a persistent
feature such as rolling volatility. A first-order vector autoregression has that memory but no
regimes, which makes it the fairer comparison.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from regime_detection.evaluation.stability import standardize_train
from regime_detection.hmm.gaussian import FloatArray

_VARIANCE_FLOOR = 1e-8


def var1_predictive_ll(
    observations: FloatArray, schedule: Sequence[tuple[int, int]]
) -> tuple[float, ...]:
    """Held-out log-likelihood per observation of a Gaussian VAR(1) on each ``(train, test)`` fold.

    Coefficients (least squares) and diagonal residual variances use training rows only. Each test
    row is scored one step ahead given the row before it. Rows are standardized with training
    statistics, as in ``rolling_origin_evaluate``, so values share units with its results.
    """

    data = np.asarray(observations, dtype=np.float64)
    if data.ndim != 2 or not np.all(np.isfinite(data)):
        raise ValueError("observations must be a finite 2-D array")
    results: list[float] = []
    for train_end, test_end in schedule:
        if not data.shape[1] + 2 < train_end < test_end <= data.shape[0]:
            raise ValueError("each fold needs enough training rows and train < test <= rows")
        mean, std = standardize_train(data[:train_end])
        scaled = (data[:test_end] - mean) / std
        design = np.column_stack([np.ones(test_end - 1), scaled[:-1]])
        target = scaled[1:]
        split = train_end - 1
        coefficients = np.linalg.lstsq(design[:split], target[:split], rcond=None)[0]
        residuals = target - design @ coefficients
        variance = np.maximum(np.mean(residuals[:split] ** 2, axis=0), _VARIANCE_FLOOR)
        densities = -0.5 * (np.log(2 * np.pi * variance) + residuals[split:] ** 2 / variance)
        results.append(float(densities.sum(axis=1).mean()))
    return tuple(results)
