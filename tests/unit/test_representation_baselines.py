"""Persistence, training-mean and ridge baselines."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from representation_learning.contracts import Forecaster, WindowedDataset
from representation_learning.models.baselines import (
    LogLinearForecaster,
    PersistenceForecaster,
    RidgeForecaster,
    TrainingMeanForecaster,
)


def linear_data(count: int, seed: int, noise: float = 0.0) -> WindowedDataset:
    """Targets linear in two window cells and persistence; the third feature is constant."""

    rng = np.random.default_rng(seed)
    windows = rng.standard_normal((count, 4, 3)) * [1.0, 50.0, 1.0]
    windows[:, :, 2] = 1.0
    persistence = rng.standard_normal(count)
    targets = 3.0 + 0.5 * windows[:, 0, 0] - 0.02 * windows[:, 3, 1] + 0.7 * persistence
    origins = np.datetime64("2020-01-01", "ns") + np.arange(count) * np.timedelta64(1, "D")
    return WindowedDataset(
        windows=windows,
        targets=targets + noise * rng.standard_normal(count),
        persistence=persistence,
        instrument_ids=np.ones(count, dtype=np.int64),
        origins=origins,
        label_ends=origins + np.timedelta64(5, "D"),
        feature_names=("a", "b", "constant"),
    )


def test_persistence_and_training_mean() -> None:
    train, test = linear_data(30, 0), linear_data(10, 1)
    persistence, mean = PersistenceForecaster(), TrainingMeanForecaster()
    persistence.fit(train, test)
    mean.fit(train, test)
    np.testing.assert_array_equal(persistence.predict(test), test.persistence)
    np.testing.assert_allclose(mean.predict(test), np.full(10, train.targets.mean()))


def test_ridge_recovers_a_linear_relationship() -> None:
    model = RidgeForecaster()
    model.fit(linear_data(400, 0), linear_data(100, 1))
    test = linear_data(50, 2)
    np.testing.assert_allclose(model.predict(test), test.targets, atol=1e-4)
    assert model.alpha == 1e-6


def test_ridge_matches_the_penalized_normal_equations() -> None:
    train, test = linear_data(60, 0, noise=0.5), linear_data(20, 1)
    model = RidgeForecaster(alphas=(0.3,))
    model.fit(train, test)

    def design(data: WindowedDataset) -> np.ndarray:
        varying = data.windows[:, :, :2].reshape(len(data), -1)
        return np.column_stack((varying, data.persistence))

    raw = design(train)
    scaled = (raw - raw.mean(axis=0)) / raw.std(axis=0)
    gram = scaled.T @ scaled / 60 + 0.3 * np.eye(raw.shape[1])
    weights = np.linalg.solve(gram, scaled.T @ (train.targets - train.targets.mean()) / 60)
    expected = train.targets.mean() + (design(test) - raw.mean(axis=0)) / raw.std(axis=0) @ weights
    np.testing.assert_allclose(model.predict(test), expected, rtol=1e-10)


def test_ridge_alpha_minimizes_validation_error() -> None:
    train, validation = linear_data(20, 0, noise=3.0), linear_data(200, 1, noise=3.0)
    alphas = (1e-4, 1e-1, 1.0, 100.0)
    model = RidgeForecaster(alphas)
    model.fit(train, validation)
    errors = {}
    for alpha in alphas:
        single = RidgeForecaster((alpha,))
        single.fit(train, validation)
        errors[alpha] = np.mean((single.predict(validation) - validation.targets) ** 2)
    assert model.alpha == min(errors, key=lambda alpha: errors[alpha])


def test_ridge_scaling_uses_training_rows_only() -> None:
    train, validation, test = linear_data(60, 0), linear_data(20, 1), linear_data(20, 2)
    model, other = RidgeForecaster((0.1,)), RidgeForecaster((0.1,))
    model.fit(train, validation)
    other.fit(train, replace(validation, windows=validation.windows * 1000 + 5))
    np.testing.assert_array_equal(model.predict(test), other.predict(test))


def test_ridge_ignores_columns_constant_up_to_rounding() -> None:
    train, test = linear_data(60, 0), linear_data(20, 1)
    jitter = train.windows.copy()
    jitter[::2, :, 2] -= 2e-15  # The rounding seen in SPY's correlation with itself.
    model = RidgeForecaster((1e-6,))
    model.fit(replace(train, windows=jitter), test)
    moved = test.windows.copy()
    moved[:, :, 2] = 0.0
    np.testing.assert_array_equal(model.predict(test), model.predict(replace(test, windows=moved)))


@pytest.mark.parametrize("factory", [TrainingMeanForecaster, RidgeForecaster])
def test_predict_before_fit_raises(factory: Callable[[], Forecaster]) -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        factory().predict(linear_data(5, 0))


@pytest.mark.parametrize("alphas", [(), (0.0,), (float("nan"),), (float("inf"),)])
def test_invalid_alphas_raise(alphas: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="alphas"):
        RidgeForecaster(alphas)


def test_log_linear_recovers_a_log_volatility_rule_and_ignores_labels_at_prediction() -> None:
    rng = np.random.default_rng(5)
    count, names = 400, ("adjusted_log_return_1d", "rolling_annualized_volatility_20d")
    returns = 0.01 * np.exp(rng.normal(size=(count, 1))) * rng.standard_normal((count, 20))
    volatility = np.exp(rng.normal(-2.0, 0.5, size=(count, 20)))
    momentum = rng.normal(size=(count, 20))
    windows = np.stack([returns, volatility, momentum], axis=2)
    persistence = 0.5 * np.log(252 * np.mean(returns[:, -5:] ** 2, axis=1))
    origins = np.datetime64("2020-01-01", "ns") + np.arange(count) * np.timedelta64(1, "D")
    data = WindowedDataset(
        windows=windows,
        targets=0.3 + 0.5 * persistence + 0.4 * np.log(volatility[:, -1]),
        persistence=persistence,
        instrument_ids=np.ones(count, dtype=np.int64),
        origins=origins,
        label_ends=origins + np.timedelta64(5, "D"),
        feature_names=(*names, "momentum_20d"),
    )
    model = LogLinearForecaster()
    with pytest.raises(RuntimeError, match="fit must be called"):
        model.predict(data)
    model.fit(data.take(np.arange(300)), data.take(np.arange(300, 310)))
    held_out = data.take(np.arange(310, count))
    np.testing.assert_allclose(model.predict(held_out), held_out.targets, atol=1e-8)
