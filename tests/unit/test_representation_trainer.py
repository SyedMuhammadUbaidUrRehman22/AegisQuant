from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from representation_learning.contracts import Forecaster, WindowedDataset
from representation_learning.training.config import LSTMConfig

torch = pytest.importorskip("torch")

from representation_learning.training.trainer import (  # noqa: E402
    LSTMForecaster,
    TrainingDivergedError,
)

TINY = LSTMConfig(
    hidden_size=8, dropout=0.0, learning_rate=0.02, batch_size=64, max_epochs=4, patience=4, seed=7
)


def make_dataset(count: int = 256, *, seed: int = 0, signal: float = 0.5) -> WindowedDataset:
    """The residual over persistence depends on the oldest row, so only sequence memory finds it."""

    rng = np.random.default_rng(seed)
    windows = rng.normal(loc=3.0, scale=[2.0, 0.01], size=(count, 6, 2))
    persistence = rng.normal(-2.0, 0.4, size=count)
    residual = signal * (windows[:, 0, 0] - 3.0) / 2.0 + rng.normal(0.0, 0.05, size=count)
    origins = np.datetime64("2020-01-01", "ns") + np.arange(count) * np.timedelta64(1, "D")
    return WindowedDataset(
        windows=windows,
        targets=persistence + residual,
        persistence=persistence,
        instrument_ids=np.ones(count, dtype=np.int64),
        origins=origins,
        label_ends=origins + np.timedelta64(7, "D"),
        feature_names=("a", "b"),
    )


def fitted(config: LSTMConfig = TINY) -> LSTMForecaster:
    forecaster = LSTMForecaster(config)
    forecaster.fit(make_dataset(), make_dataset(96, seed=1))
    return forecaster


def test_learns_a_sequence_signal_that_persistence_cannot() -> None:
    forecaster: Forecaster = LSTMForecaster(replace(TINY, max_epochs=25, patience=25))
    forecaster.fit(make_dataset(1024), make_dataset(256, seed=1))
    test = make_dataset(512, seed=2)

    model_error = np.mean((forecaster.predict(test) - test.targets) ** 2)
    persistence_error = np.mean((test.persistence - test.targets) ** 2)

    assert model_error < 0.1 * persistence_error


def test_same_seed_reproduces_predictions_and_refitting_starts_from_scratch() -> None:
    config = replace(TINY, dropout=0.3)
    test = make_dataset(64, seed=2)
    first = fitted(config)
    expected, history = first.predict(test), first.fitted.history
    torch.manual_seed(999)  # Ambient random state must not matter.
    first.fit(make_dataset(), make_dataset(96, seed=1))

    np.testing.assert_array_equal(first.predict(test), expected)
    np.testing.assert_array_equal(fitted(config).predict(test), expected)
    assert first.fitted.history == history
    assert not np.array_equal(fitted(replace(config, seed=8)).predict(test), expected)


def test_global_random_and_thread_state_are_restored() -> None:
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        random_state = torch.get_rng_state()
        numpy_state = np.random.get_state()[1].copy()
        fitted().predict(make_dataset(8))
        with pytest.raises(TrainingDivergedError):
            fitted(replace(TINY, learning_rate=1e30))

        assert torch.get_num_threads() == 1
        assert torch.equal(torch.get_rng_state(), random_state)
        np.testing.assert_array_equal(np.random.get_state()[1], numpy_state)
    finally:
        torch.set_num_threads(threads)


def test_scalers_use_training_rows_only() -> None:
    train, validation = make_dataset(), make_dataset(96, seed=1)
    mutated = replace(
        validation,
        windows=validation.windows * 50.0 + 9.0,
        persistence=validation.persistence - 5.0,
        targets=validation.targets * 3.0,
    )
    clean, leaked = LSTMForecaster(TINY), LSTMForecaster(TINY)
    clean.fit(train, validation)
    leaked.fit(train, mutated)

    rows = train.windows.reshape(-1, 2)
    np.testing.assert_allclose(clean.fitted.features.mean, rows.mean(axis=0))
    np.testing.assert_allclose(clean.fitted.features.scale, rows.std(axis=0))
    for name in ("features", "persistence", "residual"):
        ours, theirs = getattr(clean.fitted, name), getattr(leaked.fitted, name)
        np.testing.assert_array_equal(ours.mean, theirs.mean)
        np.testing.assert_array_equal(ours.scale, theirs.scale)
    # Training batches are untouched too: validation only chooses the epoch.
    assert [e.train_loss for e in clean.fitted.history] == [
        e.train_loss for e in leaked.fitted.history
    ]


def test_forecasts_do_not_depend_on_other_rows_being_scored() -> None:
    forecaster, test = fitted(), make_dataset(32, seed=2)
    windows = test.windows.copy()
    windows[16:] *= 100.0

    np.testing.assert_allclose(
        forecaster.predict(replace(test, windows=windows))[:16],
        forecaster.predict(test)[:16],
        rtol=1e-6,
    )


def test_early_stopping_restores_the_best_epoch() -> None:
    train = make_dataset(64, signal=0.0)
    validation = make_dataset(64, seed=1, signal=0.0)
    config = replace(TINY, learning_rate=0.05, max_epochs=60, patience=3)
    forecaster = LSTMForecaster(config)
    forecaster.fit(train, validation)
    history = forecaster.fitted.history
    losses = [entry.validation_loss for entry in history]
    best = int(np.argmin(losses)) + 1

    assert forecaster.fitted.best_epoch == best
    assert len(history) == best + config.patience < config.max_epochs
    assert [entry.epoch for entry in history] == list(range(1, len(history) + 1))
    # The recorded loss is in target units and the restored weights reproduce it.
    error = np.mean((forecaster.predict(validation) - validation.targets) ** 2)
    assert error == pytest.approx(losses[best - 1], rel=1e-4)


def test_divergence_raises_and_leaves_no_fitted_model() -> None:
    forecaster = fitted()
    forecaster.config = replace(TINY, learning_rate=1e30)

    with pytest.raises(TrainingDivergedError, match=r"not finite|is (nan|inf)"):
        forecaster.fit(make_dataset(), make_dataset(96, seed=1))
    with pytest.raises(RuntimeError, match="not been fitted"):
        forecaster.predict(make_dataset(4))


def test_predictions_ignore_targets_and_label_ends() -> None:
    forecaster, test = fitted(), make_dataset(64, seed=2)
    mutated = replace(
        test,
        targets=test.targets[::-1] * 100.0,
        label_ends=test.label_ends + np.timedelta64(400, "D"),
    )

    np.testing.assert_array_equal(forecaster.predict(mutated), forecaster.predict(test))
    np.testing.assert_array_equal(forecaster.embed(mutated), forecaster.embed(test))
    assert forecaster.embed(test).shape == (64, TINY.hidden_size)


def test_constant_feature_and_empty_prediction_are_handled() -> None:
    train, validation = make_dataset(), make_dataset(96, seed=1)
    for data in (train, validation):
        data.windows[:, :, 1] = 0.1
    forecaster = LSTMForecaster(TINY)
    forecaster.fit(train, validation)

    assert forecaster.fitted.features.scale[1] == 1.0
    assert forecaster.predict(train.take(np.array([], dtype=np.int64))).shape == (0,)


def test_mismatched_or_empty_inputs_are_rejected() -> None:
    train, forecaster = make_dataset(), fitted()
    shorter = replace(train, windows=train.windows[:, 1:])
    renamed = replace(train, feature_names=("b", "a"))

    for bad in (shorter, renamed):
        with pytest.raises(ValueError, match="layout"):
            forecaster.predict(bad)
    with pytest.raises(ValueError, match="layout"):
        LSTMForecaster(TINY).fit(train, renamed)
    with pytest.raises(ValueError, match="empty"):
        LSTMForecaster(TINY).fit(train, train.take(np.array([], dtype=np.int64)))
