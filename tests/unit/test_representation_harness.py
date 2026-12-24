"""Metrics, uncertainty, promotion and the fold loop of the evaluation harness."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError, replace
from typing import Any

import numpy as np
import pytest

from representation_learning.contracts import FloatArray, Fold, WindowedDataset
from representation_learning.evaluation import (
    BootstrapConfig,
    evaluate_forecasters,
    rolling_origin_folds,
)
from representation_learning.evaluation.harness import (
    bootstrap_mean_interval,
    compute_metrics,
    decide_promotion,
)

FAST = BootstrapConfig(block_sessions=5, replications=200)


def panel(sessions: int = 120, instruments: int = 3) -> WindowedDataset:
    """Targets are ``x + 0.5 * persistence`` plus noise, where ``x`` is the last window value."""

    rng = np.random.default_rng(3)
    day = np.repeat(np.arange(sessions), instruments)
    origins = np.datetime64("2020-01-01", "ns") + day * np.timedelta64(1, "D")
    windows = rng.standard_normal((day.size, 2, 1))
    persistence = rng.standard_normal(day.size)
    noise = 0.3 * rng.standard_normal(day.size)
    return WindowedDataset(
        windows=windows,
        targets=windows[:, -1, 0] + 0.5 * persistence + noise,
        persistence=persistence,
        instrument_ids=np.tile(np.arange(instruments), sessions).astype(np.int64),
        origins=origins,
        label_ends=origins + np.timedelta64(5, "D"),
        feature_names=("x",),
    )


def make_folds(dataset: WindowedDataset) -> tuple[Fold, ...]:
    return rolling_origin_folds(
        dataset, initial_train_sessions=40, validation_sessions=20, test_sessions=20
    )


class Stub:
    """Predicts ``scale * (x + 0.5 * persistence) + shift`` and records what it was given."""

    def __init__(self, name: str = "stub", scale: float = 1.0, shift: float = 0.0) -> None:
        self.name, self.scale, self.shift = name, scale, shift
        self.seen: list[WindowedDataset] = []

    def fit(self, train: WindowedDataset, validation: WindowedDataset) -> None:
        self.seen += [train, validation]

    def predict(self, windows: WindowedDataset) -> FloatArray:
        self.seen.append(windows)
        signal = windows.windows[:, -1, 0] + 0.5 * windows.persistence
        return np.asarray(self.scale * signal + self.shift)


def test_metrics_match_hand_computation() -> None:
    metrics = compute_metrics(
        np.array([1.0, -1.0, 0.0, 2.0]), np.array([2.0, 1.0, 1.0, 0.0]), np.zeros(4)
    )
    # The last sample has no actual change; of the rest: right, wrong, and "no change" is wrong.
    assert (metrics.samples, metrics.mse, metrics.mae) == (4, 2.5, 1.5)
    assert metrics.directional_accuracy == pytest.approx(1 / 3)


def test_directional_accuracy_is_undefined_without_a_direction() -> None:
    base, moved = np.array([1.0, 2.0]), np.array([3.0, 0.0])
    assert compute_metrics(base, moved, base).directional_accuracy is None
    assert compute_metrics(moved, base, base).directional_accuracy is None
    with pytest.raises(ValueError, match="zero samples"):
        compute_metrics(base[:0], base[:0], base[:0])


@pytest.mark.parametrize(
    ("mse", "beats_persistence", "beats_linear"),
    [(0.9, True, True), (1.0, True, False), (1.5, True, False), (2.0, False, False)],
)
def test_promotion_requires_strictly_beating_both(
    mse: float, beats_persistence: bool, beats_linear: bool
) -> None:
    decision = decide_promotion("m", mse, persistence_mse=2.0, linear_mse=1.0)
    assert (decision.beats_persistence, decision.beats_linear) == (beats_persistence, beats_linear)
    assert decision.promoted is (beats_persistence and beats_linear)


def test_promotion_requires_persistence_even_when_linear_is_worse() -> None:
    assert not decide_promotion("m", 1.5, persistence_mse=1.0, linear_mse=2.0).promoted


def test_bootstrap_interval_respects_cross_section_and_overlap() -> None:
    rng = np.random.default_rng(0)
    shocks = rng.standard_normal(404)
    daily = np.convolve(shocks, np.ones(5), "valid")  # 400 sessions with 5-session overlap.
    days = np.datetime64("2020-01-01", "ns") + np.arange(400) * np.timedelta64(1, "D")
    config = BootstrapConfig(block_sessions=20)
    low, high = bootstrap_mean_interval(daily, days, config)
    assert low < daily.mean() < high
    # The long-run standard error is 5/sqrt(400); treating sessions as independent gives 0.11.
    assert 0.6 * 0.25 < (high - low) / (2 * 1.96) < 1.4 * 0.25

    # Twenty perfectly dependent copies of the panel add no information.
    copies = bootstrap_mean_interval(np.repeat(daily, 20), np.repeat(days, 20), config)
    assert copies == pytest.approx((low, high))
    assert bootstrap_mean_interval(np.full(400, 2.0), days, config) == pytest.approx((2.0, 2.0))
    with pytest.raises(ValueError, match="at least 40 test sessions"):
        bootstrap_mean_interval(daily[:39], days[:39], config)


def test_report_scores_promotes_and_renders() -> None:
    dataset = panel()
    folds = make_folds(dataset)
    report = evaluate_forecasters(
        dataset,
        folds,
        [lambda: Stub("oracle"), lambda: Stub("biased", shift=5.0)],
        bootstrap=FAST,
    )

    assert [item.name for item in report.results] == [
        "persistence",
        "training_mean",
        "ridge",
        "oracle",
        "biased",
    ]
    assert len(folds) == len(report.folds) == 3
    rows = np.concatenate([fold.test for fold in folds])
    expected = np.mean((dataset.persistence[rows] - dataset.targets[rows]) ** 2)
    assert report.result("persistence").pooled.mse == pytest.approx(expected)
    assert report.result("persistence").pooled.directional_accuracy is None
    for item in report.results:
        assert np.mean([fold.mse for fold in item.folds]) == pytest.approx(item.pooled.mse)

    assert {item.forecaster: item.promoted for item in report.promotions} == {
        "oracle": True,
        "biased": False,
    }
    pairs = {(item.forecaster, item.baseline): item for item in report.comparisons}
    assert ("persistence", "ridge") not in pairs and ("ridge", "persistence") in pairs
    better, worse = pairs["oracle", "persistence"], pairs["biased", "persistence"]
    assert (better.folds_won, worse.folds_won) == (1.0, 0.0)
    assert better.ci_low < better.mse_difference < better.ci_high < 0 < worse.ci_low
    assert better.interval_excludes_zero

    payload = json.loads(report.to_json())
    assert payload["results"][0]["pooled"]["directional_accuracy"] is None
    assert payload["promotions"][0] == {
        "forecaster": "oracle",
        "promoted": True,
        "beats_persistence": True,
        "beats_linear": True,
    }
    markdown = report.to_markdown()
    assert "| oracle | yes | yes | yes |" in markdown
    assert "| biased | no | no | no |" in markdown
    assert "n/a" in markdown
    with pytest.raises(FrozenInstanceError):
        report.target = "x"  # type: ignore[misc]
    with pytest.raises(KeyError):
        report.result("absent")


def test_report_is_deterministic() -> None:
    dataset = panel()
    first, second = (
        evaluate_forecasters(dataset, make_folds(dataset), bootstrap=FAST) for _ in range(2)
    )
    assert first.to_json() == second.to_json()
    assert first.promotions == ()


def test_each_fold_gets_a_fresh_model_and_hidden_labels() -> None:
    dataset = panel()
    folds = make_folds(dataset)
    made: list[Stub] = []

    def factory() -> Stub:
        made.append(Stub())
        return made[-1]

    evaluate_forecasters(dataset, folds, [factory], bootstrap=FAST)
    assert len(made) == len(folds)
    for model, fold in zip(made, folds, strict=True):
        train, validation, test = model.seen
        np.testing.assert_array_equal(train.targets, dataset.targets[fold.train])
        np.testing.assert_array_equal(validation.targets, dataset.targets[fold.validation])
        np.testing.assert_array_equal(test.windows, dataset.windows[fold.test])
        assert not test.targets.any()
        assert np.all(test.label_ends - test.origins == np.timedelta64(1, "ns"))


def test_changes_after_a_fold_leave_its_scores_untouched() -> None:
    dataset = panel()
    folds = make_folds(dataset)
    last = dataset.origins >= dataset.origins[folds[-1].test].min()
    noise = np.random.default_rng(9).standard_normal(len(dataset))
    mutated = replace(
        dataset,
        targets=np.where(last, noise, dataset.targets),
        windows=np.where(last[:, None, None], dataset.windows * 9, dataset.windows),
    )
    before = evaluate_forecasters(dataset, folds, bootstrap=FAST)
    after = evaluate_forecasters(mutated, make_folds(mutated), bootstrap=FAST)
    for old, new in zip(before.results, after.results, strict=True):
        assert old.folds[:-1] == new.folds[:-1]
        assert old.folds[-1] != new.folds[-1]


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_predictions_are_rejected(bad: float) -> None:
    dataset = panel()
    with pytest.raises(ValueError, match="stub returned non-finite predictions on fold 0"):
        evaluate_forecasters(dataset, make_folds(dataset), [lambda: Stub(shift=bad)])


def test_invalid_runs_are_rejected() -> None:
    dataset = panel()
    folds = make_folds(dataset)

    class Column(Stub):
        def predict(self, windows: WindowedDataset) -> FloatArray:
            return super().predict(windows)[:, None]

    counter = iter(range(100))
    cases: list[tuple[Any, str]] = [
        (Column, "wrong shape"),
        (lambda: Stub("ridge"), "names must be unique"),
        (lambda: Stub(f"run-{next(counter)}"), "same forecaster name"),
    ]
    for factory, message in cases:
        with pytest.raises(ValueError, match=message):
            evaluate_forecasters(dataset, folds, [factory], bootstrap=FAST)
    with pytest.raises(ValueError, match="at least one fold"):
        evaluate_forecasters(dataset, [])
    with pytest.raises(ValueError, match="must not overlap"):
        evaluate_forecasters(dataset, [folds[0], folds[0]])
    leaky = replace(folds[0], train=np.append(folds[0].train, folds[0].validation[0]))
    with pytest.raises(ValueError, match="reach the following period"):
        evaluate_forecasters(dataset, [leaky])


@pytest.mark.parametrize(
    "settings", [{"block_sessions": 4}, {"replications": 0}, {"confidence": 1.0}]
)
def test_invalid_bootstrap_settings_raise(settings: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        BootstrapConfig(**settings)
