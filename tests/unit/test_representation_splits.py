"""Purging and ordering of rolling-origin folds."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from representation_learning.contracts import Fold, WindowedDataset
from representation_learning.evaluation.splits import check_fold, rolling_origin_folds

HORIZON = 5


def panel(sessions: int = 60, instruments: int = 2) -> WindowedDataset:
    """One sample per instrument and day; origins are days 0..sessions-1."""

    days = np.repeat(np.arange(sessions), instruments)
    origins = np.datetime64("2020-01-01", "ns") + days * np.timedelta64(1, "D")
    values = np.random.default_rng(0).standard_normal((days.size, 4))
    return WindowedDataset(
        windows=values[:, :2, None],
        targets=values[:, 2],
        persistence=values[:, 3],
        instrument_ids=np.tile(np.arange(instruments), sessions).astype(np.int64),
        origins=origins,
        label_ends=origins + np.timedelta64(HORIZON, "D"),
        feature_names=("x",),
    )


def days(dataset: WindowedDataset, indices: np.ndarray) -> list[int]:
    offset = dataset.origins[indices] - np.datetime64("2020-01-01")
    return sorted(set((offset // np.timedelta64(1, "D")).tolist()))


def make_folds(dataset: WindowedDataset, *, keep_incomplete: bool = False) -> tuple[Fold, ...]:
    return rolling_origin_folds(
        dataset,
        initial_train_sessions=20,
        validation_sessions=10,
        test_sessions=10,
        keep_incomplete=keep_incomplete,
    )


def test_fold_boundaries_are_purged_exactly() -> None:
    dataset = panel(65)
    folds = make_folds(dataset)

    assert [fold.number for fold in folds] == [0, 1, 2]
    # Validation starts on day 20: an origin on day 14 has its label end on 19, day 15 on 20.
    assert days(dataset, folds[0].train) == list(range(15))
    assert days(dataset, folds[0].validation) == list(range(20, 25))
    assert days(dataset, folds[0].test) == list(range(30, 40))
    assert days(dataset, folds[2].train) == list(range(35))
    assert days(dataset, folds[2].test) == list(range(50, 60))  # Days 60-64 are incomplete.
    for fold in folds:
        for part in (fold.train, fold.validation, fold.test):
            assert np.bincount(dataset.instrument_ids[part]).tolist() == [part.size // 2] * 2


def test_an_incomplete_test_period_is_kept_only_on_request() -> None:
    dataset = panel(65)
    *complete, last = make_folds(dataset, keep_incomplete=True)
    for mine, theirs in zip(complete, make_folds(dataset), strict=True):
        for part in ("train", "validation", "test"):
            np.testing.assert_array_equal(getattr(mine, part), getattr(theirs, part))
    assert last.number == 3
    assert days(dataset, last.train) == list(range(45))
    assert days(dataset, last.validation) == list(range(50, 55))
    assert days(dataset, last.test) == list(range(60, 65))
    # An empty period is not an incomplete one.
    assert len(make_folds(panel(60), keep_incomplete=True)) == 3


def test_purging_uses_label_ends_rather_than_a_fixed_offset() -> None:
    dataset = panel()
    late = dataset.label_ends.copy()
    late[0] = np.datetime64("2020-01-21")  # Day 20, the first validation origin.
    fold = make_folds(replace(dataset, label_ends=late))[0]
    assert 0 not in fold.train
    assert 1 in fold.train


def test_folds_ignore_values_and_later_sessions() -> None:
    dataset = panel(60)
    shuffled = replace(dataset, targets=dataset.targets[::-1], windows=-dataset.windows)
    expected = make_folds(dataset)
    for other in (make_folds(shuffled), make_folds(panel(90))[: len(expected)]):
        for mine, theirs in zip(expected, other, strict=True):
            np.testing.assert_array_equal(mine.train, theirs.train)
            np.testing.assert_array_equal(mine.validation, theirs.validation)
            np.testing.assert_array_equal(mine.test, theirs.test)


def test_check_fold_rejects_unpurged_and_empty_periods() -> None:
    dataset = panel()
    good = make_folds(dataset)[0]
    check_fold(dataset, good)
    leaky = np.append(good.train, good.train.max() + 1)
    with pytest.raises(ValueError, match="reach the following period"):
        check_fold(dataset, replace(good, train=leaky))
    with pytest.raises(ValueError, match="reach the following period"):
        check_fold(dataset, replace(good, validation=np.append(good.validation, 59)))
    with pytest.raises(ValueError, match="empty period"):
        check_fold(dataset, replace(good, validation=good.validation[:0]))


def test_invalid_sizes_raise() -> None:
    with pytest.raises(ValueError, match="positive"):
        rolling_origin_folds(panel(), test_sessions=0)
    with pytest.raises(ValueError, match="too short"):
        rolling_origin_folds(panel())
    with pytest.raises(ValueError, match="empty period"):  # Purging consumes all of validation.
        rolling_origin_folds(
            panel(), initial_train_sessions=20, validation_sessions=5, test_sessions=10
        )
