"""Persistence-aware baseline tests."""

from __future__ import annotations

import numpy as np
import pytest

from regime_detection.evaluation.baselines import var1_predictive_ll
from regime_detection.evaluation.rolling import rolling_origin_evaluate


def _ar1(rho: float, steps: int = 800) -> np.ndarray:
    noise = np.random.default_rng(3).standard_normal((steps, 2))
    values = np.zeros_like(noise)
    for index in range(1, steps):
        values[index] = rho * values[index - 1] + noise[index]
    return values


def _one_state(data: np.ndarray) -> float:
    result = rolling_origin_evaluate(data, (1,), initial_train=600, test_size=200)
    return result.folds[0].predictive_ll_per_obs[1]


def test_var1_matches_iid_baseline_without_persistence_and_beats_it_with() -> None:
    iid, persistent = _ar1(0.0), _ar1(0.95)
    assert var1_predictive_ll(iid, [(600, 800)])[0] == pytest.approx(_one_state(iid), abs=0.02)
    assert var1_predictive_ll(persistent, [(600, 800)])[0] > _one_state(persistent) + 1.0


def test_var1_fold_ignores_rows_after_its_test_block() -> None:
    data = _ar1(0.9)
    changed = data.copy()
    changed[700:] += 50.0
    assert var1_predictive_ll(data, [(600, 700)]) == var1_predictive_ll(changed, [(600, 700)])


@pytest.mark.parametrize("schedule", [[(3, 10)], [(600, 600)], [(600, 801)]])
def test_var1_rejects_invalid_folds(schedule: list[tuple[int, int]]) -> None:
    with pytest.raises(ValueError, match="each fold needs"):
        var1_predictive_ll(_ar1(0.5), schedule)
