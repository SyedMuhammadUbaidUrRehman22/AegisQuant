from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from regime_detection.evaluation import rolling_origin_evaluate
from regime_detection.features import build_emission_matrix


def _rows(instrument: int, days: int, warmup: int = 3) -> list[dict[str, object]]:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    rows: list[dict[str, object]] = []
    for i in range(days):
        at = start + timedelta(days=i)
        vol = None if i < warmup else 0.1 + i / 1000
        rows.append(
            {"instrument_id": instrument, "feature_name": "vol", "bar_end_at": at, "value": vol}
        )
        rows.append(
            {
                "instrument_id": instrument,
                "feature_name": "ret",
                "bar_end_at": at,
                "value": 0.001 * i,
            }
        )
    rows.append({"instrument_id": 99, "feature_name": "vol", "bar_end_at": start, "value": 5.0})
    return rows


def test_emission_matrix_drops_only_warmup_and_filters_instrument() -> None:
    matrix = build_emission_matrix(_rows(1, 10), 1, ("vol", "ret"))
    assert matrix.values.shape == (7, 2)
    assert matrix.warmup_rows_dropped == 3
    assert matrix.values[0, 0] == pytest.approx(0.103)
    assert list(matrix.timestamps) == sorted(matrix.timestamps)


def test_emission_matrix_refuses_interior_gap() -> None:
    rows = _rows(1, 10)
    rows[2 * 6]["value"] = None  # vol on day 6, after warmup
    with pytest.raises(ValueError, match="after warmup"):
        build_emission_matrix(rows, 1, ("vol", "ret"))


def test_emission_matrix_rejects_duplicates_and_absent_features() -> None:
    rows = _rows(1, 5)
    with pytest.raises(ValueError, match="absent"):
        build_emission_matrix(rows, 1, ("vol", "ret", "nope"))
    with pytest.raises(ValueError, match="duplicate"):
        build_emission_matrix([*rows, rows[0]], 1, ("vol", "ret"))


def test_rolling_origin_beats_one_state_on_regime_data() -> None:
    rng = np.random.default_rng(5)
    states = np.repeat([0, 1, 0, 1, 0, 1], 100)
    sigma = np.where(states == 1, 0.04, 0.01)
    data = (sigma * rng.standard_normal(states.size))[:, None]
    result = rolling_origin_evaluate(
        data, (2,), initial_train=300, test_size=150, n_restarts=2, seed=1, max_iter=40
    )
    assert [(fold.train_end, fold.test_end) for fold in result.folds] == [(300, 450), (450, 600)]
    assert result.mean_gain(2) > 0
    assert result.improved_fraction(2) == 1.0
    for fold in result.folds:
        assert np.isclose(fold.test_occupancy[2].sum(), 1.0)


def test_future_data_cannot_change_earlier_fold() -> None:
    rng = np.random.default_rng(8)
    data = (0.02 * rng.standard_normal(500))[:, None]
    altered = data.copy()
    altered[450:] *= 50.0
    first = rolling_origin_evaluate(
        data, (2,), initial_train=300, test_size=100, n_restarts=1, seed=2, max_iter=20
    )
    second = rolling_origin_evaluate(
        altered, (2,), initial_train=300, test_size=100, n_restarts=1, seed=2, max_iter=20
    )
    assert first.folds[0].predictive_ll_per_obs == second.folds[0].predictive_ll_per_obs
    assert first.folds[1].predictive_ll_per_obs != second.folds[1].predictive_ll_per_obs
