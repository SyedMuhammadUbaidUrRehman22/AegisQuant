from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from regime_detection.evaluation import (
    EmissionFamilyComparison,
    compare_emission_families,
    rolling_origin_evaluate,
)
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


def _heavy_tailed_regimes(seed: int = 5, dof: float = 3.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    states = np.repeat([0, 1, 0, 1, 0, 1], 100)
    sigma = np.where(states == 1, 0.04, 0.01)
    return (sigma * rng.standard_t(dof, size=states.size))[:, None]


def test_explicit_gaussian_family_matches_default_call() -> None:
    data = _heavy_tailed_regimes()
    default = rolling_origin_evaluate(
        data, (2,), initial_train=300, test_size=150, n_restarts=1, seed=1, max_iter=30
    )
    explicit = rolling_origin_evaluate(
        data,
        (2,),
        initial_train=300,
        test_size=150,
        n_restarts=1,
        seed=1,
        max_iter=30,
        emission_family="gaussian",
    )
    assert default.emission_family == explicit.emission_family == "gaussian"
    for left, right in zip(default.folds, explicit.folds, strict=True):
        assert left.predictive_ll_per_obs == right.predictive_ll_per_obs
        assert all(np.array_equal(left.test_occupancy[k], right.test_occupancy[k]) for k in (1, 2))
    with pytest.raises(ValueError, match="emission_family"):
        rolling_origin_evaluate(
            data,
            initial_train=300,
            test_size=150,
            emission_family="laplace",  # type: ignore[arg-type]
        )


def test_family_comparison_prefers_student_t_on_heavy_tailed_regimes() -> None:
    comparison = compare_emission_families(
        _heavy_tailed_regimes(), (2,), initial_train=300, test_size=150, n_restarts=1, seed=1
    )
    assert comparison.state_counts == (1, 2)
    assert comparison.student_t.emission_family == "student_t"
    rows = comparison.rows()
    assert [(row.train_end, row.test_end, row.n_states) for row in rows] == [
        (300, 450, 1),
        (300, 450, 2),
        (450, 600, 1),
        (450, 600, 2),
    ]
    for row, fold in zip(rows[1::2], comparison.gaussian.folds, strict=True):
        assert row.gaussian_ll_per_obs == fold.predictive_ll_per_obs[2]
        assert row.difference == row.student_t_ll_per_obs - row.gaussian_ll_per_obs
    for n_states in (1, 2):
        assert comparison.mean_difference(n_states) > 0
        assert comparison.student_t_better_fraction(n_states) == 1.0
    # The regime structure still pays off within the Student-t family.
    assert comparison.student_t.mean_gain(2) > 0
    for fold in comparison.student_t.folds:
        assert np.isclose(fold.test_occupancy[2].sum(), 1.0)


def test_family_comparison_rejects_mismatched_evaluations() -> None:
    data = _heavy_tailed_regimes()
    kwargs: dict[str, int] = {"test_size": 150, "n_restarts": 1, "seed": 1, "max_iter": 20}
    gauss = rolling_origin_evaluate(data, (2,), initial_train=300, **kwargs)
    t_short = rolling_origin_evaluate(
        data, (2,), initial_train=450, emission_family="student_t", **kwargs
    )
    with pytest.raises(ValueError, match="share folds"):
        EmissionFamilyComparison(gauss, t_short)
    with pytest.raises(ValueError, match="in that order"):
        EmissionFamilyComparison(t_short, gauss)


def test_student_t_family_cannot_see_future_data_in_earlier_fold() -> None:
    rng = np.random.default_rng(8)
    data = (0.02 * rng.standard_t(4.0, size=500))[:, None]
    altered = data.copy()
    altered[450:] *= 50.0
    kwargs: dict[str, int] = {"initial_train": 300, "test_size": 100, "n_restarts": 1, "seed": 2}
    first = rolling_origin_evaluate(data, (2,), max_iter=20, emission_family="student_t", **kwargs)
    second = rolling_origin_evaluate(
        altered, (2,), max_iter=20, emission_family="student_t", **kwargs
    )
    assert first.folds[0].predictive_ll_per_obs == second.folds[0].predictive_ll_per_obs
    assert first.folds[1].predictive_ll_per_obs != second.folds[1].predictive_ll_per_obs
