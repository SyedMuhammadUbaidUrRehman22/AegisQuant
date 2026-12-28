"""Stage 5 calibration: golden values, point-in-time safety and explicit degradation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from itertools import pairwise, product
from typing import Any

import numpy as np
import pytest

from data_pipeline.ingestion.calendars import SessionCalendar
from data_pipeline.schema.hashing import sha256_bytes
from monte_carlo.artifacts import parameters_json
from monte_carlo.calibration import (
    RETURN_FEATURE,
    CalibratedMarket,
    DriftPolicy,
    RegimeCalibration,
    RegimeSource,
    RegimeUnavailable,
    ReturnPanel,
    build_return_panel,
    calibrate_market,
    calibrate_regimes,
    estimate_ewma_parameters,
    estimate_market_parameters,
    estimate_regime_parameters,
    horizon_covariance,
)
from monte_carlo.contracts import MarketParameters, RegimeParameters
from regime_detection.hmm.gaussian import GaussianHMM
from regime_detection.persistence import ModelFamily, StoredRegimeModel

START = datetime(2024, 1, 1, 21, tzinfo=UTC)
TRANSITION = np.array([[0.95, 0.05], [0.10, 0.90]])
CALM_FIRST = np.array([[0.10, 0.0], [0.30, 0.0]])
FAMILY = ModelFamily("gaussian_hmm", 1, "c" * 64, 1)


def _stamp(session: int) -> datetime:
    return START + timedelta(days=session)


def _panel(values: np.ndarray, ids: Sequence[int] | None = None) -> ReturnPanel:
    return ReturnPanel(
        tuple(ids or range(1, values.shape[1] + 1)),
        tuple(_stamp(session) for session in range(len(values))),
        values,
        _stamp(len(values) - 1),
    )


def _rows(values: np.ndarray, first: int = 0) -> list[dict[str, Any]]:
    return [
        {
            "instrument_id": column + 1,
            "feature_name": RETURN_FEATURE,
            "bar_end_at": _stamp(first + session),
            "feature_as_of": _stamp(first + session),
            "value": float(values[session, column]),
        }
        for session, column in np.ndindex(values.shape)
    ]


def _model(
    key: str = "a",
    *,
    means: np.ndarray = CALM_FIRST,
    trained_through: datetime = START - timedelta(days=1),
    transition: np.ndarray = TRANSITION,
) -> StoredRegimeModel:
    k = len(means)
    return StoredRegimeModel(
        model_key=key,
        trained_from=trained_through - timedelta(days=500),
        trained_through=trained_through,
        data_hash="d" * 64,
        model=GaussianHMM(
            startprob=np.full(k, 1.0 / k),
            transmat=transition,
            means=means,
            variances=np.full_like(means, 0.0025),
            log_likelihood=0.0,
            n_iter=1,
            converged=True,
            n_observations=500,
        ),
        standardization_mean=np.zeros(2),
        standardization_std=np.ones(2),
    )


def _probability_rows(
    probabilities: np.ndarray, models: Sequence[StoredRegimeModel], first: int = 0
) -> list[dict[str, Any]]:
    """Rows from equal consecutive blocks, one per model."""

    block = -(-len(probabilities) // len(models))
    return [
        {
            "bar_end_at": _stamp(first + session),
            "state": state,
            "probability": float(probabilities[session, state]),
            "model_key": models[session // block].model_key,
            "trained_through": models[session // block].trained_through,
        }
        for session, state in np.ndindex(probabilities.shape)
    ]


def _regime_data(
    sessions: int = 400, assets: int = 3, seed: int = 0
) -> tuple[ReturnPanel, np.ndarray]:
    rng = np.random.default_rng(seed)
    stressed = (np.arange(sessions) // 50) % 2
    values = np.where(stressed, 0.03, 0.01)[:, None] * rng.standard_normal((sessions, assets))
    second = np.where(stressed, 0.9, 0.2)
    return _panel(values), np.column_stack([1.0 - second, second])


def _calibrated(result: RegimeCalibration | RegimeUnavailable) -> RegimeCalibration:
    assert isinstance(result, RegimeCalibration), result
    return result


# --- Panel ---------------------------------------------------------------------------------------


def test_panel_takes_the_last_sessions_in_requested_instrument_order() -> None:
    values = np.arange(12.0).reshape(6, 2)
    panel = build_return_panel(
        _rows(values)[::-1], [2, 1], as_of=_stamp(5), lookback_sessions=3, calendar=None
    )
    assert panel.instrument_ids == (2, 1)
    assert panel.sessions == (_stamp(3), _stamp(4), _stamp(5))
    np.testing.assert_array_equal(panel.values, values[3:, ::-1])


def test_rows_not_knowable_at_as_of_change_nothing() -> None:
    values = np.random.default_rng(0).standard_normal((30, 2))
    mutated = values.copy()
    mutated[20:] = 1e6
    # A future bar stays excluded even if its availability stamp is wrong.
    mislabelled = [{**row, "feature_as_of": _stamp(0)} for row in _rows(mutated[25:], first=30)]

    def build(data: np.ndarray, extra: list[dict[str, Any]]) -> ReturnPanel:
        return build_return_panel(
            _rows(data) + extra, [1, 2], as_of=_stamp(19), lookback_sessions=10, calendar=None
        )

    clean, dirty = build(values, []), build(mutated, mislabelled)
    assert clean.data_hash == dirty.data_hash
    np.testing.assert_array_equal(
        estimate_market_parameters(clean).parameters.covariance,
        estimate_market_parameters(dirty).parameters.covariance,
    )
    # A value published after as_of is a gap, not data.
    revised = _rows(values)
    revised[2 * 15]["feature_as_of"] = _stamp(20)
    with pytest.raises(ValueError, match="refusing to fill"):
        build_return_panel(revised, [1, 2], as_of=_stamp(19), lookback_sessions=10, calendar=None)


@pytest.mark.parametrize("missing", ["row", "null"])
def test_gaps_raise(missing: str) -> None:
    rows = _rows(np.ones((10, 2)))
    if missing == "row":
        del rows[13]
    else:
        rows[13]["value"] = None
    with pytest.raises(ValueError, match="refusing to fill the gap"):
        build_return_panel(rows, [1, 2], as_of=_stamp(9), lookback_sessions=5, calendar=None)
    # Outside the lookback window the gap is irrelevant.
    build_return_panel(rows, [1, 2], as_of=_stamp(9), lookback_sessions=3, calendar=None)


def test_calendar_exposes_sessions_missing_for_every_instrument() -> None:
    calendar = SessionCalendar("XNYS")
    as_of = datetime(2024, 7, 12, 22, tzinfo=UTC)
    # The window spans an early close (3 July) and a holiday (4 July).
    days = calendar.expected_completed_sessions(date(2024, 6, 24), date(2024, 7, 13), as_of=as_of)
    rows = _rows(np.ones((len(days), 1)))
    for row, day in zip(rows, days, strict=True):
        row["bar_end_at"] = row["feature_as_of"] = calendar.bounds(day)[1]

    def build(selected: list[dict[str, Any]]) -> ReturnPanel:
        return build_return_panel(
            selected, [1], as_of=as_of, lookback_sessions=8, calendar=calendar
        )

    assert len(build(rows).sessions) == 8
    for hole in (len(rows) - 4, len(rows) - 1):  # inside the window, and a stale tail
        with pytest.raises(ValueError, match="XNYS calendar"):
            build(rows[:hole] + rows[hole + 1 :])


def test_panel_rejects_bad_requests() -> None:
    rows = _rows(np.ones((5, 1)))

    def build(data: list[dict[str, Any]], as_of: datetime, lookback: int) -> ReturnPanel:
        return build_return_panel(data, [1], as_of=as_of, lookback_sessions=lookback, calendar=None)

    with pytest.raises(ValueError, match="timezone-aware"):
        build(rows, datetime(2024, 1, 5), 3)
    with pytest.raises(ValueError, match="only 5 of 6"):
        build(rows, _stamp(4), 6)
    with pytest.raises(ValueError, match="duplicate"):
        build([*rows, rows[0]], _stamp(4), 3)


def test_data_hash_is_deterministic_and_covers_every_input() -> None:
    values = np.random.default_rng(1).standard_normal((5, 2))
    panel = _panel(values)
    assert panel.data_hash == _panel(values.copy(order="F")).data_hash
    assert panel.data_hash == replace(panel, as_of=_stamp(50)).data_hash
    changed = values.copy()
    changed[2, 1] = np.nextafter(changed[2, 1], 1.0)
    others = [
        _panel(changed),
        _panel(values, ids=(2, 1)),
        replace(panel, sessions=tuple(stamp - timedelta(days=1) for stamp in panel.sessions)),
    ]
    assert len({panel.data_hash, *(other.data_hash for other in others)}) == 4


# --- Regime-free estimation ----------------------------------------------------------------------


def _hand_case(scales: tuple[float, float] = (1.0, 1.0)) -> np.ndarray:
    # Zero means, unit second moments, correlation (8 - 2) / 10 = 0.6.
    signs = [(1, 1), (-1, -1)] * 4 + [(1, -1), (-1, 1)]
    return np.array(signs, dtype=np.float64) * np.array(scales)


@pytest.mark.parametrize("scales", [(1.0, 1.0), (0.001, 0.05)])
def test_shrinkage_matches_a_hand_computed_case(scales: tuple[float, float]) -> None:
    """Var(r) = (1 - 0.36) / 10 = 0.064, so the intensity is 0.064 / 0.36 = 8 / 45."""

    result = estimate_market_parameters(_panel(_hand_case(scales)))
    assert result.shrinkage == pytest.approx(8 / 45, rel=1e-12)
    a, b = scales
    correlation = 0.6 * 37 / 45
    expected = np.array([[a * a, correlation * a * b], [correlation * a * b, b * b]]) * 10 / 9
    np.testing.assert_allclose(result.parameters.covariance, expected, rtol=1e-12)
    np.testing.assert_allclose(result.parameters.log_mean, -np.diag(expected) / 2, rtol=1e-12)
    np.testing.assert_allclose(
        result.mean_standard_error, np.array(scales) * np.sqrt(1 / 9), rtol=1e-12
    )


def test_shrinkage_keeps_variances_and_vanishes_with_data() -> None:
    rng = np.random.default_rng(2)
    mixing = np.array([[1.0, 0.0, 0.0], [0.8, 0.6, 0.0], [-0.5, 0.2, 0.8]])
    values = rng.standard_normal((20_000, 3)) @ mixing.T
    few, many = (estimate_market_parameters(_panel(values[:n])) for n in (30, 20_000))
    for result, count in ((few, 30), (many, 20_000)):
        np.testing.assert_allclose(
            np.diag(result.parameters.covariance), values[:count].var(axis=0, ddof=1)
        )
    assert few.shrinkage > 0.03 > 0.001 > many.shrinkage
    np.testing.assert_allclose(many.parameters.covariance, mixing @ mixing.T, atol=0.05)


def test_near_singular_covariances_become_positive_definite() -> None:
    rng = np.random.default_rng(3)
    wide = estimate_market_parameters(_panel(rng.standard_normal((15, 40))))
    column = rng.standard_normal((100, 1))
    duplicated = estimate_market_parameters(_panel(np.hstack([column, column, -2 * column])))
    assert wide.sample_condition_number == duplicated.sample_condition_number == float("inf")
    assert np.isfinite(wide.condition_number) and wide.shrinkage > 0
    # Perfectly correlated assets carry no evidence against their correlation: still PSD.
    for result in (wide, duplicated):
        covariance = result.parameters.covariance
        assert np.linalg.eigvalsh(covariance)[0] >= -1e-12 * np.diag(covariance).max()


def test_drift_policies() -> None:
    values = np.random.default_rng(4).normal(0.001, 0.01, (250, 2))
    panel = _panel(values)
    zero = estimate_market_parameters(panel)
    historical = estimate_market_parameters(panel, drift="historical")
    covariance = zero.parameters.covariance
    np.testing.assert_allclose(zero.parameters.log_mean + np.diag(covariance) / 2, 0.0, atol=1e-18)
    np.testing.assert_allclose(historical.parameters.log_mean, values.mean(axis=0))
    np.testing.assert_array_equal(zero.sample_log_mean, historical.sample_log_mean)
    np.testing.assert_allclose(
        zero.mean_standard_error, values.std(axis=0, ddof=1) / np.sqrt(250), rtol=1e-12
    )
    with pytest.raises(ValueError, match="drift policy"):
        estimate_market_parameters(panel, drift="momentum")  # type: ignore[arg-type]


def test_constant_returns_raise() -> None:
    values = np.random.default_rng(5).standard_normal((20, 2))
    values[:, 1] = 0.1
    with pytest.raises(ValueError, match="constant returns"):
        estimate_market_parameters(_panel(values))


# --- Regimes -------------------------------------------------------------------------------------


def test_state_moments_are_probability_weighted() -> None:
    panel, probabilities = _regime_data()
    model = _model()
    result = _calibrated(
        estimate_regime_parameters(
            panel, _probability_rows(probabilities, [model]), [model], drift="historical"
        )
    )
    pooled = estimate_market_parameters(panel, drift="historical")
    np.testing.assert_array_equal(result.pooled.parameters.covariance, pooled.parameters.covariance)
    np.testing.assert_allclose(result.expected_sessions, probabilities.sum(axis=0))
    for state, item in enumerate(result.states):
        weight = probabilities[:, state]
        sample = np.cov(panel.values.T, aweights=weight)
        expected = (1 - item.shrinkage) * sample + item.shrinkage * pooled.parameters.covariance
        np.testing.assert_allclose(item.parameters.covariance, expected, rtol=1e-12)
        np.testing.assert_allclose(
            item.parameters.log_mean, np.average(panel.values, axis=0, weights=weight)
        )
        assert item.effective_sessions == pytest.approx(weight.sum() ** 2 / (weight**2).sum())
        assert item.effective_sessions >= result.expected_sessions[state]
        assert 0 < item.shrinkage < 1
    np.testing.assert_array_equal(result.parameters.initial, probabilities[-1])
    np.testing.assert_array_equal(result.parameters.transition, TRANSITION)


def test_probabilities_pair_with_the_same_session_return() -> None:
    """Hard probabilities at t select exactly the returns stamped t, with no lead or lag."""

    values = np.random.default_rng(6).standard_normal((200, 2)) * 0.01
    second = (np.arange(200) % 2).astype(np.float64)
    values[1::2] *= 5
    model = _model()
    result = _calibrated(
        estimate_regime_parameters(
            _panel(values),
            _probability_rows(np.column_stack([1 - second, second]), [model]),
            [model],
        )
    )
    np.testing.assert_allclose(result.states[0].sample_log_mean, values[::2].mean(axis=0))
    np.testing.assert_allclose(result.states[1].sample_log_mean, values[1::2].mean(axis=0))


def test_state_shrinkage_reflects_sample_size_and_regime_difference() -> None:
    def intensity(ratio: float, stressed_sessions: int) -> float:
        rng = np.random.default_rng(7)
        stressed = np.arange(1000) >= 1000 - stressed_sessions
        values = rng.standard_normal((1000, 20)) * np.where(stressed, ratio, 1.0)[:, None]
        model = _model()
        rows = _probability_rows(np.column_stack([~stressed, stressed]).astype(float), [model])
        result = estimate_regime_parameters(_panel(values), rows, [model], min_state_sessions=2)
        return _calibrated(result).states[1].shrinkage

    assert intensity(1.0, 250) > 0.8  # no regime difference: use the pooled covariance
    assert intensity(2.0, 30) > 2 * intensity(2.0, 250)  # thin data
    # Pooled variance is 1.75 and the state's 4, so with Gaussian entry variances the squared
    # distance is 20 * 2.25^2 = 101 and the noise 420 * 16 / 250 = 27: 27 / (101 + 27) = 0.21.
    assert intensity(2.0, 250) == pytest.approx(0.21, abs=0.03)


def test_ewma_weights_recent_sessions_more_and_shrinks_toward_equal_weights() -> None:
    panel, _ = _regime_data()
    recent = estimate_ewma_parameters(panel, 0.97)
    sample = np.cov(panel.values, rowvar=False, aweights=0.97 ** np.arange(399, -1, -1))
    equally = estimate_market_parameters(panel).parameters.covariance
    assert 0 < recent.shrinkage < 1
    covariance = recent.parameters.covariance
    expected = (1 - recent.shrinkage) * sample + recent.shrinkage * equally
    np.testing.assert_allclose(covariance, expected, rtol=1e-10)
    # The history ends in a stressed block, so recent sessions are more volatile.
    assert covariance.trace() > equally.trace()
    np.testing.assert_allclose(recent.parameters.log_mean, -np.diag(covariance) / 2)
    for decay in (0.0, 1.0):
        with pytest.raises(ValueError, match="decay"):
            estimate_ewma_parameters(panel, decay)


def test_near_singular_state_covariances_stay_positive_semidefinite() -> None:
    panel, probabilities = _regime_data(sessions=120, assets=150)
    model = _model()
    result = _calibrated(
        estimate_regime_parameters(
            panel, _probability_rows(probabilities, [model]), [model], min_state_sessions=30
        )
    )
    for item in result.states:
        assert item.sample_condition_number == float("inf")
        assert np.isfinite(item.condition_number)


def test_regime_rows_after_as_of_and_later_models_change_nothing() -> None:
    panel, probabilities = _regime_data()
    model = _model()
    rows = _probability_rows(probabilities, [model])
    later = _model("later", means=CALM_FIRST[::-1] * 9, trained_through=_stamp(399))
    future = _probability_rows(np.tile([0.0, 1.0], (20, 1)), [later], first=400)
    clean = _calibrated(estimate_regime_parameters(panel, rows, [model]))
    dirty = _calibrated(estimate_regime_parameters(panel, rows + future, [model, later]))
    assert dirty.model_keys == ("a",)
    np.testing.assert_array_equal(clean.parameters.initial, dirty.parameters.initial)
    for left, right in zip(clean.parameters.regimes, dirty.parameters.regimes, strict=True):
        np.testing.assert_array_equal(left.covariance, right.covariance)


def test_in_sample_probabilities_are_rejected() -> None:
    panel, probabilities = _regime_data()
    model = _model(trained_through=_stamp(10))
    with pytest.raises(ValueError, match="trained before the bar"):
        estimate_regime_parameters(panel, _probability_rows(probabilities, [model]), [model])


def test_switched_labels_are_mapped_to_the_serving_model() -> None:
    panel, probabilities = _regime_data()
    old, serving = _model("old", means=CALM_FIRST[::-1]), _model("new")
    stored = probabilities.copy()
    stored[:200] = stored[:200, ::-1]  # the old model called the stressed state 0
    result = _calibrated(
        estimate_regime_parameters(panel, _probability_rows(stored, [old, serving]), [old, serving])
    )
    reference = _calibrated(
        estimate_regime_parameters(panel, _probability_rows(probabilities, [serving]), [serving])
    )
    assert result.remapped_model_keys == ("old",) and reference.remapped_model_keys == ()
    assert result.label_drift == 0.0
    for left, right in zip(result.parameters.regimes, reference.parameters.regimes, strict=True):
        np.testing.assert_array_equal(left.covariance, right.covariance)


def test_inconsistent_labels_are_reported() -> None:
    panel, probabilities = _regime_data()
    serving = _model("new")
    # Same order, but both states moved by 1.5 times the serving states' separation of 0.2.
    drifted = _model("old", means=CALM_FIRST + np.array([0.3, 0.0]))
    rows = _probability_rows(probabilities, [drifted, serving])
    result = estimate_regime_parameters(panel, rows, [drifted, serving])
    assert isinstance(result, RegimeUnavailable)
    assert result.reason == "inconsistent_labels" and "1.5 separations" in result.detail
    relaxed = estimate_regime_parameters(panel, rows, [drifted, serving], max_label_drift=2.0)
    assert _calibrated(relaxed).label_drift == pytest.approx(1.5)

    three = _model("old", means=np.zeros((3, 2)), transition=np.full((3, 3), 1 / 3))
    result = estimate_regime_parameters(panel, rows, [three, serving])
    assert isinstance(result, RegimeUnavailable)
    assert result.reason == "inconsistent_labels" and "3 states" in result.detail


class _Reader:
    def __init__(self, rows: list[dict[str, Any]], models: list[StoredRegimeModel]) -> None:
        self.rows, self.models = rows, models

    def read_point_in_time(self, family: ModelFamily, as_of: datetime) -> list[dict[str, Any]]:
        assert family == FAMILY
        return [row for row in self.rows if row["bar_end_at"] <= as_of]

    def family_models(self, family: ModelFamily) -> list[StoredRegimeModel]:
        return self.models


def test_degradation_reasons_are_explicit() -> None:
    panel, probabilities = _regime_data()
    model = _model()
    rows = _probability_rows(probabilities, [model])

    def reason(selected: list[dict[str, Any]], minimum: float = 63.0) -> str:
        result = calibrate_regimes(
            _Reader(selected, [model]), FAMILY, panel, min_state_sessions=minimum
        )
        assert isinstance(result, RegimeUnavailable)
        return result.reason

    assert reason([]) == "no_history"
    assert reason(rows[:-2]) == "stale"  # the last session is not covered
    assert reason(rows, minimum=300) == "thin_state"
    assert reason(rows[-2 * 5 :]) == "thin_state"  # history only just started


def test_history_starting_inside_the_window_uses_only_covered_sessions() -> None:
    panel, probabilities = _regime_data()
    model = _model()
    rows = _probability_rows(probabilities[100:], [model], first=100)
    result = _calibrated(estimate_regime_parameters(panel, rows, [model]))
    assert result.n_sessions == 300
    np.testing.assert_allclose(
        result.pooled.sample_log_mean, panel.values[100:].mean(axis=0), rtol=1e-12
    )


def test_malformed_regime_history_raises() -> None:
    panel, probabilities = _regime_data()
    model = _model()
    rows = _probability_rows(probabilities, [model])
    with pytest.raises(ValueError, match="gap"):
        estimate_regime_parameters(panel, rows[:100] + rows[102:], [model])
    with pytest.raises(ValueError, match="incomplete"):
        estimate_regime_parameters(panel, rows[:100] + rows[101:], [model])
    with pytest.raises(ValueError, match="conflicting"):
        estimate_regime_parameters(panel, [*rows, rows[0]], [model])
    with pytest.raises(ValueError, match="sum to one"):
        estimate_regime_parameters(panel, [{**rows[0], "probability": 0.9}, *rows[1:]], [model])
    with pytest.raises(ValueError, match="not in the family"):
        estimate_regime_parameters(panel, rows, [])
    with pytest.raises(ValueError, match="min_state_sessions"):
        estimate_regime_parameters(panel, rows, [model], min_state_sessions=0)


# --- Shared risk estimate ------------------------------------------------------------------------


class _Features:
    """Serves every row whatever the cutoff, so that only the calibration can hide later ones."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def read_as_of(self, as_of: datetime) -> list[dict[str, Any]]:
        return self.rows


def _shared(
    panel: ReturnPanel, regimes: RegimeSource | None, drift: DriftPolicy = "zero"
) -> CalibratedMarket:
    return calibrate_market(
        _Features(_rows(panel.values)),
        panel.instrument_ids,
        as_of=panel.as_of,
        lookback_sessions=len(panel.sessions),
        drift=drift,
        calendar=None,
        regimes=regimes,
    )


@pytest.mark.parametrize("drift", ["zero", "historical"])
def test_shared_estimate_without_regimes(drift: DriftPolicy) -> None:
    panel, _ = _regime_data()
    shared = _shared(panel, None, drift)
    direct = estimate_market_parameters(panel, drift=drift).parameters
    assert parameters_json(shared.parameters) == parameters_json(direct)
    assert shared.regimes is None and shared.fallback_reason is None
    assert shared.config == {
        "lookback_sessions": 400,
        "drift_policy": drift,
        "regime_conditioning": False,
    }
    assert shared.input_hash == sha256_bytes(f"{panel.data_hash}\nregime-free".encode())


@pytest.mark.parametrize("drift", ["zero", "historical"])
def test_shared_estimate_with_regimes(drift: DriftPolicy) -> None:
    panel, probabilities = _regime_data()
    model = _model()
    reader = _Reader(_probability_rows(probabilities, [model]), [model])
    shared = _shared(panel, RegimeSource(reader, FAMILY, "SPY"), drift)
    direct = _calibrated(calibrate_regimes(reader, FAMILY, panel, drift=drift)).parameters
    assert parameters_json(shared.parameters) == parameters_json(direct)
    assert shared.fallback_reason is None
    assert shared.config == {
        "lookback_sessions": 400,
        "drift_policy": drift,
        "regime_conditioning": True,
        "regime_instrument": "SPY",
        "regime_config_hash": FAMILY.config_hash,
        "min_state_sessions": 63.0,
        "max_label_drift": 1.0,
    }
    assert shared.input_hash == sha256_bytes(f"{panel.data_hash}\n{model.model_key}".encode())


def test_unusable_regimes_say_why_and_how_old_they_are() -> None:
    panel, probabilities = _regime_data()
    old, new = _model("old", means=CALM_FIRST + 0.05), _model("new", trained_through=_stamp(150))
    rows = _probability_rows(probabilities, [old, new])
    for selected, limits, reason, latest in (
        ([], {}, "no_history", None),
        (rows[: 2 * 390], {}, "stale", _stamp(389)),
        (rows, {"min_state_sessions": 300.0}, "thin_state", _stamp(399)),
        (rows, {"max_label_drift": 0.01}, "inconsistent_labels", _stamp(399)),
    ):
        reader = _Reader(selected, [old, new])
        shared = _shared(panel, RegimeSource(reader, FAMILY, "SPY", **limits))
        assert isinstance(shared.regimes, RegimeUnavailable)
        assert shared.fallback_reason == f"{reason}: {shared.regimes.detail}"
        assert shared.regimes.latest_probability == latest
        assert shared.regimes.trained_through == (None if latest is None else new.trained_through)
        assert shared.parameters is shared.market.parameters
        expected = sha256_bytes(f"{panel.data_hash}\n{shared.fallback_reason}".encode())
        assert shared.input_hash == expected


# --- Horizon covariance --------------------------------------------------------------------------


def test_horizon_covariance_matches_path_enumeration() -> None:
    means = np.array([[0.5, -0.1], [-1.0, 0.3]])
    covariances = np.array([[[1.0, 0.2], [0.2, 2.0]], [[4.0, -1.0], [-1.0, 3.0]]])
    markets = tuple(
        MarketParameters((1, 2), mean, covariance)
        for mean, covariance in zip(means, covariances, strict=True)
    )
    parameters = RegimeParameters(np.array([0.3, 0.7]), TRANSITION, markets)
    steps = 4
    first, second = np.zeros(2), np.zeros((2, 2))
    for path in product(range(2), repeat=steps + 1):  # path[0] is the last observed session
        chance = parameters.initial[path[0]] * np.prod(
            [TRANSITION[i, j] for i, j in pairwise(path)]
        )
        total = means[list(path[1:])].sum(axis=0)
        first += chance * total
        second += chance * (covariances[list(path[1:])].sum(axis=0) + np.outer(total, total))
    np.testing.assert_allclose(
        horizon_covariance(parameters, steps), second - np.outer(first, first), rtol=1e-12
    )
    np.testing.assert_array_equal(horizon_covariance(markets[0], 21), 21 * covariances[0])
    same = RegimeParameters(parameters.initial, TRANSITION, (markets[0], markets[0]))
    np.testing.assert_allclose(horizon_covariance(same, 21), 21 * covariances[0], rtol=1e-12)
    with pytest.raises(ValueError, match="n_steps"):
        horizon_covariance(markets[0], 0)
