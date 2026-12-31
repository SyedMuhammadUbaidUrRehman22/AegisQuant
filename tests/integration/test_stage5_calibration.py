"""Stored Stage 2 features and Stage 3 regimes -> Stage 5 parameters, on PostgreSQL."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime

import numpy as np
import pytest
from sqlalchemy import Engine, update

from feature_engineering.persistence import FeatureRepository
from feature_engineering.tables import feature_values
from monte_carlo.calibration import (
    RegimeCalibration,
    RegimeUnavailable,
    ReturnPanel,
    calibrate_regimes,
    estimate_market_parameters,
    read_return_panel,
)
from monte_carlo.service import read_calibration
from regime_detection.persistence import RegimeRepository
from regime_detection.service import materialize_regimes, model_family
from tests.integration.test_stage3_materialization import (
    CONFIG,
    SESSIONS,
    _bar_end,
    _seed,
)

AS_OF_SESSION = 200
TWO_STATES = replace(CONFIG, max_states=2)


def _panel(engine: Engine, instrument_id: int, as_of: datetime) -> ReturnPanel:
    # The fixture trades every calendar day, so no exchange calendar applies.
    return read_return_panel(
        FeatureRepository(engine),
        [instrument_id],
        as_of=as_of,
        lookback_sessions=150,
        calendar=None,
    )


def _materialize(engine: Engine, session: int) -> None:
    report = materialize_regimes(
        engine, as_of=_bar_end(session), config=TWO_STATES, symbols=("SPY",)
    )
    assert report.passed


@pytest.mark.database
def test_stored_features_and_regimes_become_point_in_time_parameters(clean_engine: Engine) -> None:
    instrument_id = _seed(clean_engine)
    family = model_family(TWO_STATES, instrument_id)
    repository = RegimeRepository(clean_engine)
    as_of = _bar_end(AS_OF_SESSION)
    panel = _panel(clean_engine, instrument_id, as_of)

    missing = calibrate_regimes(repository, family, panel)
    assert isinstance(missing, RegimeUnavailable) and missing.reason == "no_history"

    _materialize(clean_engine, AS_OF_SESSION - 5)
    stale = calibrate_regimes(repository, family, panel)
    assert isinstance(stale, RegimeUnavailable) and stale.reason == "stale"

    _materialize(clean_engine, SESSIONS - 1)  # history now extends past as_of

    def calibrate(selected: ReturnPanel) -> RegimeCalibration:
        # The short fixture has thin states and few refits; the limits have their own unit tests.
        result = calibrate_regimes(
            repository, family, selected, min_state_sessions=5, max_label_drift=10
        )
        assert isinstance(result, RegimeCalibration), result
        return result

    result = calibrate(panel)
    stored = repository.read_point_in_time(family, as_of)
    latest = [row for row in stored if row["bar_end_at"] == as_of]
    assert {row["model_key"] for row in latest} == {result.serving_model_key}
    np.testing.assert_array_equal(result.parameters.initial, [row["probability"] for row in latest])
    model, _, _ = repository.load_model(result.serving_model_key)
    np.testing.assert_array_equal(result.parameters.transition, model.transmat)
    assert result.trained_through < as_of
    assert result.n_sessions == len({row["bar_end_at"] for row in stored})
    calm, stressed = (item.covariance[0, 0] for item in result.parameters.regimes)
    assert calm < stressed

    with clean_engine.begin() as connection:
        connection.execute(
            update(feature_values)
            .where(feature_values.c.bar_end_at > as_of, feature_values.c.value.is_not(None))
            .values(value=feature_values.c.value * 5)
        )
    replayed = _panel(clean_engine, instrument_id, as_of)
    assert replayed.data_hash == panel.data_hash
    assert (
        estimate_market_parameters(replayed).parameters.covariance[0, 0]
        == (estimate_market_parameters(panel).parameters.covariance[0, 0])
    )
    assert calibrate(replayed).parameters.regimes[1].covariance[0, 0] == stressed


@pytest.mark.database
def test_the_service_reads_the_same_returns_without_everything_else(clean_engine: Engine) -> None:
    """It asks only for the returns of its instruments, which is much faster over many years."""

    ids = {symbol: _seed(clean_engine, symbol) for symbol in ("SPY", "QQQ")}
    as_of = _bar_end(AS_OF_SESSION)
    market = read_calibration(
        clean_engine,
        as_of=as_of,
        symbols=("QQQ",),
        lookback_sessions=150,
        drift="zero",
        regime_conditioning=False,
        regime_config=TWO_STATES,
        regime_symbol="SPY",
        calendar=None,
    )
    assert market.panel.instrument_ids == (ids["QQQ"],)
    assert market.panel.data_hash == _panel(clean_engine, ids["QQQ"], as_of).data_hash
