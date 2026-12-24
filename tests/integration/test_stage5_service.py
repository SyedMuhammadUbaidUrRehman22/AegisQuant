"""Stored features and regimes -> simulated, verified and stored scenarios, on PostgreSQL."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import Engine

from config.settings import MonteCarloSettings
from monte_carlo.contracts import MarketParameters, RegimeParameters
from monte_carlo.paths import load_paths
from monte_carlo.persistence import ScenarioRepository
from monte_carlo.service import ScenarioRun, run_scenarios
from tests.integration.test_stage5_calibration import (
    AS_OF_SESSION,
    TWO_STATES,
    _bar_end,
    _materialize,
    _seed,
)


@pytest.mark.database
def test_run_falls_back_then_conditions_on_regimes_and_replays(
    clean_engine: Engine, tmp_path: Path
) -> None:
    _seed(clean_engine)
    as_of = _bar_end(AS_OF_SESSION)
    # model_construct skips the rule that output_dir lies under data/.
    settings = MonteCarloSettings.model_construct(
        instruments=("SPY",),
        lookback_sessions=150,
        drift_policy="zero",
        regime_conditioning=True,
        n_paths=4000,
        n_steps=10,
        antithetic=True,
        seed=0,
        summary_horizons=(1, 10),
        quantiles=(0.05, 0.5, 0.95),
        store_paths=True,
        output_dir=tmp_path,
    )

    def run() -> ScenarioRun:
        return run_scenarios(
            clean_engine,
            as_of=as_of,
            settings=settings,
            regime_config=TWO_STATES,
            regime_symbol="SPY",
            calendar=None,
            min_state_sessions=5,
            max_label_drift=10,
        )

    fallback = run()
    assert fallback.created and isinstance(fallback.record.parameters, MarketParameters)
    assert fallback.record.fallback_reason is not None
    assert fallback.record.fallback_reason.startswith("no_history")

    _materialize(clean_engine, AS_OF_SESSION)
    conditioned = run()
    assert conditioned.created and isinstance(conditioned.record.parameters, RegimeParameters)
    assert conditioned.record.fallback_reason is None
    assert conditioned.record.as_of == as_of
    assert conditioned.check.max_mean_error < 4.5
    assert conditioned.check.max_volatility_relative_error < 0.1

    replay = run()
    assert not replay.created and replay.record.scenario_key == conditioned.record.scenario_key
    stored = ScenarioRepository(clean_engine).load(conditioned.record.scenario_key)
    assert load_paths(stored, tmp_path).regimes is not None
