"""Calibrate, simulate, verify and store one Stage 5 scenario run."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from sqlalchemy import Engine, select

from config.settings import MonteCarloSettings
from data_pipeline.ingestion.calendars import SessionCalendar
from data_pipeline.schema.hashing import sha256_bytes
from data_pipeline.schema.tables import instruments
from feature_engineering.persistence import FeatureRepository
from monte_carlo.artifacts import ConfigValue, ScenarioRecord
from monte_carlo.calibration import (
    DEFAULT_MAX_LABEL_DRIFT,
    DEFAULT_MIN_STATE_SESSIONS,
    RegimeCalibration,
    calibrate_regimes,
    estimate_market_parameters,
    read_return_panel,
)
from monte_carlo.contracts import (
    MarketParameters,
    RegimeParameters,
    ScenarioSet,
    SimulationConfig,
)
from monte_carlo.diagnostics import (
    correlation_error,
    gbm_horizon_moments,
    regime_horizon_moments,
    simulated_moments,
)
from monte_carlo.paths import attach_paths
from monte_carlo.persistence import ScenarioRepository, ScenarioSummary, summarize_scenarios
from monte_carlo.simulators import simulate_gbm, simulate_regime_switching
from regime_detection.persistence import RegimeRepository
from regime_detection.service import WalkForwardConfig, model_family

SIMULATOR_NAME = "gaussian_market"
SIMULATOR_VERSION = 1


@dataclass(frozen=True)
class SimulationCheck:
    """Largest deviations of the simulated horizon moments from their exact values.

    ``max_mean_error`` is in standard errors of the simulated mean.
    """

    max_mean_error: float
    max_volatility_relative_error: float
    max_correlation_error: float


@dataclass(frozen=True)
class ScenarioRun:
    record: ScenarioRecord
    summaries: tuple[ScenarioSummary, ...]
    check: SimulationCheck
    created: bool


def resolve_instruments(engine: Engine, symbols: Sequence[str]) -> dict[str, int]:
    """Active instrument ids in ``symbols`` order; unknown symbols raise."""

    with engine.connect() as connection:
        found = {
            row.canonical_symbol: int(row.instrument_id)
            for row in connection.execute(
                select(instruments.c.canonical_symbol, instruments.c.instrument_id).where(
                    instruments.c.canonical_symbol.in_(tuple(symbols)),
                    instruments.c.active.is_(True),
                )
            )
        }
    unknown = [symbol for symbol in symbols if symbol not in found]
    if unknown:
        raise ValueError(f"unknown or inactive instruments: {unknown}")
    return {symbol: found[symbol] for symbol in symbols}


def check_simulation(
    scenarios: ScenarioSet, parameters: MarketParameters | RegimeParameters
) -> SimulationCheck:
    """Compare simulated moments over the full horizon with the exact ones."""

    steps = scenarios.config.n_steps
    exact = (
        gbm_horizon_moments(parameters, steps)
        if isinstance(parameters, MarketParameters)
        else regime_horizon_moments(parameters, steps)
    )
    simulated = simulated_moments(scenarios)
    # Antithetic pairs cancel exactly in a regime-free mean, leaving only rounding noise.
    noise = 1e-12 * np.sqrt(np.diag(exact.covariance))
    error = np.abs(simulated.mean - exact.mean) / np.maximum(simulated.mean_standard_error, noise)
    volatility = np.sqrt(np.diag(simulated.covariance) / np.diag(exact.covariance)) - 1.0
    return SimulationCheck(
        max_mean_error=float(error.max()),
        max_volatility_relative_error=float(np.abs(volatility).max()),
        max_correlation_error=float(correlation_error(scenarios, exact).max_absolute_error),
    )


def run_scenarios(
    engine: Engine,
    *,
    as_of: datetime,
    settings: MonteCarloSettings,
    regime_config: WalkForwardConfig,
    regime_symbol: str,
    calendar: SessionCalendar | None,
    min_state_sessions: float = DEFAULT_MIN_STATE_SESSIONS,
    max_label_drift: float = DEFAULT_MAX_LABEL_DRIFT,
) -> ScenarioRun:
    """Run the configured simulation as of ``as_of``.

    With regime conditioning on, ``regime_symbol``'s stored Stage 3 states drive the simulation.
    If they are unusable the run falls back to regime-free parameters and records why. The reason
    is also part of ``input_hash``, so repeating the run once regimes exist is a new run instead of
    a conflict with the stored one.
    """

    ids = resolve_instruments(engine, settings.instruments)
    panel = read_return_panel(
        FeatureRepository(engine),
        tuple(ids.values()),
        as_of=as_of,
        lookback_sessions=settings.lookback_sessions,
        calendar=calendar,
    )
    calibration: dict[str, ConfigValue] = {
        "lookback_sessions": settings.lookback_sessions,
        "drift_policy": settings.drift_policy,
        "regime_conditioning": settings.regime_conditioning,
    }
    parameters: MarketParameters | RegimeParameters | None = None
    fallback: str | None = None
    source = "regime-free"
    if settings.regime_conditioning:
        regime_id = resolve_instruments(engine, (regime_symbol,))[regime_symbol]
        family = model_family(regime_config, regime_id)
        calibration |= {
            "regime_instrument": regime_symbol,
            "regime_config_hash": family.config_hash,
            "min_state_sessions": min_state_sessions,
            "max_label_drift": max_label_drift,
        }
        regimes = calibrate_regimes(
            RegimeRepository(engine),
            family,
            panel,
            drift=settings.drift_policy,
            min_state_sessions=min_state_sessions,
            max_label_drift=max_label_drift,
        )
        if isinstance(regimes, RegimeCalibration):
            parameters, source = regimes.parameters, regimes.serving_model_key
        else:
            fallback = source = f"{regimes.reason}: {regimes.detail}"
    if parameters is None:
        parameters = estimate_market_parameters(panel, drift=settings.drift_policy).parameters
    simulation = SimulationConfig(
        n_paths=settings.n_paths,
        n_steps=settings.n_steps,
        seed=settings.seed,
        antithetic=settings.antithetic,
    )
    scenarios = (
        simulate_gbm(parameters, simulation)
        if isinstance(parameters, MarketParameters)
        else simulate_regime_switching(parameters, simulation)
    )
    record = attach_paths(
        ScenarioRecord(
            simulator_name=SIMULATOR_NAME,
            simulator_version=SIMULATOR_VERSION,
            parameters=parameters,
            simulation=simulation,
            calibration_config=calibration,
            input_hash=sha256_bytes(f"{panel.data_hash}\n{source}".encode()),
            as_of=panel.sessions[-1],
            fallback_reason=fallback,
        ),
        scenarios,
        settings.output_dir if settings.store_paths else None,
    )
    summaries = summarize_scenarios(scenarios, settings.summary_horizons, settings.quantiles)
    created, _ = ScenarioRepository(engine).save(record, summaries)
    return ScenarioRun(record, summaries, check_simulation(scenarios, parameters), created)
