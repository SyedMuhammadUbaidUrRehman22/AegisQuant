"""Scenario summaries checked by hand, and validation that needs no database."""

import math
from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pytest
from sqlalchemy import create_engine

from monte_carlo.artifacts import ScenarioRecord
from monte_carlo.contracts import MarketParameters, ScenarioSet, SimulationConfig
from monte_carlo.persistence import ScenarioRepository, ScenarioSummary, summarize_scenarios

CONFIG = SimulationConfig(n_paths=4, n_steps=2, seed=0)


def _scenarios() -> ScenarioSet:
    """Instrument 7 has gross returns (1.0, 1.2, 1.4, 1.6) then doubles; instrument 3 is flat."""

    returns = np.zeros((4, 2, 2))
    returns[:, 0, 0] = np.log([1.4, 1.0, 1.6, 1.2])
    returns[:, 1, 0] = math.log(2.0)
    return ScenarioSet((7, 3), returns, CONFIG)


def _record(paths_hash: str | None = "c" * 64) -> ScenarioRecord:
    return ScenarioRecord(
        "gbm",
        1,
        MarketParameters((7, 3), np.zeros(2), np.eye(2)),
        CONFIG,
        {},
        "a" * 64,
        datetime(2026, 12, 23, tzinfo=UTC),
        paths_hash=paths_hash,
    )


def test_summaries_match_hand_calculations() -> None:
    summaries = summarize_scenarios(_scenarios(), (1, 2), (0.25, 0.5, 0.9))
    assert [(item.horizon_sessions, item.instrument_id) for item in summaries] == [
        (1, 7),
        (1, 3),
        (2, 7),
        (2, 3),
    ]
    first, flat, second, _ = summaries
    # Returns 0.0, 0.2, 0.4, 0.6: mean 0.3, variance (0.09 + 0.01 + 0.01 + 0.09) / 4 = 0.05.
    assert first.mean == pytest.approx(0.3)
    assert first.standard_deviation == pytest.approx(math.sqrt(0.05))
    # Linear interpolation at ranks 0.75, 1.5 and 2.7 of 0..3.
    assert first.quantile_levels == (0.25, 0.5, 0.9)
    assert first.quantile_values == pytest.approx((0.15, 0.3, 0.54))
    # Cumulative, not per session: gross 2.0, 2.4, 2.8, 3.2.
    assert second.mean == pytest.approx(1.6)
    assert second.standard_deviation == pytest.approx(2 * math.sqrt(0.05))
    assert second.quantile_values == pytest.approx((1.3, 1.6, 2.08))
    assert (flat.mean, flat.standard_deviation, flat.quantile_values) == (0.0, 0.0, (0.0,) * 3)


def test_last_horizon_agrees_with_the_contract_and_input_is_unchanged() -> None:
    rng = np.random.default_rng(1)
    scenarios = ScenarioSet((7, 3), rng.normal(0, 0.02, (4, 2, 2)), CONFIG)
    before = scenarios.log_returns.copy()
    summary = summarize_scenarios(scenarios, [2], [0.5])[1]
    assert summary.mean == pytest.approx(scenarios.terminal_returns()[:, 1].mean(), rel=1e-12)
    np.testing.assert_array_equal(scenarios.log_returns, before)


@pytest.mark.parametrize("horizons", [(), (0, 1), (2, 1), (1, 1), (1, 3)])
def test_invalid_horizons_are_rejected(horizons: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="horizons"):
        summarize_scenarios(_scenarios(), horizons, (0.5,))


@pytest.mark.parametrize("quantiles", [(), (0.0,), (1.0,), (0.5, 0.1), (0.5, 0.5), (math.nan,)])
def test_invalid_quantiles_are_rejected(quantiles: tuple[float, ...]) -> None:
    with pytest.raises(ValueError):
        summarize_scenarios(_scenarios(), (1,), quantiles)


def test_overflowing_returns_are_rejected() -> None:
    scenarios = replace(_scenarios(), log_returns=np.full((4, 2, 2), 600.0))
    with pytest.raises(ValueError, match="finite"):
        summarize_scenarios(scenarios, (2,), (0.5,))


def test_summary_rejects_misaligned_or_nonfinite_values() -> None:
    with pytest.raises(ValueError, match="same length"):
        ScenarioSummary(1, 1, 0.0, 0.0, (0.1, 0.5), (0.0,))
    with pytest.raises(ValueError, match="finite"):
        ScenarioSummary(1, 1, math.nan, 0.0, (0.5,), (0.0,))


def test_save_validates_before_connecting() -> None:
    # Nothing listens on this port, so reaching the database would raise OperationalError.
    repository = ScenarioRepository(create_engine("postgresql+psycopg://x:x@127.0.0.1:1/x"))
    summaries = summarize_scenarios(_scenarios(), (1, 2), (0.5,))
    with pytest.raises(ValueError, match="paths_hash"):
        repository.save(_record(None), summaries)
    for incomplete in ((), summaries[:-1], (*summaries, summaries[0])):
        with pytest.raises(ValueError, match="every instrument"):
            repository.save(_record(), incomplete)
    beyond = [replace(item, horizon_sessions=item.horizon_sessions + 1) for item in summaries]
    with pytest.raises(ValueError, match="n_steps"):
        repository.save(_record(), beyond)
    for batch_size in (0, 5_001):
        with pytest.raises(ValueError, match="batch size"):
            repository.save(_record(), summaries, batch_size=batch_size)
    with pytest.raises(ValueError, match="timezone-aware"):
        repository.latest_run("f" * 64, datetime(2026, 1, 1))
