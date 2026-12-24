"""Simulation check and command-line tests."""

from __future__ import annotations

import numpy as np
import pytest

from monte_carlo.cli import main
from monte_carlo.contracts import MarketParameters, SimulationConfig
from monte_carlo.service import check_simulation
from monte_carlo.simulators import simulate_gbm

COVARIANCE = np.array([[1e-4, 5e-5], [5e-5, 4e-4]])
MARKET = MarketParameters((1, 2), np.array([1e-4, -2e-4]), COVARIANCE)


@pytest.mark.parametrize("antithetic", [True, False])
def test_check_accepts_a_faithful_simulation(antithetic: bool) -> None:
    config = SimulationConfig(n_paths=20_000, n_steps=10, seed=1, antithetic=antithetic)
    check = check_simulation(simulate_gbm(MARKET, config), MARKET)
    assert check.max_mean_error < 4.5
    assert check.max_volatility_relative_error < 0.03
    assert check.max_correlation_error < 0.03


def test_check_exposes_wrong_parameters() -> None:
    config = SimulationConfig(n_paths=20_000, n_steps=10, seed=1)
    wrong = MarketParameters((1, 2), MARKET.log_mean + 1e-3, np.diag(np.diag(COVARIANCE)) * 4)
    check = check_simulation(simulate_gbm(MARKET, config), wrong)
    assert check.max_mean_error > 10
    assert check.max_volatility_relative_error > 0.4
    assert check.max_correlation_error > 0.2


def test_as_of_must_be_timezone_aware(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as failure:
        main(["--as-of", "2026-09-04T21:00:00"])
    assert failure.value.code == 2
    assert "UTC offset" in capsys.readouterr().err
