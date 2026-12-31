"""Current holdings worked out by hand, and the command without a database."""

import json
from dataclasses import replace
from datetime import datetime, timedelta
from unittest.mock import Mock

import numpy as np
import pytest

from config import load_settings
from config.settings import Settings
from execution_engine import persistence
from monte_carlo.calibration import ReturnPanel
from portfolio_optimization import cli, service
from portfolio_optimization.contracts import (
    OptimizationError,
    RegimeStatus,
    TargetPortfolio,
    drift_weights,
    one_way_turnover,
)
from portfolio_optimization.service import (
    HeldWeights,
    PortfolioRun,
    Strategy,
    accepted_portfolios,
    current_holdings,
    run_portfolio,
)
from regime_detection.service import WalkForwardConfig
from risk_engine.account import AccountHistory
from tests.unit.test_portfolio_artifacts import AS_OF, BEST, _problem, _record

SESSIONS = tuple(AS_OF + timedelta(days=day) for day in range(5))


def test_prices_move_the_weights() -> None:
    """From 50%, 30% and 20%: one asset doubles, one stays, one halves. The total becomes 1.4."""

    returns = np.log([[1.25, 1.0, 0.5], [1.6, 1.0, 1.0]])
    moved = drift_weights(np.array([0.5, 0.3, 0.2]), returns)
    np.testing.assert_allclose(moved, np.array([1.0, 0.3, 0.1]) / 1.4, rtol=1e-12)


def _panel() -> ReturnPanel:
    """The first asset gains tenfold in session 1, then 20%, 50% and 100%; the second is flat."""

    gross = np.array([[1.0, 1.0], [10.0, 1.0], [1.2, 1.0], [1.5, 1.0], [2.0, 1.0]])
    return ReturnPanel((7, 3), SESSIONS, np.log(gross), SESSIONS[-1])


@pytest.mark.parametrize(
    ("decided", "expected"),
    [
        # Traded in session 1, after its tenfold gain. Then 1.2 * 1.5 * 2 = 3.6 on 62.5%.
        (0, [6 / 7, 1 / 7]),
        # Traded in session 3, so only the last session's doubling counts.
        (2, [10 / 13, 3 / 13]),
        # Traded in the last session: nothing has moved since.
        (3, [5 / 8, 3 / 8]),
    ],
)
def test_holdings_move_from_the_session_after_the_trade(
    decided: int, expected: list[float]
) -> None:
    last = _record(as_of=SESSIONS[decided])
    np.testing.assert_allclose(current_holdings(last, _panel()), expected, rtol=1e-12)


def test_holdings_older_than_the_returns_are_refused() -> None:
    last = _record(as_of=SESSIONS[0] - timedelta(days=1))
    with pytest.raises(ValueError, match="run a date closer to it first"):
        current_holdings(last, _panel())


def test_only_accepted_portfolios_were_bought() -> None:
    """Rows have no order. The run on the date itself does not count, so nobody asks about it."""

    runs = {"third": SESSIONS[3], "first": SESSIONS[0], "today": SESSIONS[4], "vetoed": SESSIONS[2]}
    repository = Mock(runs_after=Mock(return_value=runs), load=lambda key: key)
    verdicts = {"first": True, "vetoed": False, "third": True}
    bought = accepted_portfolios(repository, "family", SESSIONS[4], verdicts.__getitem__)
    assert list(bought) == ["third", "first"]


def test_holdings_are_unknown_while_a_portfolio_is_not_judged() -> None:
    runs = {"first": SESSIONS[0], "open": SESSIONS[2]}
    repository = Mock(runs_after=Mock(return_value=runs), load=lambda key: key)
    verdicts = {"first": True, "open": None}
    bought = accepted_portfolios(repository, "family", SESSIONS[4], verdicts.__getitem__)
    with pytest.raises(ValueError, match="the portfolio for 2026-12-06 has not been judged"):
        next(bought)


def _start(
    monkeypatch: pytest.MonkeyPatch,
    held_weights: HeldWeights | None,
    accepted: bool | None = True,
) -> np.ndarray | None:
    """The holdings that a run in session 4 starts from, after a portfolio of session 3."""

    panel = Mock(sessions=SESSIONS, instrument_ids=(7, 3), values=_panel().values)
    strategy = Mock(calibrate=Mock(return_value=Mock(panel=panel)))
    repository = Mock(
        runs_after=Mock(return_value={"last": SESSIONS[3]}),
        load=Mock(return_value=_record(as_of=SESSIONS[3])),
    )
    # Stop as soon as the problem is built: nothing is solved or stored.
    build = Mock(side_effect=InterruptedError)
    monkeypatch.setattr(service, "PortfolioRepository", Mock(return_value=repository))
    monkeypatch.setattr(service, "build_problem", build)
    with pytest.raises(InterruptedError):
        run_portfolio(
            Mock(),
            strategy,
            as_of=SESSIONS[4],
            is_accepted=lambda _: accepted,
            held_weights=held_weights,
        )
    holdings: np.ndarray | None = build.call_args.args[2]
    return holdings


def test_a_run_starts_from_the_account_and_not_from_the_last_accepted_portfolio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The last accepted portfolio, 62.5% and 37.5%, was bought only in part."""

    real = np.array([0.2, 0.1])
    held_weights = Mock(return_value=real)
    assert _start(monkeypatch, held_weights) is real
    held_weights.assert_called_once_with(SESSIONS[4], (7, 3))
    # An account that holds nothing, for example after a liquidation, starts from nothing.
    assert _start(monkeypatch, lambda *_: None) is None
    # Without an account the portfolio counts as bought, as the evaluations assume.
    np.testing.assert_array_equal(_start(monkeypatch, None), BEST)


def test_a_portfolio_that_is_not_judged_blocks_the_next_one_with_an_account_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="has not been judged"):
        _start(monkeypatch, lambda *_: BEST, accepted=None)


def _account(session: datetime) -> AccountHistory:
    return AccountHistory((session,), np.array([1000.0]), {3: 250.0, 7: 600.0}, 150.0)


def test_the_holdings_are_those_at_the_cutoff(monkeypatch: pytest.MonkeyPatch) -> None:
    read = Mock(return_value=_account(AS_OF))
    monkeypatch.setattr(persistence, "read_account", read)
    engine = Mock()
    held = persistence.read_held_weights(engine, AS_OF, (7, 3))
    read.assert_called_once_with(engine, AS_OF)
    np.testing.assert_array_equal(held, [0.6, 0.25])
    read.return_value = None
    assert persistence.read_held_weights(engine, AS_OF, (7, 3)) is None


def test_the_holdings_are_unknown_until_the_account_is_settled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = _account(AS_OF - timedelta(days=1))
    monkeypatch.setattr(persistence, "read_account", lambda *_: before)
    with pytest.raises(ValueError, match="run `python -m execution_engine settle` first"):
        persistence.read_held_weights(Mock(), AS_OF, (7, 3))


def _install(
    monkeypatch: pytest.MonkeyPatch, outcome: PortfolioRun | Exception
) -> tuple[Mock, Mock, Settings]:
    """Give the command two ETFs and a fake run; no database is reached."""

    shipped = load_settings("dev", environ={"AEGISQUANT_DATABASE_PASSWORD": "unused"})
    two = shipped.monte_carlo.model_copy(update={"instruments": ("TLT", "SPY")})
    settings = shipped.model_copy(update={"monte_carlo": two})
    engine, run = Mock(), Mock(side_effect=[outcome])
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "create_engine", lambda *args, **kwargs: engine)
    monkeypatch.setattr(cli, "run_portfolio", run)
    return engine, run, settings


def test_command_runs_the_configured_strategy_and_prints_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Already at its best, but for a trace of trading that the solver leaves behind.
    held = np.array([0.625 + 2e-9, 0.375 - 2e-9])
    target = TargetPortfolio((7, 3), BEST, cash_weight=0.0, turnover=one_way_turnover(BEST, held))
    record = _record(problem=_problem(previous_weights=held), target=target)
    outcome = PortfolioRun(record, AS_OF - timedelta(days=30), created=True)
    engine, run, settings = _install(monkeypatch, outcome)
    decisions = Mock()
    monkeypatch.setattr(cli, "RiskRepository", decisions)
    assert cli.main(["--as-of", "2026-12-04T16:00:00-05:00"]) == 0
    decisions.assert_called_once_with(engine)
    strategy = run.call_args.args[1]
    held_weights = run.call_args.kwargs["held_weights"]
    run.assert_called_once_with(
        engine,
        strategy,
        as_of=AS_OF,
        is_accepted=decisions.return_value.is_accepted,
        held_weights=held_weights,
    )
    # The command always starts from the account, here one that was never opened.
    read = Mock(return_value=None)
    monkeypatch.setattr(persistence, "read_account", read)
    assert held_weights(AS_OF, (7, 3)) is None
    read.assert_called_once_with(engine, AS_OF)
    regime = settings.regime_detection
    assert replace(strategy, calendar=None) == Strategy(
        symbols=("TLT", "SPY"),
        lookback_sessions=settings.monte_carlo.lookback_sessions,
        settings=settings.portfolio_optimization,
        regime_config=WalkForwardConfig(**regime.model_dump(exclude={"instruments"})),
        regime_symbol="SPY",
        calendar=None,
    )
    assert strategy.calendar.code == "XNYS"
    engine.dispose.assert_called_once_with()
    assert json.loads(capsys.readouterr().out) == {
        "portfolio_key": record.portfolio_key,
        "as_of": "2026-12-04T21:00:00+00:00",
        "previous_as_of": "2026-11-04T21:00:00+00:00",
        "created": True,
        "risk_estimate": "regime",
        "fallback_reason": None,
        "regime_signal_age_sessions": 0,
        "regime_model_age_sessions": 17,
        "turnover": 0.0,
        "weights": {"TLT": 0.625, "SPY": 0.375},
    }


def test_command_succeeds_and_warns_when_regimes_are_unusable(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    record = _record(regimes=RegimeStatus("stale: 3 sessions", 3, 17))
    _install(monkeypatch, PortfolioRun(record, None, created=False))
    assert cli.main(["--as-of", "2026-12-04T21:00:00Z"]) == 0
    assert "portfolio.regime_fallback reason=stale: 3 sessions" in caplog.text
    printed = json.loads(capsys.readouterr().out)
    assert printed["fallback_reason"] == "stale: 3 sessions"
    assert printed["risk_estimate"] == "normal"
    assert printed["previous_as_of"] is None and printed["turnover"] is None


def test_command_prints_no_weights_when_the_solve_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    engine, _, _ = _install(monkeypatch, OptimizationError("the solver stopped"))
    with pytest.raises(OptimizationError):
        cli.main(["--as-of", "2026-12-04T21:00:00Z"])
    engine.dispose.assert_called_once_with()
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("argv", [[], ["--as-of", "yesterday"], ["--as-of", "2026-12-04T21:00:00"]])
def test_command_rejects_missing_malformed_or_naive_cutoffs(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as failure:
        cli.main(argv)
    assert failure.value.code == 2
