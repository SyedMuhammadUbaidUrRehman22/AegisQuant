"""What the report says, and when an account in memory has to give up."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from datetime import date
from typing import Any

import numpy as np
import pytest

from backtesting.evaluation import protocol
from backtesting.evaluation.accounts import USE_REGIMES, StrategyRun, _Account
from backtesting.evaluation.measures import Confidence, Performance
from backtesting.evaluation.report import (
    EvaluationReport,
    Event,
    StrategyReport,
    _daily_exposure,
)
from config import load_settings
from execution_engine.evaluation.account import trade_session
from execution_engine.evaluation.history import MarketHistory
from risk_engine.account import Exposure
from tests.unit.test_execution_evaluation import WITHOUT_BUFFER, DrawdownOnly, one_etf


def _strategy(sharpe: float, *events: Event) -> StrategyReport:
    whole = Performance(3_486, 2.5, 0.0912, 0.12, sharpe, sharpe * 1.4, -0.187, 1.234, 0.00056)
    covid = Performance(51, -0.0731, -0.31, 0.4, -1.5, -1.9, -0.1422, 2.5, 0.0011)
    average = {"equity": 0.4, "bond": 0.35, "commodity": 0.2, "cash": 0.05, "var": 0.0111}
    crash = {"equity": 0.1, "bond": 0.5, "commodity": 0.1, "cash": 0.3, "var": 0.0222}
    return StrategyReport(
        performance={"all": whole, "covid": covid},
        confidence=Confidence((0.11, 1.22), (0.17, 1.79), 0.83),
        exposure={"all": average, "2020": crash},
        highest_var=0.0333,
        halted=77,
        events=events,
    )


def _report(**changes: Any) -> EvaluationReport:
    events = (
        Event(date(2020, 3, 16), "tripped at a drawdown of 16.0%"),
        Event(date(2020, 7, 1), "recovered at a drawdown of 9.0%"),
    )
    strategies = {name: _strategy(0.6) for name in protocol.STRATEGIES}
    strategies |= {"regime": _strategy(0.65, *events), "equal_weight": _strategy(0.7)}
    values: dict[str, Any] = {
        "code": "git:abc",
        "uncommitted": False,
        "loaded_by": ("git:old", "git:older"),
        "data_hash": "d" * 64,
        "settings_hash": "5" * 64,
        "decisions": 166,
        "first_return": date(2013, 1, 7),
        "last_return": date(2026, 11, 13),
        "compared_closes": 3_488,
        "best_by_luck": 0.392,
        "strategies": strategies,
    }
    return EvaluationReport(**(values | changes))


def _row(text: str, start: str, *, table: int = 0) -> list[str]:
    """The cells of the row that begins with ``start``, in the given table with such a row."""

    found = [line for line in text.splitlines() if line.startswith(f"| {start} |")]
    return [cell.strip() for cell in found[table].strip("|").split("|")][1:]


def test_every_number_stands_in_its_own_column() -> None:
    text = _report().to_markdown()
    assert _row(text, "Strategy")[:5] == [
        "Return",
        "Volatility",
        "Sharpe ratio",
        "95% range",
        "Better than luck",
    ]
    assert _row(text, "`regime`") == [
        "9.12%",
        "12.00%",
        "0.65",
        "0.11 to 1.22",
        "83%",
        "0.91",
        "0.17 to 1.79",
        "-18.70%",
        "123%",
        "0.056%",
    ]
    covid = ["-7.31%", "40.00%", "-1.50", "-1.90", "-14.22%", "250%", "0.110%"]
    assert _row(text, "`regime`", table=1) == covid
    assert _row(text, "`regime`", table=2) == ["40.0%", "35.0%", "20.0%", "5.0%", "1.11%", "3.33%"]
    assert _row(text, "2020") == ["10.0%", "50.0%", "10.0%", "30.0%", "2.22%"]
    # The whole time is not a year.
    assert "| all |" not in text
    assert _row(text, "`regime`", table=3) == [
        "77",
        "2020-03-16 tripped at a drawdown of 16.0%<br>2020-07-01 recovered at a drawdown of 9.0%",
    ]
    assert _row(text, "`ewma`", table=3) == ["77", "nothing"]


def test_the_report_corrects_for_the_best_of_eight_and_names_only_known_periods() -> None:
    text = _report().to_markdown()
    assert "**The best of the 8 is `equal_weight`.**" in text
    assert "above 0.39 is 83%" in text
    assert "## From 2020-02-19 to 2020-04-30" in text
    assert "2022-01-03" not in text
    assert "loaded by: `git:old`, `git:older`" in text
    assert "not committed" not in text
    assert (
        "`git:abc`, with changes that are not committed" in _report(uncommitted=True).to_markdown()
    )


def test_a_number_that_is_not_one_is_never_written() -> None:
    broken = _strategy(float("nan"))
    with pytest.raises(ValueError, match="JSON"):
        _report(strategies={"regime": broken}).to_json()


def test_the_limits_on_regimes_apply_to_the_strategies_that_use_them() -> None:
    assert USE_REGIMES == ("regime", "regime_risk_aversion")


class _Rules(DrawdownOnly):
    """Only the kill switch counts. It notes the positions whose risk somebody asked for."""

    settings = load_settings("dev", environ={}).risk_engine

    def __init__(self) -> None:
        self.measured: list[dict[int, float]] = []

    def exposure(self, session: int, positions: Mapping[int, float]) -> Exposure | None:
        self.measured.append({item: round(value) for item, value in positions.items()})
        return super().exposure(session, positions)


def _crashed(volume: int, low: float = 84.0) -> _Account:
    """An ETF falls from 100 to ``low`` at session 10 and stands at 90 from session 30 on.

    ``volume`` is that of a session from the 20th on. The third decision is the first one that the
    rule does not wait for.
    """

    market = one_etf([100.0] * 10 + [low] * 20 + [90.0] * 60)
    thin = [
        {item: replace(bar, volume=volume) for item, bar in bars.items()} if row > 20 else bars
        for row, bars in enumerate(market.bars)
    ]
    rules: Any = _Rules()
    return _Account(
        MarketHistory(market.symbols, market.panel, thin),
        WITHOUT_BUFFER,
        rules,
        after_trip="hold",
        trade=trade_session,
        first=0,
        recovery_after_sessions=42 - 10,
        sell_down_to=0.9,
    )


def _follow(account: _Account, last: int, *target: float) -> None:
    for session in range(last + 1):
        if session:
            account.settle(session)
        if session % 21 == 0:
            account.decide(session, lambda _, held: np.array(target))


def test_a_position_above_its_limit_is_sold_down_before_trading_goes_on() -> None:
    account = _crashed(1_000_000_000)
    _follow(account, 62, 1.0, 0.0)
    assert account.weights[0].tolist() == [0.0, 0.0]
    assert account.weights[9].tolist() == [1.0, 0.0]
    assert account.weights[42].tolist() == [1.0, 0.0]
    # 90% of the limit of 25% are left. The drawdown was 10%, but the recovery has to wait.
    np.testing.assert_allclose(account.weights[43], [0.225, 0.0], atol=1e-4)
    assert account.switch.trip is not None
    assert not account.recoveries

    _follow_on(account, 63, 84)
    assert [item.day for item in account.recoveries] == [account.market.day(63)]
    # What was decided at the recovery is not traded, but that of the next date is.
    np.testing.assert_allclose(account.weights[84], [0.225, 0.0], atol=1e-4)
    assert sorted(account.targets) == [0, 84]


def _follow_on(account: _Account, first: int, last: int) -> None:
    for session in range(first, last + 1):
        account.settle(session)
        if session % 21 == 0:
            account.decide(session, lambda _, held: np.array([1.0, 0.0]))


def test_the_second_sale_of_a_date_counts_with_the_first() -> None:
    """The risk engine has to know what is on sale already, or both together could be too much."""

    account = _crashed(1_000_000_000, low=65.0)
    _follow(account, 42, 0.5, 0.5)
    orders = [item.order for item in account.open_orders.values()]
    assert [(item.instrument_id, item.purpose) for item in orders] == [
        (1, "risk_reduction"),
        (2, "risk_reduction"),
    ]
    first, second = (item.quantity for item in orders)
    rules: Any = account.rules
    both_done = {1: (5_000 - first) * 90, 2: (10_000 - second) * 50}
    assert both_done in rules.measured


def test_a_sale_that_is_still_open_at_the_next_date_ends_the_comparison() -> None:
    """The run on the database would do something else then, and nothing says what is right."""

    account = _crashed(1_000)
    with pytest.raises(RuntimeError, match="a sale is still open on 2024-03-06"):
        _follow(account, 63, 1.0, 0.0)


def test_the_exposure_is_by_group_with_the_var_of_the_risk_engine() -> None:
    """The stand-in for the risk engine says 2% for the VaR of any holdings, and 3% for the CVaR."""

    account = _crashed(1_000_000_000)
    _follow(account, 42, 0.5, 0.25)
    run = StrategyRun(account.finish(range(2, 43)), account.weights)
    rules: Any = account.rules
    rules.market = account.market
    found = _daily_exposure(run, rules)
    assert list(found) == ["equity", "bond", "commodity", "cash", "var"]
    at_close = {name: daily[1] for name, daily in found.items()}
    assert at_close == pytest.approx(
        {"equity": 0.5, "bond": 0.25, "commodity": 0.0, "cash": 0.25, "var": 0.02 * 0.75}
    )
