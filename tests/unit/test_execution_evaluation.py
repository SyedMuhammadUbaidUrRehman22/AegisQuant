"""The Stage 8 evaluation on small made-up prices, with numbers worked out by hand."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import numpy as np
import pytest

from config.settings import ExecutionEngineSettings
from data_pipeline.ingestion.calendars import SessionCalendar
from execution_engine.broker import SimulatedBroker
from execution_engine.contracts import Books, Liquidity, MarketBar, Order
from execution_engine.evaluation import protocol, report
from execution_engine.evaluation.account import (
    AccountRun,
    Propose,
    follow,
    trade_with_even_volume,
)
from execution_engine.evaluation.costs import (
    after_first_purchase,
    check_costs,
    largest_orders,
    published_cost,
    summarize_costs,
)
from execution_engine.evaluation.history import MarketHistory
from execution_engine.evaluation.replays import describe_run
from execution_engine.evaluation.rules import DrawdownRules, EngineRules, propose_ewma
from execution_engine.evaluation.second_calculation import account_values
from monte_carlo.calibration import (
    CalibratedMarket,
    RegimeUnavailable,
    ReturnPanel,
    calibrate_panel,
)
from portfolio_optimization.contracts import FloatArray
from portfolio_optimization.cvxpy_models import optimize_mean_variance
from portfolio_optimization.evaluation.strategies import strategy_inputs
from risk_engine.account import Exposure
from risk_engine.contracts import LimitCheck, Outcome
from risk_engine.kill_switch import KillSwitch, Trip

START = datetime(2024, 1, 2, 21, tzinfo=UTC)
FREE = protocol.EXECUTION.model_copy(
    update={"half_spread": 0.0, "temporary_impact": 0.0, "permanent_impact": 0.0}
)
WITHOUT_BUFFER = FREE.model_copy(update={"cash_buffer": 0.0})
SPREAD_ONLY = FREE.model_copy(update={"half_spread": 0.01, "cash_buffer": 0.02})


def market_of(
    closes: FloatArray,
    *,
    symbols: Sequence[str] = ("SPY", "SHY"),
    volume: int = 1_000_000_000,
    opens: FloatArray | None = None,
    dividends: Mapping[tuple[int, int], float] | None = None,
) -> MarketHistory:
    """``closes`` has a row per session of the history and a column per instrument, numbered from 1.
    The session before the first one has the same prices. ``dividends`` are by row and instrument.
    """

    closes = np.vstack([closes[:1], closes])
    opens = closes if opens is None else np.vstack([opens[:1], opens])
    stamps = [START + timedelta(days=number) for number in range(len(closes))]
    items = tuple(range(1, len(symbols) + 1))
    bars = [
        {
            item: MarketBar(
                item,
                stamp,
                float(opens[row, item - 1]),
                float(closes[row, item - 1]),
                volume,
                (dividends or {}).get((row - 1, item), 0.0),
            )
            for item in items
        }
        for row, stamp in enumerate(stamps)
    ]
    panel = ReturnPanel(items, tuple(stamps[1:]), np.diff(np.log(closes), axis=0), stamps[-1])
    return MarketHistory(tuple(symbols), panel, bars)


def one_etf(prices: Sequence[float], volume: int = 1_000_000_000) -> MarketHistory:
    """SPY at ``prices`` and SHY always at 50."""

    return market_of(np.column_stack([prices, np.full(len(prices), 50.0)]), volume=volume)


def random_market(sessions: int, symbols: Sequence[str], seed: int, volume: int) -> MarketHistory:
    rng = np.random.default_rng(seed)
    closes = 100.0 * np.exp(rng.normal(0.0, 0.02, (sessions, len(symbols))).cumsum(axis=0))
    opens = closes * np.exp(rng.normal(0.0, 0.005, closes.shape))
    paid = {(row, 1): 0.75 for row in range(10, sessions, 30)}
    return market_of(closes, symbols=symbols, volume=volume, opens=opens, dividends=paid)


def all_in_spy(session: int, held: FloatArray | None) -> FloatArray:
    return np.array([1.0, 0.0])


class DrawdownOnly:
    """A stand-in for the risk engine: only the kill switch and the drawdown count."""

    def judge(
        self, session: int, target: FloatArray, held: FloatArray | None, switch: KillSwitch
    ) -> tuple[Outcome, tuple[LimitCheck, ...]]:
        return ("accepted" if switch.trip is None else "vetoed"), ()

    def exposure(self, session: int, positions: Mapping[int, float]) -> Exposure | None:
        gross = math.fsum(positions.values())
        return Exposure(gross, 0.02 * gross, 0.03 * gross)

    def may_recover(
        self, session: int, held: FloatArray | None, trip: Trip, drawdown: float
    ) -> bool:
        return held is None or drawdown <= 0.15


# A crash at session 10 and a rise at session 50, with a decision every 21 sessions.
CRASH = [100.0] * 10 + [84.0] * 40 + [90.0] * 60
DECISIONS = [0, 21, 42, 63, 84]


def replay_crash(
    after_trip: protocol.AfterTrip,
    settings: ExecutionEngineSettings = WITHOUT_BUFFER,
) -> tuple[AccountRun, MarketHistory]:
    market = one_etf(CRASH)
    rules = DrawdownOnly()
    return (
        follow(
            market, DECISIONS, all_in_spy, settings=settings, rules=rules, after_trip=after_trip
        ),
        market,
    )


def test_a_trip_halts_trading_and_keeps_the_positions() -> None:
    """$1,000,000 buys 10,000 shares at 100. At 84 the drawdown is 16%, above the limit."""

    run, market = replay_crash("hold")
    assert [trip.session for trip in run.trips] == [market.panel.sessions[10]]
    assert run.trips[0].drawdown == pytest.approx(0.16)
    assert run.values[[0, 1, 9, 10, 49, 50]].tolist() == [1e6, 1e6, 1e6, 840e3, 840e3, 900e3]
    assert not run.liquidations
    assert [item.outcome for item in run.judgements] == [
        "accepted",
        "vetoed",
        "vetoed",
        "vetoed",
        "accepted",
    ]


def test_trading_resumes_at_the_first_decision_63_sessions_after_the_trip() -> None:
    """At session 63 the drawdown is back at 10%, but only 53 sessions have passed."""

    run, market = replay_crash("hold")
    recovery = run.recoveries[0]
    assert len(run.recoveries) == 1
    assert recovery.day == market.day(84)
    assert recovery.drawdown == pytest.approx(0.10)
    assert run.halted == tuple(range(11, 85))
    assert sorted(run.targets) == [0, 84]


def test_the_account_stays_halted_while_the_trigger_is_not_resolved() -> None:
    market = one_etf([100.0] * 10 + [84.0] * 100)
    run = follow(
        market, DECISIONS, all_in_spy, settings=FREE, rules=DrawdownOnly(), after_trip="hold"
    )
    assert run.trips and not run.recoveries
    assert run.halted[-1] == run.sessions[-1]


def test_a_liquidation_sells_everything_in_the_session_after_the_trip() -> None:
    """With 2% left in cash and a cost of 1%: 9,800 shares are bought at 101, which leaves $10,200.
    At 84 they are worth $823,200. They are sold at 83.16 and bring $814,968."""

    run, market = replay_crash("liquidate", SPREAD_ONLY)
    result = run.results[0]
    assert (result.session, result.outcome) == (market.panel.sessions[11], "completed")
    assert run.values[1] == 990_200.0
    assert run.values[10] == 833_400.0
    # The rise to 90 at session 50 no longer matters. Nothing is held until the recovery.
    assert set(run.values[11:85].tolist()) == {825_168.0}
    assert run.trips[0].drawdown == pytest.approx(1 - 833_400 / 1_000_000)

    described = describe_run(run, market, np.zeros(len(CRASH)), {})
    sale, back = described.liquidations[0], described.recoveries[0]
    assert (sale.started, sale.ended) == (market.day(10), market.day(11))
    assert sale.dollars_sold == pytest.approx(814_968.0)
    assert sale.cost == pytest.approx(8_232.0)
    assert sale.market_move == pytest.approx(0.0)
    # 98% of $825,168 buys 8,985 shares at 90, for 90.90 each.
    assert back.day == market.day(84)
    assert back.dollars_traded == pytest.approx(8_985 * 90.9)
    assert back.cost == pytest.approx(8_985 * 0.9)


def test_a_liquidation_that_the_volume_slows_down_takes_two_sessions() -> None:
    """20% of 30,000 shares are 6,000 a day, and about 9,950 are held."""

    market = one_etf(CRASH, volume=30_000)
    run = follow(
        market, DECISIONS, all_in_spy, settings=FREE, rules=DrawdownOnly(), after_trip="liquidate"
    )
    assert run.results[0].outcome == "completed"
    assert run.results[0].session == market.panel.sessions[12]


def test_a_trip_cancels_what_is_left_of_an_open_purchase() -> None:
    """10% of 10,000 shares a day would need about ten sessions, but the crash comes at the third.
    Nothing trades afterwards, and what was bought is kept."""

    prices = [100.0] * 3 + [20.0] * 40
    market = one_etf(prices, volume=10_000)
    run = follow(market, [0], all_in_spy, settings=FREE, rules=DrawdownOnly(), after_trip="hold")
    assert run.trips[0].session == market.panel.sessions[3]
    (order,) = run.orders
    assert order.state.status == "cancelled"
    assert 0 < order.state.filled <= 3_000
    assert max(fill.session for fill in order.fills) <= market.panel.sessions[3]
    assert run.values[-1] == 0.0  # Outside of the run.
    assert run.values[24 - 2] == 1e6 - 80.0 * sum(
        fill.quantity for fill in order.fills if fill.session < market.panel.sessions[3]
    )


def test_without_a_switch_trading_goes_on_through_the_crash() -> None:
    run, _ = replay_crash("no switch")
    assert sorted(run.targets) == DECISIONS
    assert not run.trips and not run.halted


def test_an_order_does_not_know_later_prices() -> None:
    first, second = (random_market(60, ("SPY", "SHY"), 3, 1_000_000) for _ in range(2))
    changed = list(second.bars)
    for row in range(24, len(changed)):
        changed[row] = {
            item: replace(bar, open=3 * bar.open, close=3 * bar.close)
            for item, bar in changed[row].items()
        }
    closes = np.array([[bars[item].close for item in (1, 2)] for bars in changed])
    other = MarketHistory(
        second.symbols, replace(second.panel, values=np.diff(np.log(closes), axis=0)), changed
    )

    def orders(market: MarketHistory) -> list[Order]:
        run = follow(market, [0, 21], lambda *_: np.array([0.5, 0.5]), settings=protocol.EXECUTION)
        return [item.state.order for item in run.orders]

    # The decision at session 21 is made before the first changed price, that of session 23.
    assert orders(first) == orders(other)
    assert len(orders(first)) > 2


def test_the_second_calculation_follows_fills_and_dividends() -> None:
    """100 shares bought at 10.01 leave $8,999. A dividend of 0.5 pays $50, and 40 shares are sold
    at 11.99."""

    known = Liquidity(1, 10.0, 0.01, 1e6)
    stamps = [START + timedelta(days=number) for number in range(4)]
    broker = SimulatedBroker(
        FREE.model_copy(update={"half_spread": 0.001}), Books(Decimal(10_000), {})
    )
    source = "a" * 64
    broker.submit(Order(1, "buy", 100, "rebalance", "twap", stamps[0], 10.0, source))
    fills = list(broker.trade({1: MarketBar(1, stamps[1], 10, 10, 10**6)}, {1: known}))
    broker.submit(Order(1, "sell", 40, "rebalance", "twap", stamps[2], 12.0, source))
    fills += broker.trade({1: MarketBar(1, stamps[3], 12, 12, 10**6)}, {1: known})
    values = account_values(
        10_000.0,
        fills,
        sessions=stamps,
        instrument_ids=(1,),
        closes=np.array([[10.0], [10.0], [11.0], [12.0]]),
        dividends=np.array([[0.0], [9.0], [0.5], [0.0]]),
    )
    # The dividend of the day of the purchase belongs to somebody else.
    expected = [10_000, 8_999 + 1_000, 9_049 + 1_100, 9_049 + 40 * 11.988 + 720]
    assert values.tolist() == pytest.approx(expected)


@pytest.mark.parametrize("seed", range(4))
def test_both_calculations_of_the_value_agree_on_random_prices(seed: int) -> None:
    """With impact, dividends, orders that take days, and random weights."""

    market = random_market(120, ("SPY", "QQQ", "SHY"), seed, volume=40_000)
    rng = np.random.default_rng(seed)
    weights = {session: rng.dirichlet(np.ones(3)) for session in DECISIONS}
    runner = report._Runner(market)
    run = runner.run(DECISIONS, lambda session, _: weights[session])
    assert run.dividends and any(len({f.session for f in item.fills}) > 1 for item in run.orders)
    assert runner.largest_gap < report.VALUE_TOLERANCE


def test_an_account_whose_two_values_differ_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    market = random_market(60, ("SPY", "SHY"), 0, 1_000_000)
    monkeypatch.setattr(
        report, "account_values", lambda *args, **kwargs: 1.00001 * account_values(*args, **kwargs)
    )
    with pytest.raises(report.ValuesDiffer, match=r"differ by 1\.00e-05"):
        report._Runner(market).run([0, 21], all_in_spy)


def test_the_published_formula() -> None:
    """1% of the volume at a volatility of 1%: 0.01^0.6 is 0.0630957, so the cost is
    0.01 * (0.142 * 0.0630957 + 0.157 * 0.01) = 0.0105296%."""

    known = Liquidity(1, 50.0, 0.01, 1_000_000.0)
    assert published_cost(10_000, known) == pytest.approx(0.000105296, rel=1e-5)
    with pytest.raises(ValueError, match="known volume"):
        published_cost(10_000, replace(known, volume=0.0))


@pytest.mark.parametrize(
    ("half_spread", "conclusion"),
    [
        (0.0, "The simulation is too optimistic"),
        (0.0002, "Plausible, and Stage 6's assumption was cautious enough at this size"),
        (0.0006, "Stage 6's returns after costs were too high"),
    ],
)
def test_the_cost_test(half_spread: float, conclusion: str) -> None:
    """Without impact, an order costs exactly half the spread, whatever the market does."""

    market = random_market(90, ("SPY", "SHY"), 1, volume=100_000_000)
    settings = FREE.model_copy(update={"half_spread": half_spread})
    weights = {0: np.array([0.5, 0.5]), 21: np.array([0.7, 0.3]), 42: np.array([0.2, 0.8])}
    run = follow(market, list(weights), lambda session, _: weights[session], settings=settings)
    tested = after_first_purchase(run)
    assert len(run.orders) - len(tested) == 2
    summary = summarize_costs(tested, market)
    assert summary.cost == pytest.approx(half_spread, abs=2e-6)
    test = check_costs(summary)
    assert 0 < test.lowest < 0.0002 and test.highest == 0.0005
    assert test.conclusion == conclusion


def test_shares_that_never_traded_are_shown() -> None:
    """At most 13 intervals of a tenth of 1,000 shares can trade in each of the 22 sessions."""

    market = one_etf([100.0] * 30, volume=1_000)
    run = follow(market, [0], all_in_spy, settings=FREE)
    summary = summarize_costs(run.orders, market)
    filled = run.orders[0].state.filled
    assert 0 < filled <= 22 * 100
    assert (summary.never_finished, summary.unfinished_first_day) == (1, 1)
    assert summary.unfilled_shares == 9_950 - filled
    assert summary.unfilled_dollars == 100.0 * summary.unfilled_shares
    assert summary.longest_sessions == 0
    assert summary.published_cost is None  # The volume was not known at the first session.


def test_the_largest_order_is_the_one_with_the_largest_share_of_a_session() -> None:
    market = one_etf([100.0] * 60, volume=1_000_000)
    weights = {0: np.array([0.5, 0.5]), 21: np.array([0.4, 0.6])}
    run = follow(market, [0, 21], lambda session, _: weights[session], settings=FREE)
    first, second = largest_orders(run.orders, market, 2)
    # Half of $995,000 is 9,950 shares at 50 and 4,975 at 100.
    assert (first.symbol, first.filled, first.share) == ("SHY", 9_950, 0.00995)
    assert (second.symbol, second.filled, second.day) == ("SPY", 4_975, market.day(1))


def test_even_volume_gives_every_interval_the_same_share() -> None:
    """130,000 of 13,000,000 shares are 1% of every interval, so each part costs a tenth of the
    volatility."""

    settings = FREE.model_copy(update={"temporary_impact": 1.0})
    broker = SimulatedBroker(settings, Books(Decimal(10_000_000_000), {}))
    broker.submit(Order(1, "buy", 130_000, "rebalance", "twap", START, 1_000.0, "a" * 64))
    session = START + timedelta(days=1)
    fills = trade_with_even_volume(settings.volume_curve)(
        broker,
        {1: MarketBar(1, session, 1_000.0, 1_000.0, 13_000_000)},
        {1: Liquidity(1, 1_000.0, 0.02, 13_000_000.0)},
        None,
    )
    assert [fill.quantity for fill in fills] == [10_000] * 13
    assert [float(fill.price) for fill in fills] == pytest.approx([1_002.0] * 13, abs=1e-3)


def test_without_costs_the_account_is_stage_6s_calculation() -> None:
    """Prices move neither within a session nor between a decision and its trade here, and the
    account is so large that whole shares do not matter. Only the cost that Stage 6 takes is left:
    without it, the account is worth more by just that."""

    moves = random_market(120, ("SPY", "QQQ", "SHY"), 5, 1).panel.values.copy()
    moves[[session + 1 for session in DECISIONS]] = 0.0
    market = market_of(100.0 * np.exp(moves.cumsum(axis=0)), symbols=("SPY", "QQQ", "SHY"))
    weights = {
        session: np.random.default_rng(session).dirichlet(np.ones(3)) for session in DECISIONS
    }
    settings = FREE.model_copy(update={"cash_buffer": 0.0, "starting_cash": Decimal(10**10)})
    run = follow(market, DECISIONS, lambda session, _: weights[session], settings=settings)
    compared = report.compare_with_stage_6(run, market, DECISIONS, np.zeros(120))
    account, stage_6 = compared.measures[report.SIMULATED], compared.measures[report.STAGE_6]
    assert account.turnover == pytest.approx(stage_6.turnover, abs=1e-6)
    assert account.cost == pytest.approx(0.0, abs=1e-6) and stage_6.cost > 0.001
    assert compared.largest_gap == pytest.approx(stage_6.cost, rel=2e-3)


def test_ewma_is_the_strategy_of_stage_6() -> None:
    """Stage 6 prepares it together with the strategies that use regimes. A tenth is cash here."""

    market = random_market(1_270, ("SPY", "TLT", "GLD", "SHY", "LQD"), 2, 1_000_000)
    known = market.known_returns(1_265, 1_260)
    assert known is not None
    without = calibrate_panel(known, drift="zero", regimes=None)
    unavailable = RegimeUnavailable("no_history", "none are stored")
    calibrated = CalibratedMarket(known, without.market, unavailable, without.config)
    held = np.array([0.2, 0.2, 0.2, 0.2, 0.1])
    problem = replace(strategy_inputs(calibrated).problems["ewma"], previous_weights=held)
    proposed = propose_ewma(market, [1_265])(1_265, held)
    assert np.array_equal(proposed, optimize_mean_variance(problem).weights)


def test_nothing_held_has_no_risk_and_can_recover() -> None:
    """After a full sale the drawdown never recovers, but the VaR is known to be zero."""

    market = random_market(30, ("SPY", "SHY"), 0, 1_000_000)
    trip = Trip(market.panel.sessions[3], 0.2)
    held = np.array([0.5, 0.4])
    for rules in (EngineRules(market), DrawdownRules(market)):
        assert rules.exposure(20, {}) == Exposure(0.0, 0.0, 0.0)
        assert rules.exposure(20, {1: 100.0}) is None  # Fewer than 1,260 returns.
        assert rules.may_recover(20, None, trip, 0.2)
    early = DrawdownRules(market)
    assert not early.may_recover(20, held, trip, 0.16)
    assert early.may_recover(20, held, trip, 0.15)


def test_a_recovery_needs_a_small_drawdown_or_a_small_var() -> None:
    """A quarter in SPY, which moves by 3% a day, has a VaR near 2.33 * 0.75% = 1.75%. That is above
    the limit of a recovery, 1.25%, and below the one of a portfolio, 2.5%."""

    rng = np.random.default_rng(0)
    moves = rng.normal(0.0, (0.03, 0.0002, 0.0002, 0.0002, 0.0002), (1_270, 5))
    market = market_of(
        100.0 * np.exp(moves.cumsum(axis=0)), symbols=("SPY", "TLT", "GLD", "SHY", "LQD")
    )
    rules, trip = EngineRules(market), Trip(market.panel.sessions[3], 0.2)
    risky, calm = np.array([0.25, 0.2, 0.2, 0.2, 0.1]), np.array([0.0, 0.2, 0.2, 0.2, 0.2])
    assert not rules.may_recover(1_265, risky, trip, 0.16)
    assert rules.may_recover(1_265, risky, trip, 0.15)
    assert rules.may_recover(1_265, calm, trip, 0.16)
    # Every other limit must hold as well: 26% in one ETF is too much.
    assert not rules.may_recover(1_265, np.array([0.0, 0.26, 0.2, 0.2, 0.2]), trip, 0.15)


def small_evaluation() -> report.EvaluationReport:
    market = random_market(130, ("SPY", "SHY"), 7, 50_000_000)

    def tilt(session: int, held: FloatArray | None) -> FloatArray:
        return np.array([0.8, 0.2]) if session % 2 else np.array([0.3, 0.7])

    strategies: dict[str, Propose] = {
        "ewma": tilt,
        "equal_weight": lambda session, held: np.array([0.5, 0.5]),
    }
    rules = DrawdownOnly()
    return report.evaluate(
        market,
        strategies,
        decisions=[21, 42, 63, 84],
        early_decisions=[0, 21],
        rules=rules,
        early_rules=rules,
        crises={"covid": (market.day(40), market.day(60))},
    )


def test_the_report_holds_every_part_of_the_protocol() -> None:
    result = small_evaluation()
    assert list(result.sizes) == ["$1,000,000", "$10,000,000", "$100,000,000"]
    assert {name: list(item) for name, item in result.schedules.items()} == {
        report.ASSUMED_VOLUME: ["vwap", "twap", "almgren_chriss"],
        report.EVEN_VOLUME: ["vwap", "twap", "almgren_chriss"],
    }
    # A larger account has a larger share of the volume, so its impact is higher.
    costs = [item.cost for item in result.sizes.values()]
    assert costs == sorted(costs)
    assert list(result.against_stage_6) == ["ewma", "equal_weight"]
    assert list(result.replays) == ["ewma", "equal_weight", "equal_weight_2008"]
    for replayed in result.replays.values():
        assert list(replayed.runs) == list(protocol.RUNS)
    assert list(result.replays["ewma"].runs["hold"].measures) == ["all", "covid"]
    assert list(result.replays["equal_weight_2008"].runs["hold"].measures) == ["all"]

    written = json.loads(result.to_json())
    assert written["conclusion"] == result.conclusion
    text = result.to_markdown()
    for part in (result.conclusion, "`$100,000,000`", "even volume", "`liquidate`", "matched"):
        assert part in text


def test_two_runs_write_the_same_report() -> None:
    assert small_evaluation().to_json() == small_evaluation().to_json()


def test_other_returns_are_refused() -> None:
    market = random_market(30, ("SPY", "SHY"), 0, 1_000_000)
    with pytest.raises(ValueError, match="fixed for 2fd4aa194cb7"):
        report.run_protocol(market, SessionCalendar("XNYS"))
