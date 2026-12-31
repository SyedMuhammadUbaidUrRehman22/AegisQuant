"""Emergency liquidation, with positions and prices worked out by hand."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from config.settings import ExecutionEngineSettings, LiquidationSettings
from execution_engine import liquidation as module
from execution_engine.contracts import (
    Algorithm,
    Books,
    Liquidity,
    Order,
    OrderState,
    OrderStatus,
)
from execution_engine.liquidation import (
    Liquidation,
    LiquidationResult,
    judge_progress,
    liquidation_orders,
)
from risk_engine.account import Exposure
from risk_engine.trading_state import Authorization

START = datetime(2026, 9, 4, 20, tzinfo=UTC)
PRICES = {7: 50.0, 12: 20.0}
LIQUIDITY = {item: Liquidity(item, price, 0.01, 1e6) for item, price in PRICES.items()}
SETTINGS = ExecutionEngineSettings(
    starting_cash=Decimal(1_000_000),
    algorithm="vwap",
    volume_curve=(0.5, 0.5),
    max_participation=0.1,
    cash_buffer=0.005,
    half_spread=0.0002,
    temporary_impact=1.0,
    permanent_impact=0.314,
    risk_aversion=1e-6,
    liquidity_sessions=20,
    liquidation=LiquidationSettings(fraction=1.0, max_participation=0.2, max_sessions=5),
)


@pytest.fixture(autouse=True)
def _simple_choice_of_algorithm(monkeypatch: pytest.MonkeyPatch) -> None:
    def choose(preferred: Algorithm, liquidity: Liquidity) -> Algorithm:
        return preferred if liquidity.volume > 0 else "twap"

    monkeypatch.setattr(module, "choose_algorithm", choose)


def _start(fraction: float = 1.0, positions: Mapping[int, int] | None = None) -> Liquidation:
    """100 shares at $50 and 51 at $20 are $6,020."""

    held = positions or {7: 100, 12: 51}
    return Liquidation(
        session=START,
        authorization=Authorization("A. Person", "The data provider is wrong"),
        policy=LiquidationSettings(fraction=fraction, max_participation=0.2, max_sessions=5),
        positions=held,
        gross=sum(count * PRICES[item] for item, count in held.items()),
        before=Exposure(gross=6020.0, var=90.0, cvar=120.0),
    )


def _filled(started: Liquidation, **filled: int) -> tuple[OrderState, ...]:
    """The orders with these shares sold, for example ``i7=40``; the others are filled."""

    states = []
    for order in liquidation_orders(started, LIQUIDITY, SETTINGS):
        sold = filled.get(f"i{order.instrument_id}", order.quantity)
        states.append(OrderState(order, sold, "filled" if sold == order.quantity else "open"))
    return tuple(states)


def _judge(
    started: Liquidation,
    held: Mapping[int, int],
    orders: tuple[OrderState, ...],
    *,
    day: int = 1,
    prices: Mapping[int, float] = PRICES,
    after: Exposure | None = None,
) -> LiquidationResult | None:
    return judge_progress(
        started,
        session=START + timedelta(days=day),
        sessions_since_start=day,
        books=Books(Decimal(1000), held),
        orders=orders,
        gross=sum(count * prices.get(item, 10.0) for item, count in held.items()),
        after=after,
    )


def _failure(result: LiquidationResult | None) -> str:
    assert result is not None and result.outcome == "failed"
    return result.reason


def test_a_split_ends_it_and_says_so_first() -> None:
    """The other position is sold. Without the reason, 200 shares would look like a purchase."""

    started = _start()
    orders = tuple(
        item.after_cancellation() if item.remaining else item for item in _filled(started, i7=0)
    )
    result = judge_progress(
        started,
        session=START + timedelta(days=1),
        sessions_since_start=1,
        books=Books(Decimal(1000), {7: 200}),
        orders=orders,
        gross=5_000.0,
        after=None,
        split=(7,),
    )
    assert _failure(result).startswith("instrument 7 was split")
    assert "Still held: 200 shares of instrument 7" in _failure(result)


# What is started


def test_the_record_survives_json_with_the_same_key() -> None:
    for started in (_start(0.5), replace(_start(), before=None)):
        restored = Liquidation.from_json(json.loads(json.dumps(started.to_json())))
        assert restored == started
        assert restored.liquidation_key == started.liquidation_key


def test_the_key_depends_on_the_content_and_not_on_the_order_or_time_zone() -> None:
    started = _start()
    local = START.astimezone(tz=None)
    same = replace(started, session=local, positions={12: 51, 7: 100})
    assert same.liquidation_key == started.liquidation_key
    assert replace(started, positions={7: 100, 12: 50}).liquidation_key != started.liquidation_key
    assert _start(0.5).liquidation_key != started.liquidation_key


def test_a_liquidation_needs_positions_a_value_and_a_time_zone() -> None:
    started = _start()
    with pytest.raises(ValueError, match="nothing is held"):
        replace(started, positions={})
    with pytest.raises(ValueError, match="whole shares"):
        replace(started, positions={7: 0})
    for gross in (0.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="gross"):
            replace(started, gross=gross)
    with pytest.raises(ValueError, match="timezone-aware"):
        replace(started, session=datetime(2026, 9, 4, 20))


# What is sold


def test_everything_is_sold_with_the_configured_algorithm() -> None:
    started = _start()
    assert liquidation_orders(started, LIQUIDITY, SETTINGS) == tuple(
        Order(item, "sell", count, "liquidation", "vwap", START, price, started.liquidation_key)
        for item, count, price in ((7, 100, 50.0), (12, 51, 20.0))
    )


@pytest.mark.parametrize(
    ("fraction", "held", "sold"),
    [(0.5, 100, 50), (0.5, 51, 26), (0.5, 1, 1), (0.07, 100, 7), (0.01, 3, 1), (1.0, 51, 51)],
)
def test_a_fraction_is_rounded_up_to_whole_shares(fraction: float, held: int, sold: int) -> None:
    (order,) = liquidation_orders(_start(fraction, {7: held}), LIQUIDITY, SETTINGS)
    assert order.quantity == sold


def test_a_position_without_liquidity_is_sold_at_its_last_price() -> None:
    known = {7: LIQUIDITY[7]}
    orders = liquidation_orders(_start(), known, SETTINGS, prices={7: 1.0, 12: 19.0})
    assert [(item.algorithm, item.decision_price) for item in orders] == [
        ("vwap", 50.0),
        ("twap", 19.0),
    ]


def test_a_position_without_any_price_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match=r"no price is known for the instruments \[12\]"):
        liquidation_orders(_start(), {7: LIQUIDITY[7]}, SETTINGS)


# How it ends


def test_a_liquidation_over_three_sessions_completes_only_at_the_end() -> None:
    started = _start()
    assert _judge(started, {7: 60, 12: 11}, _filled(started, i7=40, i12=40), day=1) is None
    assert _judge(started, {7: 15}, _filled(started, i7=85), day=2) is None
    result = _judge(started, {}, _filled(started), day=3, after=Exposure(0.0, 0.0, 0.0))
    assert result == LiquidationResult(
        liquidation_key=started.liquidation_key,
        session=START + timedelta(days=3),
        outcome="completed",
        reason="every order is filled and the exposure fell. Nothing is held any more",
        gross=0.0,
        after=Exposure(0.0, 0.0, 0.0),
    )


def test_a_partial_policy_completes_with_the_rest_still_held() -> None:
    """Half of 51 shares is 26, so 25 are left. Together $3,000 of $6,020 are."""

    started = _start(0.5)
    result = _judge(started, {7: 50, 12: 25}, _filled(started), after=Exposure(3000.0, 45.0, 60.0))
    assert result is not None and (result.outcome, result.gross) == ("completed", 3000.0)
    assert "Still held: 50 shares of instrument 7, 25 shares of instrument 12" in result.reason


def test_an_unknown_risk_does_not_stop_it_but_is_mentioned() -> None:
    started = _start()
    result = _judge(started, {}, _filled(started), after=None)
    assert result is not None and result.outcome == "completed"
    assert "VaR and CVaR could not be compared" in result.reason


def test_it_fails_at_the_last_session_and_not_before() -> None:
    started = _start()
    orders = _filled(started, i7=90)
    assert _judge(started, {7: 10}, orders, day=4) is None
    reason = _failure(_judge(started, {7: 10}, orders, day=5))
    assert reason == ("it is not finished after 5 sessions. Still held: 10 shares of instrument 7")
    done = _judge(started, {}, _filled(started), day=5)
    assert done is not None and done.outcome == "completed"


@pytest.mark.parametrize(
    ("held", "message"),
    [
        ({7: 101}, "instrument 7 grew from 100 to 101 shares"),
        ({7: 60, 3: 5}, "instrument 3 grew from 0 to 5 shares"),
        ({7: 55}, "5 shares of instrument 7 are missing"),
        ({7: 60, 12: 1}, "1 shares of instrument 12 are still held"),
    ],
)
def test_a_wrong_position_at_the_broker_fails_at_once(held: dict[int, int], message: str) -> None:
    """The broker reports 40 of 100 and 51 of 51 shares sold, so only 60 of the first are right."""

    started = _start()
    orders = _filled(started, i7=40)
    assert _judge(started, {7: 60}, orders) is None
    reason = _failure(_judge(started, held, orders))
    assert message in reason and "Still held: " in reason


def test_shares_that_vanished_do_not_count_as_a_success() -> None:
    """Nothing is left, but this liquidation sold only 40 of the 100 shares."""

    started = _start()
    assert "60 shares of instrument 7 are missing" in _failure(
        _judge(started, {}, _filled(started, i7=40))
    )


def test_a_cancelled_order_fails_at_once() -> None:
    started = _start()
    first, second = _filled(started, i7=40)
    reason = _failure(_judge(started, {7: 60}, (first.after_cancellation(), second)))
    assert "the order for instrument 7 was cancelled after 40 of 100 shares" in reason


def test_a_position_without_an_order_fails() -> None:
    started = _start()
    reason = _failure(_judge(started, {12: 51}, _filled(started)[:1]))
    assert "not the ones that the policy asks for" in reason


def test_higher_prices_can_undo_a_small_sale() -> None:
    """90 of 100 shares are left. At $60 they are worth $5,400, more than the $5,000 before."""

    started = _start(0.1, {7: 100})
    reason = _failure(_judge(started, {7: 90}, _filled(started), prices={7: 60.0}))
    assert "worth $5,400.00, not less than the $5,000.00 at the start" in reason
    fine = _judge(started, {7: 90}, _filled(started), prices={7: 55.0})
    assert fine is not None and (fine.outcome, fine.gross) == ("completed", 4950.0)


@pytest.mark.parametrize(
    ("after", "message"),
    [
        (Exposure(3000.0, 91.0, 60.0), "the one-day VaR went from $90.00 to $91.00"),
        (Exposure(3000.0, 45.0, 121.0), "the one-day CVaR went from $120.00 to $121.00"),
    ],
)
def test_a_risk_that_did_not_fall_is_a_failure(after: Exposure, message: str) -> None:
    started = _start(0.5)
    result = _judge(started, {7: 50, 12: 25}, _filled(started), after=after)
    assert message in _failure(result)


def test_input_that_does_not_fit_is_refused() -> None:
    started = _start()
    with pytest.raises(ValueError, match="after its start"):
        _judge(started, {7: 100, 12: 51}, _filled(started, i7=0, i12=0), day=0)
    with pytest.raises(ValueError, match="only the orders of this liquidation"):
        _judge(started, {}, _filled(_start(0.5)))
    with pytest.raises(ValueError, match="gross must be the value"):
        judge_progress(
            started,
            session=START + timedelta(days=1),
            sessions_since_start=1,
            books=Books(Decimal(0), {7: 60}),
            orders=_filled(started, i7=40),
            gross=0.0,
            after=None,
        )


def test_it_only_completes_if_the_shares_add_up() -> None:
    """Random fills and, in some rounds, a random error in the broker's positions."""

    draw = random.Random(8)
    outcomes = []
    for _ in range(2000):
        started = _start(
            draw.choice([0.25, 0.5, 1.0]), {7: draw.randint(1, 9), 12: draw.randint(1, 9)}
        )
        orders = []
        held = dict(started.positions)
        for order in liquidation_orders(started, LIQUIDITY, SETTINGS):
            sold = draw.choice([order.quantity, order.quantity, draw.randint(0, order.quantity)])
            status: OrderStatus = "filled" if sold == order.quantity else "open"
            orders.append(OrderState(order, sold, status))
            held[order.instrument_id] -= sold
        if draw.random() < 0.3:
            item = draw.choice([3, 7, 12])
            held[item] = max(0, held.get(item, 0) + draw.choice([-2, -1, 1, 2]))
        held = {item: count for item, count in held.items() if count}
        result = _judge(started, held, tuple(orders), day=draw.randint(1, 5))

        asked = sum(state.order.quantity for state in orders)
        gone = {item: count - held.get(item, 0) for item, count in started.positions.items()}
        adds_up = (
            held.keys() <= started.positions.keys()
            and sum(gone.values()) == asked
            and all(gone[state.order.instrument_id] == state.filled for state in orders)
        )
        outcome = "selling" if result is None else result.outcome
        assert (outcome == "completed") == adds_up
        outcomes.append(outcome)
    assert {outcome: outcomes.count(outcome) > 100 for outcome in set(outcomes)} == {
        "completed": True,
        "failed": True,
        "selling": True,
    }
