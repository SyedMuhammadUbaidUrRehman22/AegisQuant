"""Share splits at the gate: the account counts new shares and keeps its value.

As in test_execution_gate.py, stock 7 costs $100, bond 3 costs $50, and trading costs nothing.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from decimal import Decimal

import pytest

from execution_engine.broker import BrokerError, SimulatedBroker
from execution_engine.contracts import Books, Liquidity, MarketBar, Split
from execution_engine.gate import Gate, SessionResult
from execution_engine.liquidation import judge_progress
from risk_engine.service import follow_account
from tests.execution_fakes import World, read_account
from tests.unit.test_execution_gate import (
    BOND,
    PRICES,
    SETTINGS,
    STOCK,
    _change_broker,
    _day,
    _invested,
    _liquidation,
    _order,
    _portfolio,
    _sales,
    _settle,
    _statuses,
    gate,
    world,
)

__all__ = ["gate", "world"]  # The fixtures of the gate's own tests.
TWO_FOR_ONE = Split(STOCK, Decimal(2), Decimal(50))
ONE_FOR_EIGHT = Split(STOCK, Decimal("0.125"), Decimal(800))


def _settle_split(
    gate: Gate, day: int, split: Split, *, dividend: float = 0.0, volume: int = 1_000_000
) -> SessionResult:
    """A session at the same prices, but the stock is quoted in new shares."""

    prices: Mapping[int, float] = {**PRICES, STOCK: float(split.price)}
    bars = {
        item: MarketBar(item, _day(day), at, at, volume, dividend if item == STOCK else 0.0)
        for item, at in prices.items()
    }
    known = {item: Liquidity(item, at, 0.01, volume) for item, at in prices.items()}
    return gate.settle(bars, known, _day(day), [split])


def test_an_odd_number_of_shares_is_doubled(world: World, gate: Gate) -> None:
    key = _portfolio(world, 0)
    gate.submit_rebalance(key, [_order(key, 0, STOCK, 4_901)])
    _settle(gate, 1)
    result = _settle_split(gate, 2, TWO_FOR_ONE)
    assert result.value.books == Books(Decimal(509_900), {STOCK: 9_802})
    assert result.value.value == 1_000_000 and not result.differences
    # The next session starts from new shares, which are converted only once.
    prices = {STOCK: 50.0}
    assert _settle(gate, 3, prices=prices).value.books == result.value.books


def test_a_reverse_split_pays_the_fraction_of_a_share(world: World, gate: Gate) -> None:
    """4,900 shares are 612.5 new ones of $800."""

    _invested(world, gate)
    result = _settle_split(gate, 2, ONE_FOR_EIGHT)
    assert result.value.books == Books(Decimal(20_400), {STOCK: 612, BOND: 9_800})
    assert result.value.value == 1_000_000 and not result.differences


def test_a_dividend_after_a_split_is_paid_for_the_new_shares(world: World, gate: Gate) -> None:
    _invested(world, gate)
    result = _settle_split(gate, 2, TWO_FOR_ONE, dividend=0.25)
    assert result.value.books.cash == 20_000 + 9_800 * Decimal("0.25")
    assert not result.differences


def test_a_split_does_not_move_the_drawdown(world: World, gate: Gate) -> None:
    """The stock falls by 10%, is split, and stays there: 5% of the account are lost."""

    _invested(world, gate)
    _settle(gate, 2, prices={STOCK: 90.0, BOND: 50.0})
    before = read_account(world.engine, _day(2))
    result = _settle_split(gate, 3, Split(STOCK, Decimal(2), Decimal(45)))
    after = read_account(world.engine, _day(3))
    assert before is not None and after is not None
    drawdowns = [follow_account(item, None, 0.15).drawdown for item in (before, after)]
    assert drawdowns == [pytest.approx(0.049), pytest.approx(0.049)]
    assert result.value.books.positions[STOCK] == 9_800


def test_a_split_cancels_what_is_open_in_old_shares(world: World, gate: Gate) -> None:
    """2,000 of each are bought first. The bonds go on, and the stock waits for a new portfolio."""

    key = _portfolio(world, 0)
    gate.submit_rebalance(key, [_order(key, 0, STOCK, 4_900), _order(key, 0, BOND, 9_800)])
    _settle(gate, 1, volume=20_000)
    result = _settle_split(gate, 2, TWO_FOR_ONE, volume=20_000)
    assert [item.order.instrument_id for item in result.cancelled] == [STOCK]
    assert result.value.books.positions == {STOCK: 4_000, BOND: 4_000}
    assert result.value.value == 1_000_000 and not result.differences
    assert _statuses(world) == [("rebalance", "cancelled", 2_000), ("rebalance", "open", 4_000)]
    assert set(world.records.cancellations.values()) == {"a split changed what one share is"}


def test_an_order_for_something_not_held_is_cancelled_too(world: World, gate: Gate) -> None:
    key = _portfolio(world, 0)
    gate.submit_rebalance(key, [_order(key, 0, STOCK, 4_900)])
    result = _settle_split(gate, 1, TWO_FOR_ONE)
    assert len(result.cancelled) == 1 and not result.fills
    assert result.value.books == Books(Decimal(1_000_000), {}) and world.records.splits == []


def test_after_a_split_a_new_liquidation_can_start_at_once(world: World, gate: Gate) -> None:
    """The stock splits before anything is sold, and only the bonds are sold on that day."""

    _invested(world, gate)
    first = _liquidation()
    gate.begin_liquidation(first, _sales(first))
    result = _settle_split(gate, 2, TWO_FOR_ONE)
    assert result.state.state == "liquidating" and not result.differences
    assert result.value.books.positions == {STOCK: 9_800}

    ended = judge_progress(
        first,
        session=_day(2),
        sessions_since_start=1,
        books=result.value.books,
        orders=tuple(world.records.orders.values())[2:],
        gross=490_000.0,
        after=None,
        split=(STOCK,),
    )
    assert ended is not None and ended.outcome == "failed"
    assert ended.reason.startswith("instrument 7 was split")
    assert gate.end_liquidation(ended).state == "halted"

    second = _liquidation(2, held={STOCK: 9_800})
    gate.begin_liquidation(second, _sales(second))
    assert _settle(gate, 3, prices={STOCK: 50.0}).value.books == Books(Decimal(1_000_000), {})


def test_differing_books_are_converted_too(world: World, gate: Gate) -> None:
    """Otherwise old shares at new prices would look like a loss of half, for good."""

    _invested(world, gate)
    _change_broker(world, cash="20001.0000")
    result = _settle_split(gate, 2, TWO_FOR_ONE)
    assert result.state.cause == "reconciliation"
    assert [item.subject for item in result.differences] == ["cash"]
    assert result.value.value == 1_000_001 and result.value.books.positions[STOCK] == 9_800


def test_a_split_that_would_change_the_value_is_refused(world: World, gate: Gate) -> None:
    _invested(world, gate)
    before = repr(world.records)
    with pytest.raises(ValueError, match="would change its value"):
        _settle_split(gate, 2, Split(STOCK, Decimal(2), Decimal(100)))
    assert repr(world.records) == before


def test_the_broker_keeps_a_split_when_it_is_stored(world: World, gate: Gate) -> None:
    broker = SimulatedBroker(SETTINGS, Books(Decimal(0), {STOCK: 20, BOND: 7}))
    broker.convert_split(ONE_FOR_EIGHT)
    # 2 shares and half a one of $800. The 7 bonds are seven tenths of a new one.
    broker.convert_split(Split(BOND, Decimal("0.1"), Decimal(500)))
    loaded = SimulatedBroker.from_json(SETTINGS, broker.to_json())
    assert loaded.books == broker.books == Books(Decimal(750), {STOCK: 2})
    loaded.submit(_order("a" * 64, 0, STOCK, 2, "sell"))
    with pytest.raises(BrokerError, match="is open"):
        loaded.convert_split(TWO_FOR_ONE)
    assert loaded.books == broker.books


def test_shares_and_cash_are_worth_what_was_held() -> None:
    """A third is stored as 0.3333333333, which must not turn 300 shares into 99 and some cash."""

    assert Split(STOCK, Decimal("0.3333333333"), Decimal(30)).convert(300) == (100, Decimal(0))
    draw = random.Random(8)
    for _ in range(200):
        new, old, held = draw.randint(1, 20), draw.randint(1, 20), draw.randint(1, 10_000)
        price = Decimal(draw.randint(100, 100_000)) / 100
        ratio = (Decimal(new) / old).quantize(Decimal("1e-10"))
        shares, cash = Split(STOCK, ratio, price).convert(held)
        assert shares == held * new // old and 0 <= cash < price
        # Within a ten-thousandth of a share and a step of the price.
        worth = Decimal(held) * new / old * price
        assert abs(shares * price + cash - worth) <= price / 10_000 + Decimal("0.0001")


@pytest.mark.parametrize("wrong", [Decimal(0), Decimal(-2), Decimal("NaN"), Decimal("Infinity")])
def test_a_split_needs_a_positive_ratio_and_price(wrong: Decimal) -> None:
    with pytest.raises(ValueError, match="ratio"):
        Split(STOCK, wrong, Decimal(1))
    with pytest.raises(ValueError, match="price"):
        Split(STOCK, Decimal(1), wrong)
