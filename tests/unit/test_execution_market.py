"""How a changed close is told from a split, with tables in memory.

The same reads on PostgreSQL are in test_stage8_market.py.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from uuid import UUID

import pytest
from sqlalchemy import Engine, create_engine, insert, text, update

from data_pipeline.schema.tables import corporate_actions, instruments, ohlcv_bars
from execution_engine.contracts import AccountValue, Books, Order, Split
from execution_engine.market import (
    MarketDataMissing,
    PricesChanged,
    read_splits,
    require_same_prices,
)

FRIDAY = datetime(2026, 12, 4, 21, tzinfo=UTC)
MONDAY, TUESDAY, WEDNESDAY = (FRIDAY + timedelta(days=days) for days in (3, 4, 5))
SPY, TLT = 7, 3
RUN = UUID(int=1)


@pytest.fixture()
def engine() -> Iterator[Engine]:
    """SPY closed at $50 on Friday, as it is stored now."""

    engine = create_engine("sqlite://")
    with engine.begin() as connection:
        # Only the columns, because SQLite does not know the checks of PostgreSQL.
        for table in (instruments, ohlcv_bars, corporate_actions):
            names = ", ".join(table.columns.keys())
            connection.execute(text(f"CREATE TABLE {table.name} ({names})"))
        connection.execute(
            insert(ohlcv_bars).values(
                instrument_id=SPY,
                interval_code="1d",
                bar_start_at=FRIDAY - timedelta(hours=6, minutes=30),
                bar_end_at=FRIDAY,
                session_date=FRIDAY.date(),
                open=50,
                high=50,
                low=50,
                close=50,
                adjusted_close=50,
                volume=1,
                source_name="fixture",
                ingestion_run_id=RUN,
                contract_version=1,
            )
        )
    yield engine
    engine.dispose()


def _record(engine: Engine, day: date, value: str, *, active: bool = True) -> None:
    with engine.begin() as connection:
        connection.execute(
            insert(corporate_actions).values(
                instrument_id=SPY,
                effective_date=day,
                action_type="stock_split",
                action_value=Decimal(value),
                source_name="fixture",
                active=active,
                ingestion_run_id=RUN,
            )
        )


def _valued(price: str) -> AccountValue:
    """100 shares, valued on Friday."""

    return AccountValue(FRIDAY, Books(Decimal(0), {SPY: 100}), {SPY: Decimal(price)})


@pytest.mark.parametrize(
    ("valued", "splits", "ratio"),
    [
        ("100", {MONDAY: "2"}, "2"),
        # 1:8: one new share for eight old ones.
        ("6.25", {MONDAY: "0.125"}, "0.125"),
        # Both happened after the last session: three new shares for each old one, then two.
        ("300", {MONDAY: "3", WEDNESDAY: "2"}, "6"),
        # A third has no end, and prices have four decimals.
        ("16.6667", {MONDAY: "0.3333333333"}, "0.3333333333"),
        # The one of Friday was in Friday's close already.
        ("100", {FRIDAY: "5", TUESDAY: "2"}, "2"),
    ],
)
def test_recorded_splits_explain_the_change(
    engine: Engine, valued: str, splits: dict[datetime, str], ratio: str
) -> None:
    for session, value in splits.items():
        _record(engine, session.date(), value)
    found = read_splits(engine, _valued(valued), (), WEDNESDAY)
    assert found == (Split(SPY, Decimal(ratio), Decimal(50)),)
    # Nothing may be decided in old shares, and only the next settlement converts them.
    with pytest.raises(PricesChanged, match="settle` converts them once the next session"):
        require_same_prices(engine, _valued(valued))


def test_shares_that_were_bought_in_the_new_units_are_not_converted(engine: Engine) -> None:
    _record(engine, MONDAY.date(), "2")
    assert read_splits(engine, _valued("50.0001"), (), MONDAY) == ()
    require_same_prices(engine, _valued("50.0001"))


@pytest.mark.parametrize("valued", ["50.5000", "49.5100"])
def test_a_small_correction_is_logged_and_nothing_else(
    engine: Engine, valued: str, caplog: pytest.LogCaptureFixture
) -> None:
    assert read_splits(engine, _valued(valued), (), MONDAY) == ()
    (message,) = caplog.messages
    assert f"before={valued} now=50.0000" in message
    assert caplog.records[0].levelno == logging.WARNING


@pytest.mark.parametrize(
    ("valued", "split"),
    [
        ("51", None),
        ("100", None),
        # Taken back by the source.
        ("100", (MONDAY, False)),
        # After the last session that is settled.
        ("100", (WEDNESDAY, True)),
        # The split leaves a difference of 1%.
        ("101", (MONDAY, True)),
    ],
)
def test_any_other_change_stops_and_says_what_to_do(
    engine: Engine, valued: str, split: tuple[datetime, bool] | None
) -> None:
    if split is not None:
        _record(engine, split[0].date(), "2", active=split[1])
    with pytest.raises(PricesChanged, match=r"50\.0000 now.*Repair the stored data"):
        read_splits(engine, _valued(valued), (), TUESDAY)


def test_an_order_for_something_not_held_is_compared_at_its_decision(engine: Engine) -> None:
    """The account was settled up to Monday since. What is held counts from there."""

    order = Order(SPY, "buy", 10, "rebalance", "vwap", FRIDAY, 100.0, "a" * 64)
    empty = AccountValue(MONDAY, Books(Decimal(9), {}), {})
    _record(engine, TUESDAY.date(), "2")
    split = Split(SPY, Decimal(2), Decimal(50))
    assert read_splits(engine, empty, (order,), TUESDAY) == (split,)
    assert read_splits(engine, _valued("50"), (order,), TUESDAY) == ()


def test_a_lost_bar_only_matters_after_a_split(engine: Engine) -> None:
    with engine.begin() as connection:
        connection.execute(update(ohlcv_bars).values(bar_end_at=MONDAY))
    assert read_splits(engine, _valued("50"), (), TUESDAY) == ()
    _record(engine, TUESDAY.date(), "2")
    with pytest.raises(MarketDataMissing, match="bar of that close is gone"):
        read_splits(engine, _valued("50"), (), TUESDAY)
