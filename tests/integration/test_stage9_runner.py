"""A whole walk-forward run on PostgreSQL: a crash, a halt, a recovery, and interruptions."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pytest
from sqlalchemy import Connection, Engine, Row, event, func, insert, select, text, update
from sqlalchemy.exc import DBAPIError, IntegrityError

pytest.importorskip("torch")

from backtesting.contracts import STEPS, Step, StepRecord, settings_hash
from backtesting.harness.records import RunRecords
from backtesting.harness.recovery import PERSON
from backtesting.harness.runner import Backtest
from backtesting.tables import backtest_steps
from config import load_settings
from config.settings import RepresentationLearningSettings, Settings
from data_pipeline.ingestion.calendars import SessionCalendar
from data_pipeline.schema.tables import corporate_actions, ingestion_runs, ohlcv_bars
from execution_engine.gate import Gate
from execution_engine.reconciliation import Difference
from execution_engine.tables import (
    account_positions,
    account_values,
    execution_approvals,
    execution_orders,
)
from monte_carlo.contracts import FloatArray
from portfolio_optimization.service import Strategy
from portfolio_optimization.tables import portfolio_runs
from regime_detection.service import WalkForwardConfig
from representation_learning.training.config import LSTMConfig
from risk_engine.tables import trading_state_events
from tests.factories import REGIME_FEATURES
from tests.integration.conftest import empty_tables
from tests.integration.test_stage5_scenarios import _instruments

pytestmark = pytest.mark.database
CALENDAR = SessionCalendar("XNYS")
SYMBOLS = ("SPY", "QQQ", "TLT", "IEF", "SHY", "GLD")
GLD = SYMBOLS.index("GLD")
LSTM = LSTMConfig(hidden_size=4, max_epochs=1)
CLOSES = tuple(
    CALENDAR.bounds(day)[1]
    for day in CALENDAR.expected_completed_sessions(
        date(2023, 1, 3), date(2023, 12, 1), as_of=datetime(2023, 12, 2, tzinfo=UTC)
    )
)
# A decision every four sessions, from the first one with 160 returns behind it.
DECISIONS = tuple(range(164, 188, 4))
DATES, END = tuple(CLOSES[item] for item in DECISIONS), CLOSES[186]
REGIMES = WalkForwardConfig(
    model_name="gaussian_hmm",
    model_version=1,
    emission_features=REGIME_FEATURES,
    min_states=2,
    max_states=2,
    n_restarts=1,
    seed=0,
    max_iter=40,
    tol=1e-4,
    min_state_sessions=2,
    refit_interval_sessions=30,
    min_training_sessions=60,
)


def _returns(gold: tuple[float, float]) -> FloatArray:
    """Log returns by session and ETF; the first session has none.

    Five ETFs move together, and GLD moves less and on its own. From session 166 on, the five fall
    by 8% a day for four days, and from session 177 on, they gain 4% a day for four days. ``gold``
    is what GLD gains a day in the four days of the crash and in the four days after it.
    """

    calm = (np.arange(len(CLOSES)) // 30) % 2 == 0
    noise = np.random.default_rng(4).standard_normal((len(CLOSES), len(SYMBOLS)))
    noise = 0.8 * noise[:, [0]] + 0.6 * np.roll(noise, 1, axis=0)
    noise[:, GLD] = 0.5 * np.random.default_rng(5).standard_normal(len(CLOSES))
    returns = np.where(calm, 0.004, 0.009)[:, None] * noise
    five = np.arange(len(SYMBOLS)) != GLD
    returns[166:170] += np.where(five, -0.08, gold[0])
    returns[170:174] += np.where(five, 0.0, gold[1])
    returns[177:181] += np.where(five, 0.04, 0.0)
    returns[0] = 0.0
    return np.asarray(returns)


@dataclass
class _Market:
    """The six ETFs on ``engine``, whose prices can be stored bit by bit."""

    engine: Engine
    ids: tuple[int, ...]
    # It falls a little with the others and then rises, until it is above the limit of an ETF.
    gold: tuple[float, float] = (-0.02, 0.06)
    # After this session, every rise is a fall, nobody pays a dividend, and volumes are others.
    changed_after: int | None = None
    stored: int = 0
    loaded: list[date] = field(default_factory=list)

    def load(self, through: date) -> None:
        """Store the bars up to a day, without those that are stored. TLT pays a few dividends."""

        self.loaded.append(through)
        returns = _returns(self.gold)
        known = len(CLOSES) if self.changed_after is None else self.changed_after + 1
        returns[known:] *= -1
        closes = np.round(50 * np.exp(np.cumsum(returns, axis=0)), 2)
        opens = np.vstack([closes[:1], closes[:-1]])
        last = sum(close.date() <= through for close in CLOSES)
        if last <= self.stored:
            return
        run_id = uuid4()
        bars: list[dict[str, Any]] = []
        for number in range(self.stored, last):
            for column, instrument_id in enumerate(self.ids):
                pair = [Decimal(str(prices[number, column])) for prices in (opens, closes)]
                bars.append(
                    {
                        "instrument_id": instrument_id,
                        "interval_code": "1d",
                        "bar_start_at": CLOSES[number] - timedelta(hours=6),
                        "bar_end_at": CLOSES[number],
                        "session_date": CLOSES[number].date(),
                        "open": pair[0],
                        "high": max(pair),
                        "low": min(pair),
                        "close": pair[1],
                        "adjusted_close": pair[1],
                        "volume": 5_000_000 if number < known else 4_000_000,
                        "source_name": "fixture",
                        "ingestion_run_id": run_id,
                        "contract_version": 1,
                    }
                )
        paid = [
            {
                "instrument_id": self.ids[2],
                "effective_date": CLOSES[number].date(),
                "action_type": "dividend",
                "action_value": Decimal("0.1"),
                "currency": "USD",
                "source_name": "fixture",
                "ingestion_run_id": run_id,
            }
            for number in range(self.stored, min(last, known))
            if number % 25 == 0
        ]
        with self.engine.begin() as connection:
            connection.execute(insert(ingestion_runs).values(_ingestion(run_id, self.ids[0])))
            connection.execute(insert(ohlcv_bars), bars)
            if paid:
                connection.execute(insert(corporate_actions), paid)
        self.stored = last


def _ingestion(run_id: object, instrument_id: int) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "batch_id": uuid4(),
        "instrument_id": instrument_id,
        "source_name": "fixture",
        "source_symbol": "fixture",
        "interval_code": "1d",
        "requested_start": CLOSES[0].date(),
        "requested_end": CLOSES[-1].date(),
        "status": "succeeded",
        "started_at": CLOSES[0],
        "completed_at": CLOSES[0],
        "adapter_version": "test",
        "provider_library_version": "test",
        "calendar_library_version": "test",
        "contract_version": 1,
        "python_version": "3.12",
        "code_version": "test",
        "git_dirty": False,
        "request_parameters": {},
    }


def _settings(checkpoints: Path) -> Settings:
    """The shipped settings with less data and fewer sessions of waiting."""

    shipped = load_settings("dev", environ={})
    return shipped.model_copy(
        update={
            "regime_detection": shipped.regime_detection.model_copy(
                update={"instruments": ("SPY",)}
            ),
            # model_construct skips the production minimum fold sizes.
            "representation_learning": RepresentationLearningSettings.model_construct(
                instruments=("SPY", "GLD"),
                features=("adjusted_log_return_1d", "rolling_annualized_volatility_20d"),
                sequence_length=5,
                initial_training_sessions=75,
                validation_sessions=20,
                test_sessions=47,  # Of these, the last five have no result yet; 42 are needed.
                seed=0,
                checkpoint_dir=checkpoints,
            ),
            "monte_carlo": shipped.monte_carlo.model_copy(
                update={"instruments": SYMBOLS, "lookback_sessions": 160, "n_paths": 200}
            ),
            # The crash of the fixture would otherwise forbid any holdings for a long time.
            "risk_engine": shipped.risk_engine.model_copy(update={"max_var": 0.9}),
            "backtesting": shipped.backtesting.model_copy(update={"recovery_after_sessions": 6}),
        }
    )


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return _settings(tmp_path)


@pytest.fixture()
def market(clean_engine: Engine) -> _Market:
    return _Market(clean_engine, _instruments(clean_engine, *SYMBOLS))


def _strategy(settings: Settings) -> Strategy:
    return Strategy(
        symbols=SYMBOLS,
        lookback_sessions=160,
        settings=settings.portfolio_optimization,
        regime_config=REGIMES,
        regime_symbol="SPY",
        calendar=CALENDAR,
        # The short fixture has thin states and few refits; the limits have their own unit tests.
        min_state_sessions=2,
        max_label_drift=100,
    )


def _backtest(market: _Market, settings: Settings, **changes: Any) -> Backtest:
    arguments: dict[str, Any] = {
        "dates": DATES,
        "end": END,
        "load": market.load,
        "strategy": _strategy(settings),
        "model_config": LSTM,
    }
    return Backtest(market.engine, settings, **(arguments | changes))


@dataclass(frozen=True)
class _Run:
    """What a finished run left, read before the next test empties the tables."""

    records: tuple[StepRecord, ...]
    digests: dict[Step, str]
    # The digests of each date, computed again after the run.
    by_date: dict[tuple[datetime, Step], str]
    loaded: list[date]
    rows: dict[str, list[Row[Any]]]


def _finished(market: _Market, settings: Settings, records: tuple[StepRecord, ...]) -> _Run:
    """Its digests cover the whole time, also after the last decision date."""

    stored = RunRecords(market.engine, settings_hash(settings))
    tables = (trading_state_events, execution_approvals, execution_orders, account_values)
    with market.engine.connect() as connection:
        rows = {
            table.name: list(connection.execute(select(table).order_by(*table.primary_key)))
            for table in (*tables, account_positions, portfolio_runs)
        }
    digests = {step: stored.digest(step, None, END) for step in STEPS}
    windows = zip((None, *DATES), DATES, strict=False)
    by_date = {
        (as_of, step): stored.digest(step, before, as_of)
        for before, as_of in windows
        for step in STEPS
    }
    return _Run(records, digests, by_date, market.loaded, rows)


@pytest.fixture(scope="module")
def whole_run(migrated_engine: Engine, tmp_path_factory: pytest.TempPathFactory) -> _Run:
    """One run without an interruption, whose prices come in session by session."""

    empty_tables(migrated_engine)
    market = _Market(migrated_engine, _instruments(migrated_engine, *SYMBOLS))
    settings = _settings(tmp_path_factory.mktemp("checkpoints"))
    return _finished(market, settings, _backtest(market, settings).run())


def _unusual(records: tuple[StepRecord, ...]) -> dict[tuple[int, Step], str]:
    """The steps that did not go as usual, by session."""

    return {
        (DECISIONS[DATES.index(record.as_of)], record.step): record.outcome
        for record in records
        if record.outcome != "done"
    }


def _reason(records: tuple[StepRecord, ...], session: int, step: Step) -> str:
    (reason,) = (
        item.reason for item in records if (item.as_of, item.step) == (CLOSES[session], step)
    )
    return str(reason)


def test_a_run_goes_through_a_crash_without_anyone(whole_run: _Run) -> None:
    """Session 168 trips the kill switch. The rule waits six sessions, so it acts from 176 on."""

    assert _unusual(whole_run.records) == {
        (164, "forecasts"): "fallback",
        (168, "account"): "blocked",
        (168, "orders"): "blocked",
        (172, "account"): "blocked",
        (172, "orders"): "blocked",
        (176, "account"): "blocked",
        (176, "orders"): "blocked",
        (180, "orders"): "blocked",
    }
    halted = "sessions ago: the drawdown of 18.98% is above the limit of 15.00%"
    assert _reason(whole_run.records, 172, "account") == f"trading was halted 4 {halted}"
    assert _reason(whole_run.records, 176, "account") == (
        f"trading was halted 8 {halted}; GLD is above its limit, so 635 shares are sold"
    )
    # The recovery is on this date, and what was decided before a recovery may not be traded.
    assert "may be from before the recovery" in _reason(whole_run.records, 180, "orders")

    events = whole_run.rows["trading_state_events"]
    assert [(row.session, row.cause, row.person) for row in events] == [
        (CLOSES[164], "opened", None),
        (CLOSES[168], "kill_switch", None),
        (CLOSES[180], "recovery", PERSON),
    ]
    approvals = whole_run.rows["execution_approvals"]
    assert sorted((row.session, row.purpose, row.person) for row in approvals) == [
        (CLOSES[164], "rebalance", None),
        (CLOSES[176], "risk_reduction", PERSON),
        (CLOSES[184], "rebalance", None),
    ]


def test_every_session_of_a_run_is_settled(whole_run: _Run) -> None:
    sessions = [row.session for row in whole_run.rows["account_values"]]
    assert sessions == list(CLOSES[164:187])


def test_every_portfolio_starts_from_what_the_account_holds(whole_run: _Run) -> None:
    """Also when the last portfolios were not traded, because trading was halted."""

    values = {row.session: row.value for row in whole_run.rows["account_values"]}
    problems = {row.as_of: row for row in whole_run.rows["portfolio_runs"]}
    assert problems[DATES[0]].problem["previous_weights"] is None
    for as_of in DATES[1:]:
        held = {
            row.instrument_id: float(row.quantity * row.price / values[as_of])
            for row in whole_run.rows["account_positions"]
            if row.session == as_of
        }
        assert problems[as_of].problem["previous_weights"] == pytest.approx(
            [held.get(item, 0.0) for item in problems[as_of].instrument_ids]
        )


def test_prices_come_in_session_by_session(whole_run: _Run) -> None:
    """From the first date on. Before it, there is nothing to settle."""

    assert whole_run.loaded == [close.date() for close in CLOSES[164:187]]


def test_every_record_describes_the_days_of_its_own_date(whole_run: _Run) -> None:
    """Except ``account``: the orders of the same date are in the same tables, and come later."""

    records = [record for record in whole_run.records if record.step != "account"]
    assert all(item.digest == whole_run.by_date[item.as_of, item.step] for item in records)
    for step in STEPS:
        if step != "account":
            digests = {item.digest for item in records if item.step == step}
            assert len(digests) == len(DATES), f"{step} stored something else on every date"


def test_a_position_above_its_limit_is_sold_to_below_it(whole_run: _Run) -> None:
    (sale,) = (row for row in whole_run.rows["execution_orders"] if row.purpose == "risk_reduction")
    (value,) = (row.value for row in whole_run.rows["account_values"] if row.session == CLOSES[176])
    held = {
        row.session: row
        for row in whole_run.rows["account_positions"]
        if row.instrument_id == sale.instrument_id
    }
    before, after = held[CLOSES[176]], held[CLOSES[177]]
    assert before.quantity * before.price > Decimal("0.25") * value
    assert after.quantity == before.quantity - sale.quantity
    target = Decimal("0.225") * value
    assert after.quantity * before.price <= target < (after.quantity + 1) * before.price


class _Killed(BaseException):
    """No stage may catch it, as none can catch the end of its process."""


@contextmanager
def _killed_once_before_every_commit(engine: Engine) -> Iterator[set[tuple[int, int]]]:
    """Yields the commits so far: how many steps were recorded, and which commit of the step."""

    seen: set[tuple[int, int]] = set()
    now = [0, 0]

    def kill(connection: Connection) -> None:
        recorded = connection.scalar(select(func.count()).select_from(backtest_steps))
        now[:] = (recorded, now[1] + 1) if recorded == now[0] else (recorded, 1)
        if tuple(now) not in seen:
            seen.add((now[0], now[1]))
            now[:] = 0, 0
            raise _Killed

    event.listen(engine, "commit", kill)
    try:
        yield seen
    finally:
        event.remove(engine, "commit", kill)


def test_an_interrupted_run_ends_like_one_without_interruptions(
    market: _Market, settings: Settings, whole_run: _Run
) -> None:
    """It is stopped before each write and started again, so every step is repeated from halfway.

    All prices are stored from the start here, as for the run on real prices.
    """

    market.load(CLOSES[-1].date())
    records, stops = None, 0
    with _killed_once_before_every_commit(market.engine) as seen:
        while records is None:
            try:
                records = _backtest(market, settings, load=None).run()
            except _Killed:
                stops += 1
    assert stops == len(seen) > 100
    again = _finished(market, settings, records)
    assert again.records == whole_run.records
    assert again.digests == whole_run.digests

    # A finished run has nothing left to do.
    assert _backtest(market, settings, load=None).run() == records
    assert _finished(market, settings, records).digests == again.digests


@pytest.mark.parametrize(
    ("gold", "reason"),
    [
        # GLD gained when the others fell, so the account would lose more without it.
        ((0.06, 0.0), "GLD stays above its limit, because the one-day VaR would rise from"),
        ((0.0, 0.0), "trading cannot go on yet: the trip of 2023-09-05 is not resolved"),
    ],
    ids=["sale", "recovery"],
)
def test_the_rule_does_not_overrule_the_risk_engine(
    market: _Market, settings: Settings, gold: tuple[float, float], reason: str
) -> None:
    market.gold = gold
    dates = {"dates": (CLOSES[164], CLOSES[176]), "end": CLOSES[177]}
    records = _backtest(market, settings, **dates).run()
    asked = records[len(STEPS) + STEPS.index("account")]
    assert (asked.step, asked.outcome) == ("account", "blocked")
    assert reason in str(asked.reason)
    with market.engine.connect() as connection:
        last = connection.scalar(
            select(trading_state_events.c.state).order_by(trading_state_events.c.position.desc())
        )
    assert last == "halted"


def test_different_books_end_the_run(
    market: _Market, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    difference = Difference("cash", Decimal(1), Decimal(2))
    monkeypatch.setattr(Gate, "compare_books", lambda _: (difference,))
    with pytest.raises(RuntimeError, match="our books differ from the broker's on 2023-08-30"):
        _backtest(market, settings, dates=DATES[:1], end=CLOSES[165]).run()


def _first_record(engine: Engine, settings: Settings) -> RunRecords:
    records = RunRecords(engine, settings_hash(settings))
    records.save(StepRecord(DATES[0], "prices", "done", "0" * 64))
    return records


def test_a_run_cannot_go_on_with_other_settings_or_dates(
    market: _Market, settings: Settings
) -> None:
    _first_record(market.engine, settings)
    changed = settings.model_copy(
        update={"risk_engine": settings.risk_engine.model_copy(update={"max_var": 0.8})}
    )
    with pytest.raises(ValueError, match="was started with other settings"):
        _backtest(market, changed).run()
    with pytest.raises(ValueError, match="holds a run over other decision dates"):
        _backtest(market, settings, dates=DATES[1:]).run()
    assert market.stored == 0


def test_two_runs_cannot_share_a_database(market: _Market, settings: Settings) -> None:
    records = RunRecords(market.engine, settings_hash(settings))
    with (
        records.only_run(),
        pytest.raises(RuntimeError, match="another run is still working on this database"),
    ):
        _backtest(market, settings).run()
    with records.only_run():
        pass  # The lock is free again.


def test_records_are_never_changed(market: _Market, settings: Settings) -> None:
    records = _first_record(market.engine, settings)
    assert records.load() == (StepRecord(DATES[0], "prices", "done", "0" * 64),)
    for change in ("UPDATE backtest_steps SET digest = digest", "DELETE FROM backtest_steps"):
        with pytest.raises(DBAPIError, match="only added"), market.engine.begin() as connection:
            connection.execute(text(change))
    with pytest.raises(IntegrityError):
        _first_record(market.engine, settings)


def test_a_digest_shows_a_changed_price_and_only_where_it_is(
    market: _Market, settings: Settings
) -> None:
    market.load(CLOSES[20].date())
    records = RunRecords(market.engine, settings_hash(settings))

    def digests() -> list[str]:
        windows = ((None, CLOSES[9]), (CLOSES[9], CLOSES[10]), (CLOSES[10], CLOSES[20]))
        return [records.digest("prices", *window) for window in windows]

    before = digests()
    with market.engine.begin() as connection:
        connection.execute(
            update(ohlcv_bars)
            .where(ohlcv_bars.c.bar_end_at == CLOSES[10])
            .where(ohlcv_bars.c.instrument_id == market.ids[3])
            .values(volume=5_000_001)
        )
        # When and by which load a row was stored does not count.
        connection.execute(update(ohlcv_bars).values(created_at=func.now(), quality_flags=["x"]))
    assert [now == old for now, old in zip(digests(), before, strict=True)] == [True, False, True]
