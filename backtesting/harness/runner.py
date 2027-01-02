"""The walk-forward run: every stage's own code, date by date, without anyone stepping in.

On each decision date the nine steps of ``contracts.py`` do what a person would do with the commands
of Stages 1 to 8. Nothing is calculated here.

**Interruptions.** After each step its record is stored, and a run goes on with the first step that
has none. That step may have been interrupted halfway, so every step can be repeated: it then finds
what is stored already, adds what is missing, and leaves the same record.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from functools import partial
from itertools import pairwise

from sqlalchemy import Engine, select

from backtesting.contracts import (
    STEPS,
    Outcome,
    Step,
    StepRecord,
    require_complete,
    settings_hash,
)
from backtesting.harness.forecasts import ForecastHistory
from backtesting.harness.records import RunRecords
from backtesting.harness.recovery import stand_in
from config.settings import Settings
from data_pipeline.ingestion.calendars import SessionCalendar
from execution_engine.gate import Gate, OrderRefused
from execution_engine.persistence import read_account, read_held_weights
from execution_engine.service import read_status, settle_account, submit_portfolio
from execution_engine.tables import execution_approvals
from feature_engineering.service import materialize_features
from monte_carlo.contracts import SimulationConfig
from monte_carlo.service import run_scenarios
from portfolio_optimization.evaluation import protocol as stage_6
from portfolio_optimization.service import Strategy, configured_strategy, run_portfolio
from regime_detection.service import materialize_regimes
from representation_learning.training.config import LSTMConfig
from risk_engine.evaluation import protocol as stage_7
from risk_engine.persistence import RiskRepository
from risk_engine.service import check_portfolio

logger = logging.getLogger(__name__)

# How a step went, and why if it is not ``done``.
Result = tuple[Outcome, str | None]
DONE: Result = ("done", None)


def protocol_dates() -> tuple[tuple[datetime, ...], datetime]:
    """The closes of the decision dates, and the last close that is settled."""

    calendar = SessionCalendar(stage_6.CALENDAR_CODE)
    decisions = stage_6.locked_rebalance_dates(calendar)
    last = stage_7.return_dates(stage_6.protocol_sessions(calendar))[-1]
    return tuple(calendar.bounds(day)[1] for day in decisions), calendar.bounds(last)[1]


class Backtest:
    """One run on a database of its own.

    ``dates`` are the closes of the decision dates, and the account is settled up to ``end``.
    Without ``load``, all prices must be stored already. With it, the run is blind: ``load`` stores
    the prices up to a session, and is called for one session after the other. Each is settled
    before the prices of the next one are there.
    """

    def __init__(
        self,
        engine: Engine,
        settings: Settings,
        *,
        dates: Sequence[datetime],
        end: datetime,
        load: Callable[[date], None] | None = None,
        strategy: Strategy | None = None,
        model_config: LSTMConfig | None = None,
    ) -> None:
        if not dates or any(later <= earlier for earlier, later in pairwise([*dates, end])):
            raise ValueError("a run needs decision dates in order, and an end after the last one")
        self._engine, self._settings = engine, settings
        self._dates, self._end = tuple(dates), end
        self._load = load
        self._strategy = strategy or configured_strategy(settings)
        self._forecasts = ForecastHistory(engine, settings.representation_learning, model_config)
        self._records = RunRecords(engine, settings_hash(settings))
        self._before = dict(zip(self._dates, (None, *self._dates[:-1]), strict=True))
        self._work: Mapping[Step, Callable[[datetime], Result]] = {
            "prices": self._prices,
            "features": self._features,
            "regimes": self._regimes,
            "account": self._account,
            "forecasts": self._forecast,
            "scenarios": self._scenarios,
            "portfolio": self._portfolio,
            "risk_check": self._risk_check,
            "orders": self._orders,
        }

    def run(self) -> tuple[StepRecord, ...]:
        """Do every step that has no record yet, and return all records of the run."""

        planned = [(as_of, step) for as_of in self._dates for step in STEPS]
        with self._records.only_run():
            records = list(self._records.load())
            if [(item.as_of, item.step) for item in records] != planned[: len(records)]:
                raise ValueError("the database holds a run over other decision dates")
            started = time.perf_counter()
            for as_of, step in planned[len(records) :]:
                outcome, reason = self._work[step](as_of)
                digest = self._records.digest(step, self._before[as_of], as_of)
                records.append(StepRecord(as_of, step, outcome, digest, reason))
                self._records.save(records[-1])
                if step == STEPS[-1]:
                    self._log(records, time.perf_counter() - started)
                    started = time.perf_counter()
            self._prices(self._end)
            self._settle(self._end)
        require_complete(records, self._dates)
        return tuple(records)

    def _log(self, records: Sequence[StepRecord], seconds: float) -> None:
        """One line for a date, with what did not go as usual."""

        logger.info(
            "backtest.date as_of=%s number=%d of=%d seconds=%.1f %s",
            _day(records[-1].as_of),
            len(records) // len(STEPS),
            len(self._dates),
            seconds,
            " ".join(
                f"{item.step}={item.outcome}"
                for item in records[-len(STEPS) :]
                if item.outcome != "done"
            ),
        )

    def _prices(self, as_of: datetime) -> Result:
        if self._load is None:
            return DONE
        account = read_status(self._engine).account
        if account is not None:
            # The step ``account`` settles the last one.
            for session in _sessions_between(account.session, as_of):
                self._load(_day(session))
                self._settle(session)
        self._load(_day(as_of))
        return DONE

    def _features(self, as_of: datetime) -> Result:
        materialize_features(self._engine, as_of=as_of, start=self._before[as_of])
        return DONE

    def _regimes(self, as_of: datetime) -> Result:
        done = materialize_regimes(
            self._engine,
            as_of=as_of,
            config=self._strategy.regime_config,
            symbols=self._settings.regime_detection.instruments,
        )
        before, failed = self._before[as_of], []
        for item in done.instruments:
            if item.error is not None:
                raise RuntimeError(f"no regimes for {item.symbol}: {item.error}")
            # A repeated step no longer knows why a refit failed, only that there is no model.
            failed += [
                f"no usable model of {item.symbol} from the refit of {_day(refit.cutoff)}"
                for refit in item.refits
                if refit.status in ("fallback", "frozen")
                and (before is None or refit.cutoff > before)
            ]
        return ("fallback", "; ".join(failed)) if failed else DONE

    def _account(self, as_of: datetime) -> Result:
        if read_status(self._engine).account is None:
            return DONE  # The first orders open it.
        self._settle(as_of)
        halted = stand_in(self._engine, self._strategy, self._settings, as_of)
        return DONE if halted is None else ("blocked", halted)

    def _settle(self, as_of: datetime) -> None:
        settings = self._settings
        settle_account(
            self._engine,
            as_of=as_of,
            calendar=self._strategy.calendar,
            settings=settings.execution_engine,
            risk_settings=settings.risk_engine,
        )
        differences = Gate(self._engine, settings.execution_engine).compare_books()
        if differences:
            found = "; ".join(map(str, differences))
            raise RuntimeError(f"our books differ from the broker's on {_day(as_of)}: {found}")

    def _forecast(self, as_of: datetime) -> Result:
        return _fallback(self._forecasts.forecast(as_of).reason)

    def _scenarios(self, as_of: datetime) -> Result:
        strategy = self._strategy
        done = run_scenarios(
            self._engine,
            as_of=as_of,
            settings=self._settings.monte_carlo,
            regime_config=strategy.regime_config,
            regime_symbol=strategy.regime_symbol,
            calendar=strategy.calendar,
            min_state_sessions=strategy.min_state_sessions,
            max_label_drift=strategy.max_label_drift,
        )
        return _fallback(done.record.fallback_reason)

    def _portfolio(self, as_of: datetime) -> Result:
        done = run_portfolio(
            self._engine,
            self._strategy,
            as_of=as_of,
            is_accepted=RiskRepository(self._engine).is_accepted,
            held_weights=partial(read_held_weights, self._engine),
        )
        return _fallback(done.record.regimes.fallback_reason)

    def _risk_check(self, as_of: datetime) -> Result:
        market = self._settings.monte_carlo
        # The command also cancels orders if it is the first to find a trip. Here it never is,
        # because the settlement has already followed the kill switch at this close.
        check_portfolio(
            self._engine,
            self._strategy,
            as_of=as_of,
            settings=self._settings.risk_engine,
            simulation=SimulationConfig(
                n_paths=market.n_paths,
                n_steps=self._strategy.settings.holding_sessions,
                seed=market.seed,
                antithetic=market.antithetic,
            ),
            read_account=partial(read_account, self._engine),
        )
        return DONE

    def _orders(self, as_of: datetime) -> Result:
        if self._is_submitted(as_of):
            return DONE
        try:
            submit_portfolio(
                self._engine,
                self._strategy,
                as_of=as_of,
                settings=self._settings.execution_engine,
                risk_settings=self._settings.risk_engine,
            )
        except OrderRefused as refused:
            return "blocked", str(refused)
        return DONE

    def _is_submitted(self, as_of: datetime) -> bool:
        """Whether an interrupted run already sent the orders of this date."""

        approvals = execution_approvals.c
        sent = select(approvals.approval_key).where(
            approvals.purpose == "rebalance", approvals.session == as_of
        )
        with self._engine.connect() as connection:
            return connection.scalar(sent) is not None


def _fallback(reason: str | None) -> Result:
    return DONE if reason is None else ("fallback", reason)


def _sessions_between(after: datetime, before: datetime) -> Iterator[datetime]:
    """The closes of all sessions between these two."""

    calendar = SessionCalendar(stage_6.CALENDAR_CODE)
    days = calendar.expected_completed_sessions(
        _day(after) + timedelta(days=1), _day(before), as_of=before
    )
    return (calendar.bounds(day)[1] for day in days)


def _day(close: datetime) -> date:
    return close.astimezone(UTC).date()
