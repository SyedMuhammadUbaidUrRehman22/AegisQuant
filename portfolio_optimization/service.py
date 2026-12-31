"""Turn stored features into one optimized, checked and stored Stage 6 portfolio."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import Engine

from config.settings import PortfolioOptimizationSettings, Settings
from data_pipeline.ingestion.calendars import SessionCalendar
from monte_carlo.calibration import (
    DEFAULT_MAX_LABEL_DRIFT,
    DEFAULT_MIN_STATE_SESSIONS,
    CalibratedMarket,
    ReturnPanel,
)
from monte_carlo.service import read_calibration
from portfolio_optimization.artifacts import PortfolioRecord, family_key
from portfolio_optimization.contracts import FloatArray, drift_weights
from portfolio_optimization.cvxpy_models import optimize_mean_variance
from portfolio_optimization.estimates import build_problem
from portfolio_optimization.persistence import PortfolioRepository
from regime_detection.service import WalkForwardConfig

OPTIMIZER_NAME = "mean_variance"
OPTIMIZER_VERSION = 1

# Whether Stage 7 accepted the portfolio with this key, or None if it has not judged it yet.
IsAccepted = Callable[[str], bool | None]
# The cutoff and the instruments -> the share of each in the real account at that close, which sum
# to less than one if there is cash, or None if nothing is held.
HeldWeights = Callable[[datetime, tuple[int, ...]], FloatArray | None]


@dataclass(frozen=True)
class Strategy:
    """What is configured about a strategy. Changing anything but the calendar makes another one."""

    symbols: Sequence[str]
    lookback_sessions: int
    settings: PortfolioOptimizationSettings
    regime_config: WalkForwardConfig
    regime_symbol: str
    calendar: SessionCalendar | None
    min_state_sessions: float = DEFAULT_MIN_STATE_SESSIONS
    max_label_drift: float = DEFAULT_MAX_LABEL_DRIFT

    def calibrate(self, engine: Engine, as_of: datetime) -> CalibratedMarket:
        """The risk estimate at the last session completed by ``as_of``."""

        return read_calibration(
            engine,
            as_of=as_of,
            symbols=self.symbols,
            lookback_sessions=self.lookback_sessions,
            drift="zero",
            regime_conditioning=self.settings.regime_effect != "none",
            regime_config=self.regime_config,
            regime_symbol=self.regime_symbol,
            calendar=self.calendar,
            min_state_sessions=self.min_state_sessions,
            max_label_drift=self.max_label_drift,
        )

    def family_key(self, calibrated: CalibratedMarket) -> str:
        """The key that all stored portfolios of this strategy share."""

        return family_key(
            OPTIMIZER_NAME,
            OPTIMIZER_VERSION,
            calibrated.panel.instrument_ids,
            self.settings.model_dump(),
            calibrated.config,
        )


def configured_strategy(settings: Settings) -> Strategy:
    """The strategy that the commands of Stages 6 and 7 work on."""

    market, regime = settings.monte_carlo, settings.regime_detection
    return Strategy(
        symbols=market.instruments,
        lookback_sessions=market.lookback_sessions,
        settings=settings.portfolio_optimization,
        regime_config=WalkForwardConfig(**regime.model_dump(exclude={"instruments"})),
        regime_symbol=regime.instruments[0],
        calendar=SessionCalendar("XNYS"),
    )


@dataclass(frozen=True)
class PortfolioRun:
    """``previous_as_of`` is the cutoff of the last accepted portfolio, None if there was none.

    ``created`` is False when the same run was already stored.
    """

    record: PortfolioRecord
    previous_as_of: datetime | None
    created: bool


def accepted_portfolios(
    repository: PortfolioRepository, family: str, before: datetime, is_accepted: IsAccepted
) -> Iterator[PortfolioRecord]:
    """What a strategy bought before ``before``: its accepted portfolios, newest first.

    A vetoed portfolio was never bought. One that has not been judged raises, because it may still
    be accepted, so nobody knows what the strategy holds.
    """

    runs = repository.runs_after(family, None).items()
    for as_of, key in sorted(((as_of, key) for key, as_of in runs if as_of < before), reverse=True):
        accepted = is_accepted(key)
        if accepted is None:
            raise ValueError(
                f"the portfolio for {_day(as_of)} has not been judged, so the current holdings are "
                "unknown; run `python -m risk_engine check` for that date first"
            )
        if accepted:
            yield repository.load(key)


def current_holdings(last: PortfolioRecord, panel: ReturnPanel) -> FloatArray:
    """The weights of ``last`` at the end of ``panel``, moved by prices since they were traded.

    The portfolio counts as traded in full at the close of the session after its cutoff, as in the
    evaluation protocol. What the real account holds is up to ``HeldWeights``.
    """

    if last.as_of not in panel.sessions:
        raise ValueError(
            f"the last accepted portfolio, of {_day(last.as_of)}, is not among the "
            f"{len(panel.sessions)} sessions from {_day(panel.sessions[0])} to "
            f"{_day(panel.sessions[-1])}, so its current weights are unknown; run a date closer to "
            "it first"
        )
    traded = panel.sessions.index(last.as_of) + 1
    return drift_weights(last.target.weights, panel.values[traded + 1 :])


def run_portfolio(
    engine: Engine,
    strategy: Strategy,
    *,
    as_of: datetime,
    is_accepted: IsAccepted,
    held_weights: HeldWeights | None = None,
) -> PortfolioRun:
    """Optimize and store the portfolio for the last session completed by ``as_of``.

    It starts from what ``held_weights`` says the account holds, whatever was accepted before.
    Without ``held_weights`` it assumes that the last accepted portfolio was bought in full, see
    ``current_holdings``, and it starts from nothing if there is none.

    Running a date again stores nothing new. A failed solve raises ``OptimizationError``. A date
    that does not come after all stored ones raises ``ValueError``, and so does one after a
    portfolio that has not been judged. Neither stores anything.
    """

    calibrated = strategy.calibrate(engine, as_of)
    panel, family = calibrated.panel, strategy.family_key(calibrated)
    cutoff = panel.sessions[-1]
    repository = PortfolioRepository(engine)
    last = next(accepted_portfolios(repository, family, cutoff, is_accepted), None)
    previous_as_of = None if last is None else last.as_of
    if held_weights is not None:
        holdings = held_weights(cutoff, panel.instrument_ids)
    else:
        holdings = None if last is None else current_holdings(last, panel)
    problem, regimes = build_problem(calibrated, strategy.settings, holdings)
    record = PortfolioRecord(
        optimizer_name=OPTIMIZER_NAME,
        optimizer_version=OPTIMIZER_VERSION,
        problem=problem,
        target=optimize_mean_variance(problem),
        regimes=regimes,
        settings=strategy.settings.model_dump(),
        calibration_config=calibrated.config,
        input_hash=calibrated.input_hash,
        as_of=cutoff,
    )
    _require_newest(record, repository.runs_after(family, previous_as_of), is_accepted)
    return PortfolioRun(record, previous_as_of, repository.save(record))


def _require_newest(
    record: PortfolioRecord, stored: dict[str, datetime], is_accepted: IsAccepted
) -> None:
    """Refuse a new run if ``stored``, the runs after the one it starts from, has any other.

    Earlier runs that were vetoed do not count, because nothing was bought.
    """

    others = {
        key: as_of
        for key, as_of in stored.items()
        if as_of >= record.as_of or is_accepted(key) is not False
    }
    if not others or record.portfolio_key in others:
        return
    same_date = [key for key, as_of in others.items() if as_of == record.as_of]
    if same_date:
        raise ValueError(
            f"the portfolio for {_day(record.as_of)} is already stored as {same_date[0]}, made "
            "from other data or holdings; stored portfolios are never replaced"
        )
    raise ValueError(
        f"cannot add {_day(record.as_of)}, because {_day(max(others.values()))} is already stored; "
        "each portfolio starts from the one before it, so run dates in order and one at a time"
    )


def _day(stamp: datetime) -> str:
    return stamp.astimezone(UTC).date().isoformat()
