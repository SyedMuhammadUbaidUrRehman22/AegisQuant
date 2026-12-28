"""Turn stored features into one optimized, checked and stored Stage 6 portfolio."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import Engine

from config.settings import PortfolioOptimizationSettings
from data_pipeline.ingestion.calendars import SessionCalendar
from monte_carlo.calibration import (
    DEFAULT_MAX_LABEL_DRIFT,
    DEFAULT_MIN_STATE_SESSIONS,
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


@dataclass(frozen=True)
class PortfolioRun:
    """``previous_as_of`` is the cutoff of the portfolio held until now, None if there was none.

    ``created`` is False when the same run was already stored.
    """

    record: PortfolioRecord
    previous_as_of: datetime | None
    created: bool


def current_holdings(last: PortfolioRecord, panel: ReturnPanel) -> FloatArray:
    """The weights of ``last`` at the end of ``panel``, moved by prices since they were traded.

    Until Stage 8 executes orders, a portfolio counts as traded in full at the close of the session
    after its cutoff, as in the evaluation protocol.
    """

    if last.as_of not in panel.sessions:
        raise ValueError(
            f"the last portfolio, of {_day(last.as_of)}, is not among the {len(panel.sessions)} "
            f"sessions from {_day(panel.sessions[0])} to {_day(panel.sessions[-1])}, so its "
            "current weights are unknown; run a date closer to it first"
        )
    traded = panel.sessions.index(last.as_of) + 1
    return drift_weights(last.target.weights, panel.values[traded + 1 :])


def run_portfolio(
    engine: Engine,
    *,
    as_of: datetime,
    symbols: Sequence[str],
    lookback_sessions: int,
    settings: PortfolioOptimizationSettings,
    regime_config: WalkForwardConfig,
    regime_symbol: str,
    calendar: SessionCalendar | None,
    min_state_sessions: float = DEFAULT_MIN_STATE_SESSIONS,
    max_label_drift: float = DEFAULT_MAX_LABEL_DRIFT,
) -> PortfolioRun:
    """Optimize and store the portfolio for the last session completed by ``as_of``.

    It starts from the strategy's previous portfolio, or from nothing if this is its first. Another
    setting, instrument or regime configuration makes another strategy.

    Running a date again stores nothing new. A failed solve raises ``OptimizationError``, and a date
    that does not come after all stored ones raises ``ValueError``. Neither stores anything.
    """

    calibrated = read_calibration(
        engine,
        as_of=as_of,
        symbols=symbols,
        lookback_sessions=lookback_sessions,
        drift="zero",
        regime_conditioning=settings.regime_effect != "none",
        regime_config=regime_config,
        regime_symbol=regime_symbol,
        calendar=calendar,
        min_state_sessions=min_state_sessions,
        max_label_drift=max_label_drift,
    )
    panel, options = calibrated.panel, settings.model_dump()
    cutoff = panel.sessions[-1]
    repository = PortfolioRepository(engine)
    family = family_key(
        OPTIMIZER_NAME, OPTIMIZER_VERSION, panel.instrument_ids, options, calibrated.config
    )
    last = repository.latest_run(family, cutoff - timedelta(microseconds=1))
    previous_as_of = None if last is None else last.as_of
    problem, regimes = build_problem(
        calibrated, settings, None if last is None else current_holdings(last, panel)
    )
    record = PortfolioRecord(
        optimizer_name=OPTIMIZER_NAME,
        optimizer_version=OPTIMIZER_VERSION,
        problem=problem,
        target=optimize_mean_variance(problem),
        regimes=regimes,
        settings=options,
        calibration_config=calibrated.config,
        input_hash=calibrated.input_hash,
        as_of=cutoff,
    )
    _require_newest(record, repository.runs_after(family, previous_as_of))
    return PortfolioRun(record, previous_as_of, repository.save(record))


def _require_newest(record: PortfolioRecord, stored: dict[str, datetime]) -> None:
    """Refuse a new run if ``stored``, the runs after the one it starts from, has any other."""

    if not stored or record.portfolio_key in stored:
        return
    same_date = [key for key, as_of in stored.items() if as_of == record.as_of]
    if same_date:
        raise ValueError(
            f"the portfolio for {_day(record.as_of)} is already stored as {same_date[0]}, made "
            "from other data; stored portfolios are never replaced"
        )
    raise ValueError(
        f"cannot add {_day(record.as_of)}, because {_day(max(stored.values()))} is already stored; "
        "each portfolio starts from the one before it, so run dates in order and one at a time"
    )


def _day(stamp: datetime) -> str:
    return stamp.astimezone(UTC).date().isoformat()
