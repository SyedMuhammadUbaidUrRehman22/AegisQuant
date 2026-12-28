"""Immutable storage of optimized portfolios and point-in-time reads for Stage 6."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
from sqlalchemy import Connection, Engine, func, insert, select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from portfolio_optimization.artifacts import PortfolioRecord, problem_from_json, problem_json
from portfolio_optimization.contracts import OptimizationError, RegimeStatus, TargetPortfolio
from portfolio_optimization.tables import portfolio_runs, portfolio_weights


def _run_row(record: PortfolioRecord) -> dict[str, Any]:
    return {
        "portfolio_key": record.portfolio_key,
        "family_key": record.family_key,
        "optimizer_name": record.optimizer_name,
        "optimizer_version": record.optimizer_version,
        "instrument_ids": [int(item) for item in record.problem.instrument_ids],
        "problem": problem_json(record.problem),
        "settings": record.settings_json,
        "calibration_config": record.calibration_json,
        "input_hash": record.input_hash,
        "as_of": record.as_of,
        "risk_estimate": record.regimes.risk_estimate,
        "fallback_reason": record.regimes.fallback_reason,
        "regime_signal_age_sessions": record.regimes.signal_age_sessions,
        "regime_model_age_sessions": record.regimes.model_age_sessions,
        "cash_weight": record.target.cash_weight,
        "turnover": record.target.turnover,
    }


def _load(connection: Connection, portfolio_key: str) -> PortfolioRecord:
    run = connection.execute(
        select(portfolio_runs).where(portfolio_runs.c.portfolio_key == portfolio_key)
    ).one_or_none()
    if run is None:
        raise KeyError(f"unknown portfolio run: {portfolio_key}")
    weights = {
        row.instrument_id: row.weight
        for row in connection.execute(
            select(portfolio_weights).where(portfolio_weights.c.portfolio_key == portfolio_key)
        )
    }
    instrument_ids = tuple(run.instrument_ids)
    try:
        if weights.keys() != set(instrument_ids):
            raise ValueError("the weights do not cover exactly the run's instruments")
        record = PortfolioRecord(
            optimizer_name=run.optimizer_name,
            optimizer_version=run.optimizer_version,
            problem=problem_from_json(run.problem, instrument_ids),
            target=TargetPortfolio(
                instrument_ids=instrument_ids,
                weights=np.array([weights[item] for item in instrument_ids], dtype=np.float64),
                cash_weight=run.cash_weight,
                turnover=run.turnover,
            ),
            regimes=RegimeStatus(
                fallback_reason=run.fallback_reason,
                signal_age_sessions=run.regime_signal_age_sessions,
                model_age_sessions=run.regime_model_age_sessions,
                risk_estimate=run.risk_estimate,
            ),
            settings=run.settings,
            calibration_config=run.calibration_config,
            input_hash=run.input_hash,
            as_of=run.as_of,
        )
        verified = record.portfolio_key == portfolio_key and record.family_key == run.family_key
    except (KeyError, TypeError, ValueError, OptimizationError) as error:
        raise ValueError(f"stored portfolio run {portfolio_key} is invalid: {error}") from error
    if not verified:
        raise ValueError(f"stored portfolio run {portfolio_key} does not match its identity")
    return record


class PortfolioRepository:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def save(self, record: PortfolioRecord) -> bool:
        """Insert a run and its weights in one transaction: both persist or neither does.

        Returns whether the run was new. Saving the same run again adds nothing. If the same inputs
        now give different weights, for example after a solver upgrade, it raises.
        """

        key = record.portfolio_key
        with self._engine.begin() as connection:
            created = connection.execute(
                pg_insert(portfolio_runs)
                .values(_run_row(record))
                .on_conflict_do_nothing(index_elements=(portfolio_runs.c.portfolio_key,))
                .returning(portfolio_runs.c.portfolio_key)
            ).first()
            if created is not None:
                target = record.target
                connection.execute(
                    insert(portfolio_weights),
                    [
                        {"portfolio_key": key, "instrument_id": int(item), "weight": float(weight)}
                        for item, weight in zip(target.instrument_ids, target.weights, strict=True)
                    ],
                )
                return True
            stored = _load(connection, key).target
        if stored.cash_weight != record.target.cash_weight or not np.array_equal(
            stored.weights, record.target.weights
        ):
            raise ValueError(f"portfolio run {key} is already stored with different weights")
        return False

    def load(self, portfolio_key: str) -> PortfolioRecord:
        """Rebuild a stored run. An edited row raises: the inputs no longer give the run's key, or
        the weights are no longer the best allowed."""

        with self._engine.connect() as connection:
            return _load(connection, portfolio_key)

    def runs_after(self, family_key: str, cutoff: datetime | None) -> dict[str, datetime]:
        """``as_of`` by key of the family's runs later than ``cutoff``, or of all if it is None."""

        runs = select(portfolio_runs.c.portfolio_key, portfolio_runs.c.as_of).where(
            portfolio_runs.c.family_key == family_key
        )
        if cutoff is not None:
            runs = runs.where(portfolio_runs.c.as_of > cutoff)
        with self._engine.connect() as connection:
            return {row.portfolio_key: row.as_of for row in connection.execute(runs)}

    def latest_run(self, family_key: str, as_of: datetime) -> PortfolioRecord | None:
        """The family's run with the latest cutoff at or before ``as_of``, or None.

        A run based on later data is never returned. Callers decide whether the returned ``as_of``
        and regime status are good enough. Two runs that share the winning cutoff, for example after
        a price revision, raise as ambiguous.
        """

        if as_of.utcoffset() is None:
            raise ValueError("as_of must be timezone-aware")
        latest = (
            select(func.max(portfolio_runs.c.as_of))
            .where(portfolio_runs.c.family_key == family_key, portfolio_runs.c.as_of <= as_of)
            .scalar_subquery()
        )
        with self._engine.connect() as connection:
            keys = connection.scalars(
                select(portfolio_runs.c.portfolio_key)
                .where(portfolio_runs.c.family_key == family_key, portfolio_runs.c.as_of == latest)
                .order_by(portfolio_runs.c.portfolio_key)
            ).all()
            if len(keys) > 1:
                raise ValueError(
                    f"ambiguous portfolio family: runs {list(keys)} share the same as_of"
                )
            return _load(connection, keys[0]) if keys else None
