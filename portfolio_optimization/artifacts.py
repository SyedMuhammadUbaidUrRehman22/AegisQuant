"""Content-addressed identity of one optimized portfolio (no database access)."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any, cast

import numpy as np

from data_pipeline.schema.hashing import sha256_bytes
from monte_carlo.artifacts import ConfigValue
from portfolio_optimization.contracts import (
    PortfolioProblem,
    RegimeStatus,
    TargetPortfolio,
    one_way_turnover,
)
from portfolio_optimization.verification import require_best

_HASH = re.compile(r"[0-9a-f]{64}")


def _canonical(payload: object) -> bytes:
    """Canonical JSON without NaN or Infinity. Float text round-trips float64 bit for bit."""

    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _plain(config: Mapping[str, ConfigValue]) -> dict[str, Any]:
    """A configuration as plain JSON types, exactly as hashed."""

    return cast(dict[str, Any], json.loads(_canonical(dict(config))))


def _family_payload(
    optimizer_name: str,
    optimizer_version: int,
    instrument_ids: Sequence[int],
    settings: Mapping[str, ConfigValue],
    calibration_config: Mapping[str, ConfigValue],
) -> dict[str, Any]:
    return {
        "optimizer_name": optimizer_name,
        "optimizer_version": int(optimizer_version),
        "instrument_ids": [int(item) for item in instrument_ids],
        "settings": _plain(settings),
        "calibration_config": _plain(calibration_config),
    }


def family_key(
    optimizer_name: str,
    optimizer_version: int,
    instrument_ids: Sequence[int],
    settings: Mapping[str, ConfigValue],
    calibration_config: Mapping[str, ConfigValue],
) -> str:
    """Hash shared by runs of one strategy, which differ only in date, data and holdings.

    It can be computed before a run is solved, to find the portfolio that the strategy holds now.
    """

    return sha256_bytes(
        _canonical(
            _family_payload(
                optimizer_name, optimizer_version, instrument_ids, settings, calibration_config
            )
        )
    )


def problem_json(problem: PortfolioProblem) -> dict[str, Any]:
    """Every number of the problem, exactly as hashed; the instruments are separate."""

    previous = problem.previous_weights
    return {
        "expected_returns": problem.expected_returns.tolist(),
        "covariance": problem.covariance.tolist(),
        "risk_aversion": float(problem.risk_aversion),
        "max_weight": float(problem.max_weight),
        "cost_per_side": float(problem.cost_per_side),
        "previous_weights": None if previous is None else previous.tolist(),
    }


def problem_from_json(
    payload: Mapping[str, Any], instrument_ids: tuple[int, ...]
) -> PortfolioProblem:
    """Inverse of ``problem_json``; the contract checks every value again."""

    previous = payload["previous_weights"]
    return PortfolioProblem(
        instrument_ids=instrument_ids,
        expected_returns=np.asarray(payload["expected_returns"], dtype=np.float64),
        covariance=np.asarray(payload["covariance"], dtype=np.float64),
        risk_aversion=payload["risk_aversion"],
        max_weight=payload["max_weight"],
        cost_per_side=payload["cost_per_side"],
        previous_weights=None if previous is None else np.asarray(previous, dtype=np.float64),
    )


@dataclass(frozen=True, eq=False)
class PortfolioRecord:
    """One optimized portfolio, traceable to its code, data, settings and problem.

    A record can only hold the best portfolio its problem allows. Weights from a failed solve raise
    ``OptimizationError`` here, so they can never be stored.

    ``as_of`` is the information cutoff: the close of the last session used. Raise
    ``optimizer_version`` when a change to the code changes the weights. Compare records by
    ``portfolio_key``; ``==`` is object identity.
    """

    optimizer_name: str
    optimizer_version: int
    problem: PortfolioProblem
    target: TargetPortfolio
    regimes: RegimeStatus
    settings: Mapping[str, ConfigValue]
    calibration_config: Mapping[str, ConfigValue]
    input_hash: str
    as_of: datetime

    def __post_init__(self) -> None:
        if not 0 < len(self.optimizer_name) <= 64 or self.optimizer_version <= 0:
            raise ValueError("an optimizer needs a name of 1-64 characters and a positive version")
        if _HASH.fullmatch(self.input_hash) is None:
            raise ValueError("input_hash must be a lowercase SHA-256 digest")
        if self.as_of.utcoffset() is None:
            raise ValueError("as_of must be timezone-aware")
        problem, target = self.problem, self.target
        if target.instrument_ids != problem.instrument_ids:
            raise ValueError("target and problem must have the same instruments in the same order")
        previous = problem.previous_weights
        turnover = None if previous is None else one_way_turnover(target.weights, previous)
        if target.turnover != turnover:
            raise ValueError(f"turnover must be {turnover}, measured from the previous weights")
        require_best(problem, target.weights)

    @property
    def settings_json(self) -> dict[str, Any]:
        return _plain(self.settings)

    @property
    def calibration_json(self) -> dict[str, Any]:
        return _plain(self.calibration_config)

    def _family(self) -> dict[str, Any]:
        return _family_payload(
            self.optimizer_name,
            self.optimizer_version,
            self.problem.instrument_ids,
            self.settings,
            self.calibration_config,
        )

    @property
    def family_key(self) -> str:
        """The strategy's key, see the function ``family_key``."""

        return sha256_bytes(_canonical(self._family()))

    @property
    def portfolio_key(self) -> str:
        """Hash of everything that went into the run; the same inputs always give the same key.

        The regime status is included, so that a stored age or reason cannot change unnoticed. The
        weights are not: they follow from the problem, and every load checks that they still do.
        """

        return sha256_bytes(
            _canonical(
                {
                    **self._family(),
                    "problem": problem_json(self.problem),
                    "regimes": asdict(self.regimes),
                    "input_hash": self.input_hash,
                    "as_of": self.as_of.astimezone(UTC).isoformat(),
                }
            )
        )
