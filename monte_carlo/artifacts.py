"""Content-addressed identities for Stage 5 scenario runs (no database or file access)."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, cast

import numpy as np

from data_pipeline.schema.hashing import sha256_bytes
from monte_carlo.contracts import MarketParameters, RegimeParameters, SimulationConfig

type ConfigValue = str | int | float | bool | Sequence[ConfigValue] | None

_HASH = re.compile(r"[0-9a-f]{64}")
_MAX_SEED = 2**63 - 1  # The seed is stored in a BIGINT column.


def _canonical(payload: object) -> bytes:
    """Canonical JSON without NaN or Infinity. Float text round-trips float64 bit for bit."""

    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _market_json(parameters: MarketParameters) -> dict[str, Any]:
    return {
        "log_mean": np.asarray(parameters.log_mean, dtype=np.float64).tolist(),
        "covariance": np.asarray(parameters.covariance, dtype=np.float64).tolist(),
    }


def parameters_json(parameters: MarketParameters | RegimeParameters) -> dict[str, Any]:
    """All parameter values as plain JSON types, exactly as hashed; instruments are separate."""

    if isinstance(parameters, MarketParameters):
        return {"kind": "market", **_market_json(parameters)}
    return {
        "kind": "regime",
        "initial": np.asarray(parameters.initial, dtype=np.float64).tolist(),
        "transition": np.asarray(parameters.transition, dtype=np.float64).tolist(),
        "regimes": [_market_json(item) for item in parameters.regimes],
    }


def parameters_from_json(
    payload: Mapping[str, Any], instrument_ids: tuple[int, ...]
) -> MarketParameters | RegimeParameters:
    """Inverse of ``parameters_json``; the contract revalidates every value."""

    def market(item: Mapping[str, Any]) -> MarketParameters:
        return MarketParameters(
            instrument_ids,
            np.asarray(item["log_mean"], dtype=np.float64),
            np.asarray(item["covariance"], dtype=np.float64),
        )

    if payload["kind"] == "market":
        return market(payload)
    if payload["kind"] != "regime":
        raise ValueError(f"unknown parameter kind {payload['kind']!r}")
    return RegimeParameters(
        np.asarray(payload["initial"], dtype=np.float64),
        np.asarray(payload["transition"], dtype=np.float64),
        tuple(market(item) for item in payload["regimes"]),
    )


@dataclass(frozen=True, eq=False)
class ScenarioRecord:
    """One scenario run, traceable to its code, parameters, configuration and data.

    ``as_of`` is the information cutoff: the close of the last session used in calibration.
    ``fallback_reason`` is set when regime conditioning was requested but regime-free parameters
    were used. ``simulator_name`` should be the same for such a run and a conditioned one, so that
    both belong to one ``family_key``.

    ``fallback_reason``, ``paths_hash`` and ``path_file`` are not part of ``scenario_key``.
    ``paths_hash`` (see ``monte_carlo.paths.content_hash``) is unknown until the simulation has run
    and is required for saving. Compare records by ``scenario_key``; ``==`` is object identity.
    """

    simulator_name: str
    simulator_version: int
    parameters: MarketParameters | RegimeParameters
    simulation: SimulationConfig
    calibration_config: Mapping[str, ConfigValue]
    input_hash: str
    as_of: datetime
    fallback_reason: str | None = None
    paths_hash: str | None = None
    path_file: str | None = None

    def __post_init__(self) -> None:
        if not 0 < len(self.simulator_name) <= 64 or self.simulator_version <= 0:
            raise ValueError("a simulator needs a name of 1-64 characters and a positive version")
        if self.simulation.seed > _MAX_SEED:
            raise ValueError("seed must fit in a signed 64-bit integer")
        if self.as_of != self.as_of or self.as_of.utcoffset() is None:
            raise ValueError("as_of must be timezone-aware")
        for field, value in (("input_hash", self.input_hash), ("paths_hash", self.paths_hash)):
            if value is not None and _HASH.fullmatch(value) is None:
                raise ValueError(f"{field} must be a lowercase SHA-256 digest")
        if self.fallback_reason is not None:
            if not self.fallback_reason.strip():
                raise ValueError("fallback_reason must not be blank")
            if not isinstance(self.parameters, MarketParameters):
                raise ValueError("only a run with regime-free parameters can be a fallback")
        if self.path_file is not None:
            if self.paths_hash is None:
                raise ValueError("a path file needs a paths_hash")
            if self.path_file != self.path_name:
                raise ValueError("path_file must be <scenario_key>.npz")

    @property
    def instrument_ids(self) -> tuple[int, ...]:
        return tuple(int(item) for item in self.parameters.instrument_ids)

    @property
    def simulation_json(self) -> dict[str, int | bool]:
        return {
            "n_paths": int(self.simulation.n_paths),
            "n_steps": int(self.simulation.n_steps),
            "seed": int(self.simulation.seed),
            "antithetic": bool(self.simulation.antithetic),
        }

    @property
    def calibration_json(self) -> dict[str, Any]:
        """The calibration configuration as plain JSON types, exactly as hashed."""

        return cast(dict[str, Any], json.loads(_canonical(dict(self.calibration_config))))

    def _family_payload(self) -> dict[str, Any]:
        return {
            "simulator_name": self.simulator_name,
            "simulator_version": int(self.simulator_version),
            "instrument_ids": list(self.instrument_ids),
            "simulation": self.simulation_json,
            "calibration_config": self.calibration_json,
        }

    @property
    def family_key(self) -> str:
        """Hash shared by runs that differ only in data: parameters, input hash and ``as_of``."""

        return sha256_bytes(_canonical(self._family_payload()))

    @property
    def scenario_key(self) -> str:
        """Identity hash of the run's inputs; the same inputs always map to the same key."""

        return sha256_bytes(
            _canonical(
                {
                    **self._family_payload(),
                    "parameters": parameters_json(self.parameters),
                    "input_hash": self.input_hash,
                    "as_of": self.as_of.astimezone(UTC).isoformat(),
                }
            )
        )

    @property
    def path_name(self) -> str:
        """Name of this run's path file, relative to the configured output directory."""

        return f"{self.scenario_key}.npz"
