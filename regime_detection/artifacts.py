"""Content-addressed identities and JSON serialization for fitted regime models (no I/O)."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np

from feature_engineering.registry import FeatureRegistry
from regime_detection.features import EmissionMatrix
from regime_detection.hmm.gaussian import FloatArray, GaussianHMM

PARAMETERS_FORMAT = 1
_HASH = re.compile(r"[0-9a-f]{64}")

ConfigValue = str | int | float | bool


def _canonical(payload: object) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _require_hash(value: str, field: str) -> None:
    if _HASH.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")


@dataclass(frozen=True)
class FeatureIdentity:
    name: str
    version: int
    definition_hash: str

    def __post_init__(self) -> None:
        if not self.name or self.version <= 0:
            raise ValueError("feature identity needs a name and a positive version")
        _require_hash(self.definition_hash, "definition_hash")

    def as_json(self) -> dict[str, str | int]:
        return {"name": self.name, "version": self.version, "definition_hash": self.definition_hash}


def config_hash(config: Mapping[str, ConfigValue]) -> str:
    """Hash of the fit configuration (state count, seed, restarts, tolerances, ...)."""

    return hashlib.sha256(_canonical(dict(config))).hexdigest()


def emission_data_hash(matrix: EmissionMatrix) -> str:
    """Hash of the exact training data: instrument, feature order, timestamps and float64 bytes."""

    digest = hashlib.sha256(
        _canonical(
            {
                "instrument_id": matrix.instrument_id,
                "feature_names": list(matrix.feature_names),
                "timestamps": [stamp.tz_convert("UTC").isoformat() for stamp in matrix.timestamps],
                "shape": list(matrix.values.shape),
            }
        )
    )
    digest.update(np.ascontiguousarray(matrix.values, dtype="<f8").tobytes())
    return digest.hexdigest()


def model_to_parameters(
    model: GaussianHMM, standardization_mean: FloatArray, standardization_std: FloatArray
) -> dict[str, Any]:
    """JSON-safe parameters. Python's float repr round-trips float64 exactly through JSONB."""

    mean = np.asarray(standardization_mean, dtype=np.float64)
    std = np.asarray(standardization_std, dtype=np.float64)
    if mean.shape != (model.n_features,) or std.shape != (model.n_features,):
        raise ValueError("standardization vectors must match the model's feature count")
    if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(std)) and np.all(std > 0)):
        raise ValueError("standardization must be finite with positive scale")
    return {
        "format": PARAMETERS_FORMAT,
        "kind": "gaussian_hmm_diagonal",
        "startprob": model.startprob.tolist(),
        "transmat": model.transmat.tolist(),
        "means": model.means.tolist(),
        "variances": model.variances.tolist(),
        "n_iter": model.n_iter,
        "standardization": {"mean": mean.tolist(), "std": std.tolist()},
    }


def model_from_parameters(
    parameters: Mapping[str, Any],
    *,
    log_likelihood: float,
    converged: bool,
    n_observations: int,
) -> tuple[GaussianHMM, FloatArray, FloatArray]:
    """Rebuild the model and its standardization from ``model_to_parameters`` output."""

    if parameters.get("format") != PARAMETERS_FORMAT:
        raise ValueError(f"unsupported regime parameter format: {parameters.get('format')!r}")
    if parameters.get("kind") != "gaussian_hmm_diagonal":
        raise ValueError(f"unsupported regime model kind: {parameters.get('kind')!r}")
    model = GaussianHMM(
        startprob=np.asarray(parameters["startprob"], dtype=np.float64),
        transmat=np.asarray(parameters["transmat"], dtype=np.float64),
        means=np.asarray(parameters["means"], dtype=np.float64),
        variances=np.asarray(parameters["variances"], dtype=np.float64),
        log_likelihood=log_likelihood,
        n_iter=int(parameters["n_iter"]),
        converged=converged,
        n_observations=n_observations,
    )
    k, d = model.n_states, model.n_features
    if model.startprob.shape != (k,) or model.transmat.shape != (k, k):
        raise ValueError("stored parameters have inconsistent shapes")
    if model.variances.shape != (k, d):
        raise ValueError("stored parameters have inconsistent shapes")
    standardization = parameters["standardization"]
    mean = np.asarray(standardization["mean"], dtype=np.float64)
    std = np.asarray(standardization["std"], dtype=np.float64)
    if mean.shape != (d,) or std.shape != (d,):
        raise ValueError("stored standardization does not match the feature count")
    return model, mean, std


@dataclass(frozen=True)
class RegimeModelRecord:
    """Everything needed to persist one fitted model and trace it to code, config and data."""

    model_name: str
    model_version: int
    instrument_id: int
    feature_identities: tuple[FeatureIdentity, ...]
    config: Mapping[str, ConfigValue]
    data_hash: str
    trained_from: datetime
    trained_through: datetime
    model: GaussianHMM
    standardization_mean: FloatArray
    standardization_std: FloatArray

    def __post_init__(self) -> None:
        if not self.model_name or self.model_version <= 0 or self.instrument_id <= 0:
            raise ValueError("model name, version and instrument must be nonempty and positive")
        if not self.feature_identities:
            raise ValueError("at least one feature identity is required")
        if len(self.feature_identities) != self.model.n_features:
            raise ValueError("feature identities must match the model's feature count")
        if self.trained_from.utcoffset() is None or self.trained_through.utcoffset() is None:
            raise ValueError("training window bounds must be timezone-aware")
        if self.trained_from > self.trained_through:
            raise ValueError("trained_from must not follow trained_through")
        if not (np.isfinite(self.model.log_likelihood) and np.isfinite(self.model.bic)):
            raise ValueError("model scores must be finite")
        _require_hash(self.data_hash, "data_hash")

    @property
    def config_hash(self) -> str:
        return config_hash(self.config)

    @property
    def model_key(self) -> str:
        """Identity hash; deterministic fits of the same inputs map to the same key."""

        return hashlib.sha256(
            _canonical(
                {
                    "model_name": self.model_name,
                    "model_version": self.model_version,
                    "instrument_id": self.instrument_id,
                    "features": [item.as_json() for item in self.feature_identities],
                    "config_hash": self.config_hash,
                    "data_hash": self.data_hash,
                    "trained_from": self.trained_from.astimezone(UTC).isoformat(),
                    "trained_through": self.trained_through.astimezone(UTC).isoformat(),
                }
            )
        ).hexdigest()

    @property
    def parameters(self) -> dict[str, Any]:
        return model_to_parameters(self.model, self.standardization_mean, self.standardization_std)

    @property
    def feature_identities_json(self) -> list[dict[str, str | int]]:
        return [item.as_json() for item in self.feature_identities]


def feature_identities_from_registry(
    names: Sequence[str], registry: FeatureRegistry | None = None
) -> tuple[FeatureIdentity, ...]:
    """Resolve full Stage 2 identities in emission-column order."""

    resolved = registry or FeatureRegistry()
    return tuple(
        FeatureIdentity(name, definition.version, definition.definition_hash)
        for name in names
        for definition in (resolved.get(name),)
    )
