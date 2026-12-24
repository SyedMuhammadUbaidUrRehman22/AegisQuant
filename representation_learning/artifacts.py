"""Content-addressed identities for fitted Stage 4 forecasters (no database access, no torch)."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np

from data_pipeline.schema.hashing import sha256_bytes
from feature_engineering.registry import FeatureRegistry
from representation_learning.contracts import TimeArray, WindowedDataset

type ConfigValue = str | int | float | bool | Sequence[ConfigValue] | None

# Relative POSIX path whose segments never start with a dot, so it cannot be absolute, contain a
# drive or backslash, or climb out of the checkpoint directory. The table reuses the pattern.
_SEGMENT = "[A-Za-z0-9_=-][A-Za-z0-9._=-]*"
CHECKPOINT_PATH_PATTERN = f"{_SEGMENT}(/{_SEGMENT})*"
_HASH = re.compile(r"[0-9a-f]{64}")
_CHECKPOINT_PATH = re.compile(CHECKPOINT_PATH_PATTERN)


def _canonical(payload: object) -> bytes:
    """Canonical JSON that rejects NaN and Infinity, which have no JSON form."""

    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _require_hash(value: str, field: str) -> None:
    if _HASH.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")


@dataclass(frozen=True)
class FeatureIdentity:
    """Full Stage 2 identity of one model input column."""

    name: str
    version: int
    definition_hash: str

    def __post_init__(self) -> None:
        if not self.name or self.version <= 0:
            raise ValueError("feature identity needs a name and a positive version")
        _require_hash(self.definition_hash, "definition_hash")

    def as_json(self) -> dict[str, str | int]:
        return {"name": self.name, "version": self.version, "definition_hash": self.definition_hash}


def feature_identities_from_registry(
    names: Sequence[str], registry: FeatureRegistry | None = None
) -> tuple[FeatureIdentity, ...]:
    """Resolve full Stage 2 identities in input-column order."""

    resolved = registry or FeatureRegistry()
    return tuple(
        FeatureIdentity(name, definition.version, definition.definition_hash)
        for name in names
        for definition in (resolved.get(name),)
    )


def config_hash(config: Mapping[str, ConfigValue]) -> str:
    """Hash of the complete fit configuration (architecture, optimizer, windows, seed, ...)."""

    return sha256_bytes(_canonical(dict(config)))


def utc_datetimes(times: TimeArray) -> tuple[datetime, ...]:
    """Convert the contract's UTC ``datetime64`` values to timezone-aware datetimes."""

    if np.any(np.isnat(times)):
        raise ValueError("times must not contain NaT")
    micros = times.astype("datetime64[us]")
    if np.any(micros != times):
        raise ValueError("times must have at most microsecond precision")
    return tuple(cast(datetime, item).replace(tzinfo=UTC) for item in micros.tolist())


def dataset_hash(train: WindowedDataset, validation: WindowedDataset) -> str:
    """Hash of every sample a fit could see, in order, with train and validation kept distinct."""

    digest = hashlib.sha256()
    for role, dataset in (("train", train), ("validation", validation)):
        digest.update(
            _canonical(
                {
                    "role": role,
                    "feature_names": list(dataset.feature_names),
                    "shape": list(dataset.windows.shape),
                }
            )
        )
        for values in (dataset.windows, dataset.targets, dataset.persistence):
            digest.update(np.ascontiguousarray(values, dtype="<f8").tobytes())
        digest.update(np.ascontiguousarray(dataset.instrument_ids, dtype="<i8").tobytes())
        for times in (dataset.origins, dataset.label_ends):
            digest.update(np.ascontiguousarray(times, dtype="<M8[ns]").tobytes())
    return digest.hexdigest()


def training_window(
    train: WindowedDataset, validation: WindowedDataset
) -> tuple[datetime, datetime]:
    """Return ``(trained_from, trained_through)`` for a fit.

    ``trained_from`` is the earliest training origin. ``trained_through`` is the latest label end in
    training or validation: validation labels choose the stopping point, so they are information the
    fitted model has used.
    """

    if len(train) == 0:
        raise ValueError("training window requires at least one training sample")
    latest = max(part.label_ends.max() for part in (train, validation) if len(part))
    start, end = utc_datetimes(np.array([train.origins.min(), latest], dtype="datetime64[ns]"))
    return start, end


def checkpoint_file_hash(path: Path) -> str:
    """SHA-256 of a checkpoint file's bytes."""

    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class ForecastFamily:
    """Models comparable over time: they differ only in training data and training window."""

    model_name: str
    model_version: int
    target_name: str
    horizon_sessions: int
    feature_set_hash: str
    config_hash: str


@dataclass(frozen=True)
class ForecastModelRecord:
    """Everything needed to persist one fitted forecaster and trace it to code, config and data.

    ``fold_metrics`` maps a fold number to its named held-out metrics. Metrics, promotion and
    checkpoint describe the result of the fit, so they are immutable but not part of ``model_key``.
    """

    model_name: str
    model_version: int
    target_name: str
    horizon_sessions: int
    feature_identities: tuple[FeatureIdentity, ...]
    config: Mapping[str, ConfigValue]
    dataset_hash: str
    trained_from: datetime
    trained_through: datetime
    fold_metrics: Mapping[int, Mapping[str, float]]
    promoted: bool
    promotion_reason: str
    checkpoint_hash: str | None = None
    checkpoint_path: str | None = None

    def __post_init__(self) -> None:
        if not self.model_name or not self.target_name:
            raise ValueError("model and target names must be nonempty")
        if self.model_version <= 0 or self.horizon_sessions <= 0:
            raise ValueError("model version and horizon must be positive")
        if not self.feature_identities:
            raise ValueError("at least one feature identity is required")
        if len({item.name for item in self.feature_identities}) != len(self.feature_identities):
            raise ValueError("feature identities must be unique by name")
        if self.trained_from.utcoffset() is None or self.trained_through.utcoffset() is None:
            raise ValueError("training window bounds must be timezone-aware")
        if self.trained_from >= self.trained_through:
            raise ValueError("trained_from must precede trained_through")
        _require_hash(self.dataset_hash, "dataset_hash")
        for fold, metrics in self.fold_metrics.items():
            if fold < 0 or not metrics or not all(metrics):
                raise ValueError("each fold needs a nonnegative number and named metrics")
            if not all(math.isfinite(value) for value in metrics.values()):
                raise ValueError("fold metrics must be finite")
        if not self.promotion_reason.strip():
            raise ValueError("a promotion decision needs a reason")
        if self.promoted and not self.fold_metrics:
            raise ValueError("a model cannot be promoted without held-out fold metrics")
        if (self.checkpoint_hash is None) != (self.checkpoint_path is None):
            raise ValueError("checkpoint hash and path must be given together")
        if self.checkpoint_hash is not None:
            _require_hash(self.checkpoint_hash, "checkpoint_hash")
        if (
            self.checkpoint_path is not None
            and _CHECKPOINT_PATH.fullmatch(self.checkpoint_path) is None
        ):
            raise ValueError("checkpoint_path must be a plain relative POSIX path")

    @property
    def config_hash(self) -> str:
        return config_hash(self.config)

    @property
    def feature_set_hash(self) -> str:
        """Hash of the ordered feature identities."""

        return sha256_bytes(_canonical(self.feature_identities_json))

    @property
    def family(self) -> ForecastFamily:
        return ForecastFamily(
            self.model_name,
            self.model_version,
            self.target_name,
            self.horizon_sessions,
            self.feature_set_hash,
            self.config_hash,
        )

    @property
    def model_key(self) -> str:
        """Identity hash of the fit's inputs; the same inputs always map to the same key."""

        return sha256_bytes(
            _canonical(
                {
                    "model_name": self.model_name,
                    "model_version": self.model_version,
                    "target_name": self.target_name,
                    "horizon_sessions": self.horizon_sessions,
                    "features": self.feature_identities_json,
                    "config_hash": self.config_hash,
                    "dataset_hash": self.dataset_hash,
                    "trained_from": self.trained_from.astimezone(UTC).isoformat(),
                    "trained_through": self.trained_through.astimezone(UTC).isoformat(),
                }
            )
        )

    @property
    def feature_identities_json(self) -> list[dict[str, str | int]]:
        return [item.as_json() for item in self.feature_identities]

    @property
    def config_json(self) -> dict[str, Any]:
        """The configuration as plain JSON types, exactly as hashed."""

        return cast(dict[str, Any], json.loads(_canonical(dict(self.config))))

    @property
    def fold_metrics_json(self) -> list[dict[str, Any]]:
        return [
            {
                "fold": int(fold),
                "metrics": {name: float(value) for name, value in self.fold_metrics[fold].items()},
            }
            for fold in sorted(self.fold_metrics)
        ]
