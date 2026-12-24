"""Verified checkpoints for fitted LSTM forecasters (requires the ``ml`` extra).

A checkpoint is a ``torch.save`` dictionary of weight tensors, one JSON metadata string and a
SHA-256 over both. It is loaded with ``weights_only=True``, so it cannot run arbitrary pickle code.
The embedded hash detects corruption and partial edits. Someone who can rewrite the whole file can
also rewrite that hash, so pass ``expected_hash`` from a trusted record when provenance matters.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from representation_learning.training.config import LSTMConfig
from representation_learning.training.trainer import (
    EpochLoss,
    FittedLSTM,
    LSTMForecaster,
    Scaler,
    build_model,
)

CHECKPOINT_FORMAT = 1
_HASH = re.compile(r"[0-9a-f]{64}")
_KEYS = {"metadata", "weights", "content_hash"}


class CheckpointError(ValueError):
    """The checkpoint is unreadable, malformed or fails verification."""


@dataclass(frozen=True)
class LoadedCheckpoint:
    forecaster: LSTMForecaster
    dataset_hash: str
    content_hash: str
    torch_version: str

    @property
    def config(self) -> LSTMConfig:
        return self.forecaster.config

    @property
    def config_hash(self) -> str:
        return self.config.config_hash

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self.forecaster.fitted.feature_names


def _content_hash(metadata: str, weights: Mapping[str, Tensor]) -> str:
    digest = hashlib.sha256()

    def add(part: bytes) -> None:
        digest.update(len(part).to_bytes(8, "little"))
        digest.update(part)

    add(metadata.encode())
    for name in sorted(weights):
        values = weights[name].detach().cpu().contiguous().numpy()
        add(name.encode())
        add(f"{values.dtype.str}{values.shape}".encode())
        add(values.tobytes())
    return digest.hexdigest()


def _scaler_json(scaler: Scaler) -> dict[str, list[float]]:
    return {"mean": scaler.mean.tolist(), "scale": scaler.scale.tolist()}


def _scaler(payload: Mapping[str, Any], size: int) -> Scaler:
    scaler = Scaler(
        np.asarray(payload["mean"], dtype=np.float64),
        np.asarray(payload["scale"], dtype=np.float64),
    )
    if scaler.mean.shape != (size,):
        raise ValueError("a scaler has the wrong size")
    return scaler


def save_checkpoint(forecaster: LSTMForecaster, path: Path, *, dataset_hash: str) -> str:
    """Atomically write a fitted forecaster, replacing ``path``, and return its content hash."""

    if _HASH.fullmatch(dataset_hash) is None:
        raise ValueError("dataset_hash must be a lowercase SHA-256 digest")
    fitted = forecaster.fitted
    # Python's float repr round-trips float64 exactly, so JSON keeps the scalers bit-identical.
    metadata = json.dumps(
        {
            "format": CHECKPOINT_FORMAT,
            "config": forecaster.config.as_json(),
            "config_hash": forecaster.config.config_hash,
            "dataset_hash": dataset_hash,
            "feature_names": list(fitted.feature_names),
            "sequence_length": fitted.sequence_length,
            "scalers": {
                "features": _scaler_json(fitted.features),
                "persistence": _scaler_json(fitted.persistence),
                "residual": _scaler_json(fitted.residual),
            },
            "history": [asdict(entry) for entry in fitted.history],
            "best_epoch": fitted.best_epoch,
            "torch_version": str(torch.__version__),
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    weights = dict(fitted.model.state_dict())
    content_hash = _content_hash(metadata, weights)

    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(handle, "wb") as stream:
            torch.save(
                {"metadata": metadata, "weights": weights, "content_hash": content_hash}, stream
            )
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return content_hash


def load_checkpoint(path: Path, *, expected_hash: str | None = None) -> LoadedCheckpoint:
    """Verify and rebuild a forecaster. A missing file raises ``FileNotFoundError``."""

    with path.open("rb") as stream:
        try:
            payload = torch.load(stream, map_location="cpu", weights_only=True)
        except Exception as error:  # torch raises many types for corrupt or unsafe files
            raise CheckpointError(f"cannot safely read checkpoint {path}") from error
    if not isinstance(payload, dict) or set(payload) != _KEYS:
        raise CheckpointError("checkpoint has unexpected contents")
    metadata, weights, content_hash = (
        payload["metadata"],
        payload["weights"],
        payload["content_hash"],
    )
    if (
        not isinstance(metadata, str)
        or not isinstance(weights, dict)
        or not all(isinstance(k, str) and isinstance(v, Tensor) for k, v in weights.items())
    ):
        raise CheckpointError("checkpoint has unexpected contents")
    if _content_hash(metadata, weights) != content_hash:
        raise CheckpointError("checkpoint content does not match its hash")
    if expected_hash is not None and content_hash != expected_hash:
        raise CheckpointError("checkpoint is not the expected one")
    try:
        return _rebuild(json.loads(metadata), weights, content_hash)
    except (KeyError, TypeError, ValueError, RuntimeError) as error:
        raise CheckpointError(f"checkpoint is invalid: {error}") from error


def _rebuild(
    metadata: Mapping[str, Any], weights: Mapping[str, Tensor], content_hash: str
) -> LoadedCheckpoint:
    if metadata["format"] != CHECKPOINT_FORMAT:
        raise ValueError(f"unsupported format {metadata['format']!r}")
    config = LSTMConfig(**metadata["config"])
    if config.config_hash != metadata["config_hash"]:
        raise ValueError("config does not match its hash")
    feature_names = tuple(metadata["feature_names"])
    # Building a model draws initial weights, so protect the caller's random state.
    with torch.random.fork_rng(devices=[]):
        model = build_model(config, len(feature_names))
    model.load_state_dict(weights)
    model.eval()
    scalers = metadata["scalers"]
    fitted = FittedLSTM(
        model=model,
        feature_names=feature_names,
        sequence_length=metadata["sequence_length"],
        features=_scaler(scalers["features"], len(feature_names)),
        persistence=_scaler(scalers["persistence"], 1),
        residual=_scaler(scalers["residual"], 1),
        history=tuple(EpochLoss(**entry) for entry in metadata["history"]),
        best_epoch=metadata["best_epoch"],
    )
    return LoadedCheckpoint(
        forecaster=LSTMForecaster.from_fitted(config, fitted),
        dataset_hash=metadata["dataset_hash"],
        content_hash=content_hash,
        torch_version=metadata["torch_version"],
    )
