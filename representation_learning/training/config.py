"""Validated LSTM training configuration and its content hash (importable without torch)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from data_pipeline.schema.hashing import canonical_json_bytes, sha256_bytes

_INTEGER_FIELDS = ("hidden_size", "num_layers", "batch_size", "max_epochs", "patience", "seed")
_FLOAT_FIELDS = ("dropout", "learning_rate", "weight_decay", "gradient_clip_norm")


@dataclass(frozen=True)
class LSTMConfig:
    """Everything that determines a fit besides the data.

    The defaults are deliberately small (about 1,500 weights for five features) because daily
    financial history is limited and noisy; they were not tuned on market data.
    """

    hidden_size: int = 16
    num_layers: int = 1
    dropout: float = 0.1
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    max_epochs: int = 30
    patience: int = 5
    gradient_clip_norm: float = 1.0
    seed: int = 0

    def __post_init__(self) -> None:
        for name in _INTEGER_FIELDS:
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        for name in _FLOAT_FIELDS:
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            # 1 and 1.0 are the same setting, so they must share one hash.
            object.__setattr__(self, name, float(value))
        for name in ("hidden_size", "num_layers", "batch_size", "max_epochs", "patience"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.learning_rate <= 0.0 or self.gradient_clip_norm <= 0.0:
            raise ValueError("learning_rate and gradient_clip_norm must be positive")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must not be negative")
        if not 0 <= self.seed < 2**63:
            raise ValueError("seed must be in [0, 2**63)")

    def as_json(self) -> dict[str, int | float]:
        return asdict(self)

    @property
    def config_hash(self) -> str:
        """SHA-256 of the canonical JSON form of every field."""

        return sha256_bytes(canonical_json_bytes(self.as_json()))
