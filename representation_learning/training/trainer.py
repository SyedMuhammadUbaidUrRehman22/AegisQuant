"""Reproducible CPU training of the LSTM forecaster (requires the ``ml`` extra)."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from representation_learning.contracts import FloatArray, WindowedDataset
from representation_learning.models.lstm import LSTMRegressor
from representation_learning.training.config import LSTMConfig

# Floating-point reductions depend on the thread count, so it is fixed rather than inherited.
CPU_THREADS = 2
_INFERENCE_BATCH = 4096


class TrainingDivergedError(RuntimeError):
    """Training produced a NaN or infinite loss or gradient."""


@dataclass(frozen=True)
class Scaler:
    """Column means and positive scales estimated from training rows only."""

    mean: FloatArray
    scale: FloatArray

    def __post_init__(self) -> None:
        if self.mean.ndim != 1 or self.mean.shape != self.scale.shape:
            raise ValueError("scaler mean and scale must be aligned vectors")
        if not (np.all(np.isfinite(self.mean)) and np.all(np.isfinite(self.scale))):
            raise ValueError("scaler values must be finite")
        if np.any(self.scale <= 0.0):
            raise ValueError("scaler scales must be positive")

    @classmethod
    def fit(cls, rows: FloatArray) -> Scaler:
        mean = np.asarray(rows.mean(axis=0), dtype=np.float64)
        std = np.asarray(rows.std(axis=0), dtype=np.float64)
        # A constant column has only rounding noise as its deviation; dividing by it would explode.
        constant = std <= 1e-12 * np.maximum(1.0, np.abs(mean))
        return cls(mean, np.where(constant, 1.0, std))

    def transform(self, rows: FloatArray) -> FloatArray:
        return np.asarray((rows - self.mean) / self.scale, dtype=np.float64)

    def inverse(self, rows: FloatArray) -> FloatArray:
        return np.asarray(rows * self.scale + self.mean, dtype=np.float64)


@dataclass(frozen=True)
class EpochLoss:
    """Mean squared errors in target units; training loss is measured with dropout active."""

    epoch: int
    train_loss: float
    validation_loss: float


@dataclass(frozen=True)
class FittedLSTM:
    """Everything needed to forecast: best-epoch weights, training-row scalers and input layout."""

    model: LSTMRegressor
    feature_names: tuple[str, ...]
    sequence_length: int
    features: Scaler
    persistence: Scaler
    residual: Scaler
    history: tuple[EpochLoss, ...]
    best_epoch: int


def build_model(config: LSTMConfig, n_features: int) -> LSTMRegressor:
    return LSTMRegressor(n_features, config.hidden_size, config.num_layers, config.dropout)


@contextmanager
def _fixed_threads() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(CPU_THREADS)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@contextmanager
def _seeded(seed: int) -> Iterator[None]:
    """Seed the CPU generator that initialization and dropout use, then restore its state."""

    previous = torch.get_rng_state()
    torch.default_generator.manual_seed(seed)
    try:
        yield
    finally:
        torch.set_rng_state(previous)


def _tensor(values: FloatArray) -> Tensor:
    return torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))


def _column(values: FloatArray) -> FloatArray:
    return values.reshape(-1, 1)


class LSTMForecaster:
    """``Forecaster`` that adds an LSTM's residual forecast to the persistence value."""

    def __init__(self, config: LSTMConfig | None = None) -> None:
        self.config = config if config is not None else LSTMConfig()
        self._fitted: FittedLSTM | None = None

    @classmethod
    def from_fitted(cls, config: LSTMConfig, fitted: FittedLSTM) -> LSTMForecaster:
        forecaster = cls(config)
        forecaster._fitted = fitted
        return forecaster

    @property
    def name(self) -> str:
        return "lstm"

    @property
    def fitted(self) -> FittedLSTM:
        if self._fitted is None:
            raise RuntimeError("the forecaster has not been fitted")
        return self._fitted

    def fit(self, train: WindowedDataset, validation: WindowedDataset) -> None:
        """Train from scratch, keeping the weights of the epoch with the lowest validation loss."""

        self._fitted = None  # A failed refit must not leave an earlier model in place.
        if len(train) == 0 or len(validation) == 0:
            raise ValueError("training and validation sets must not be empty")
        if (
            train.feature_names != validation.feature_names
            or train.windows.shape[1:] != validation.windows.shape[1:]
        ):
            raise ValueError("training and validation windows must share one layout")

        n_features = len(train.feature_names)
        features = Scaler.fit(train.windows.reshape(-1, n_features))
        persistence = Scaler.fit(_column(train.persistence))
        residual = Scaler.fit(_column(train.targets - train.persistence))

        def tensors(data: WindowedDataset) -> tuple[Tensor, Tensor, Tensor]:
            return (
                _tensor(features.transform(data.windows)),
                _tensor(persistence.transform(_column(data.persistence))[:, 0]),
                _tensor(residual.transform(_column(data.targets - data.persistence))[:, 0]),
            )

        with _fixed_threads(), _seeded(self.config.seed):
            model, history, best_epoch = self._train(
                tensors(train), tensors(validation), float(residual.scale[0]) ** 2
            )
        self._fitted = FittedLSTM(
            model=model,
            feature_names=train.feature_names,
            sequence_length=int(train.windows.shape[1]),
            features=features,
            persistence=persistence,
            residual=residual,
            history=history,
            best_epoch=best_epoch,
        )

    def _train(
        self,
        train: tuple[Tensor, Tensor, Tensor],
        validation: tuple[Tensor, Tensor, Tensor],
        loss_unit: float,
    ) -> tuple[LSTMRegressor, tuple[EpochLoss, ...], int]:
        config = self.config
        windows, persistence, targets = train
        count = int(windows.shape[0])
        model = build_model(config, int(windows.shape[2]))
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        history: list[EpochLoss] = []
        best_loss = math.inf
        best_epoch = 0
        best_weights: dict[str, Tensor] = {}

        for epoch in range(1, config.max_epochs + 1):
            model.train()
            total = 0.0
            order = torch.randperm(count)
            for start in range(0, count, config.batch_size):
                batch = order[start : start + config.batch_size]
                optimizer.zero_grad()
                output = model(windows[batch], persistence[batch])
                loss = nn.functional.mse_loss(output, targets[batch])
                value = float(loss.item())
                if not math.isfinite(value):
                    raise TrainingDivergedError(f"training loss is {value} in epoch {epoch}")
                torch.autograd.backward(loss)
                norm = nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
                if not math.isfinite(float(norm)):
                    raise TrainingDivergedError(f"gradient norm is not finite in epoch {epoch}")
                optimizer.step()
                total += value * len(batch)

            validation_loss = _mean_squared_error(model, validation)
            if not math.isfinite(validation_loss):
                raise TrainingDivergedError(
                    f"validation loss is {validation_loss} in epoch {epoch}"
                )
            history.append(EpochLoss(epoch, total / count * loss_unit, validation_loss * loss_unit))
            if validation_loss < best_loss:
                best_loss, best_epoch = validation_loss, epoch
                best_weights = {
                    name: weight.detach().clone() for name, weight in model.state_dict().items()
                }
            elif epoch - best_epoch >= config.patience:
                break

        model.load_state_dict(best_weights)
        model.eval()
        return model, tuple(history), best_epoch

    def predict(self, windows: WindowedDataset) -> FloatArray:
        """Forecast the target from windows and persistence only."""

        fitted = self.fitted
        scaled_persistence = fitted.persistence.transform(_column(windows.persistence))
        extra = _tensor(scaled_persistence[:, 0])
        output = self._infer(windows, 1, lambda rows, at: fitted.model(rows, extra[at])[:, None])
        forecasts = windows.persistence + fitted.residual.inverse(output)[:, 0]
        if not np.all(np.isfinite(forecasts)):
            raise ValueError("the model produced a non-finite forecast")
        return np.asarray(forecasts, dtype=np.float64)

    def embed(self, windows: WindowedDataset) -> FloatArray:
        """Final LSTM hidden states, shaped ``(samples, hidden_size)``."""

        model = self.fitted.model
        return self._infer(windows, self.config.hidden_size, lambda rows, _: model.embed(rows))

    def _infer(
        self, data: WindowedDataset, width: int, step: Callable[[Tensor, slice], Tensor]
    ) -> FloatArray:
        fitted = self.fitted
        if (
            data.feature_names != fitted.feature_names
            or data.windows.shape[1] != fitted.sequence_length
        ):
            raise ValueError("windows do not match the layout the model was fitted on")
        output = np.empty((len(data), width), dtype=np.float64)
        with _fixed_threads(), torch.inference_mode():
            for start in range(0, len(data), _INFERENCE_BATCH):
                at = slice(start, start + _INFERENCE_BATCH)
                rows = _tensor(fitted.features.transform(data.windows[at]))
                output[at] = step(rows, at).numpy()
        return output


def _mean_squared_error(model: LSTMRegressor, data: tuple[Tensor, Tensor, Tensor]) -> float:
    windows, persistence, targets = data
    model.eval()
    total = 0.0
    with torch.inference_mode():
        for start in range(0, len(targets), _INFERENCE_BATCH):
            at = slice(start, start + _INFERENCE_BATCH)
            error = model(windows[at], persistence[at]) - targets[at]
            total += float(error.double().square().sum().item())
    return total / len(targets)
