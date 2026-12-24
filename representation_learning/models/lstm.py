"""A small LSTM regressor for the scaled residual over persistence (requires the ``ml`` extra)."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class LSTMRegressor(nn.Module):
    """Map a scaled window and the scaled persistence value to one scaled residual.

    Volatility is persistent, so forecasting the residual leaves the network only the correction to
    learn: a zero output already equals persistence plus the mean training residual. Persistence
    also enters the linear head, because mean reversion is a correction that depends on its level.
    """

    def __init__(self, n_features: int, hidden_size: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            n_features,
            hidden_size,
            num_layers,
            batch_first=True,
            # nn.LSTM applies dropout only between layers and warns when there is just one.
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size + 1, 1)

    def embed(self, windows: Tensor) -> Tensor:
        """Final hidden state of the last layer, shaped ``(batch, hidden_size)``."""

        _, (hidden, _) = self.lstm(windows)
        embedding: Tensor = hidden[-1]
        return embedding

    def forward(self, windows: Tensor, persistence: Tensor) -> Tensor:
        """Scaled residual forecasts, shaped ``(batch,)``."""

        inputs = torch.cat((self.dropout(self.embed(windows)), persistence.unsqueeze(1)), dim=1)
        output: Tensor = self.head(inputs).squeeze(1)
        return output
