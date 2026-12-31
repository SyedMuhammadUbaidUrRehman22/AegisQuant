"""What the risk engine needs to know about the real account, without knowing how orders work.

``execution_engine`` keeps the account. It imports this package, so this package must not import it.
Commands therefore hand over a function that reads the account.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise

import numpy as np

from data_pipeline.schema.hashing import sha256_bytes
from monte_carlo.contracts import FloatArray

# The one simulated account. Its kill switch events are stored under this key instead of the key of
# a strategy, because every strategy trades in the same account.
ACCOUNT_KEY = sha256_bytes(b"aegisquant simulated account 1")


@dataclass(frozen=True)
class Exposure:
    """What is at risk at one close, in dollars: all positions, and their one-day VaR and CVaR."""

    gross: float
    var: float
    cvar: float

    def __post_init__(self) -> None:
        # Every comparison with NaN is false, so a rise of the risk could go unnoticed.
        if not all(map(math.isfinite, (self.gross, self.var, self.cvar))) or self.gross < 0:
            raise ValueError("an exposure must be finite and its gross value not negative")


@dataclass(frozen=True, eq=False)
class AccountHistory:
    """The account at every close since it was opened, oldest first, without a gap.

    ``values`` are dollars after all costs, cash included. ``positions`` are the dollars held in
    each instrument at the last close, and ``cash`` is the rest of the last value.
    """

    sessions: tuple[datetime, ...]
    values: FloatArray
    positions: Mapping[int, float]
    cash: float

    def __post_init__(self) -> None:
        if not self.sessions or self.values.shape != (len(self.sessions),):
            raise ValueError("an account history needs one value for each session")
        if any(session.utcoffset() is None for session in self.sessions):
            raise ValueError("sessions must be timezone-aware")
        if any(later <= earlier for earlier, later in pairwise(self.sessions)):
            raise ValueError("sessions must be in order and unique")
        if not (np.all(np.isfinite(self.values)) and np.all(self.values > 0)):
            raise ValueError("the account must always be worth something")
        held = tuple(self.positions.values())
        if not all(0 < value < math.inf for value in held) or not 0 <= self.cash < math.inf:
            raise ValueError("positions must be positive and cash must not be negative")
        if abs(math.fsum((*held, self.cash)) - float(self.values[-1])) > 0.01:
            raise ValueError("positions and cash must add up to the last value, to the cent")

    @property
    def data_hash(self) -> str:
        """Hash of every close and value, which the drawdown follows from."""

        rows = (
            f"{session.timestamp():.0f}:{float(value).hex()}"
            for session, value in zip(self.sessions, self.values, strict=True)
        )
        return sha256_bytes("\n".join(rows).encode())

    def weights(self, instrument_ids: tuple[int, ...]) -> FloatArray | None:
        """The share of each instrument in the whole account, None if nothing is held.

        With cash the shares sum to less than one. Raises for a position outside of
        ``instrument_ids``, because its risk would go unseen.
        """

        unknown = sorted(self.positions.keys() - set(instrument_ids))
        if unknown:
            raise ValueError(f"the account holds instruments that the strategy does not: {unknown}")
        if not self.positions:
            return None
        held = np.array([self.positions.get(item, 0.0) for item in instrument_ids])
        return np.asarray(held / float(self.values[-1]), dtype=np.float64)


# The account as it was known at a close, or None before it was opened.
ReadAccount = Callable[[datetime], AccountHistory | None]
