"""Turn target weights into whole-share orders, given what the account really holds.

The target of an instrument is ``(1 - cash_buffer) * weight * account value / price``, rounded down
to whole shares. Rounding down and the buffer leave cash, never a debt. The sizes are worked out
with exact fractions, because a rounding error could cost or add a share.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import datetime
from fractions import Fraction

from config.settings import ExecutionEngineSettings
from execution_engine.contracts import AccountValue, Liquidity, Order, to_money, utc_text
from execution_engine.scheduling.schedules import choose_algorithm

# Weights of a solved portfolio sum to one only up to this.
_SUM_TOLERANCE = 1e-9


def rebalance_orders(
    weights: Mapping[int, float],
    account: AccountValue,
    liquidity: Mapping[int, Liquidity],
    settings: ExecutionEngineSettings,
    *,
    portfolio_key: str,
    decided_at: datetime,
) -> tuple[Order, ...]:
    """The orders that lead from the account to ``weights``, sales first.

    Instruments whose position is already right have none. An instrument that is held but has no
    weight is sold completely. At the decision prices, in steps of ``PRICE_STEP``, the purchases
    never cost more than the account's cash and the sales together.
    """

    held = account.books.positions
    _require_usable(weights, account, liquidity, decided_at)
    targets = _target_shares(weights, account, liquidity, settings.cash_buffer)
    changes = {
        item: targets.get(item, 0) - held.get(item, 0) for item in targets.keys() | held.keys()
    }
    # False sorts before True, so sales come first.
    ordered = sorted((change > 0, item, change) for item, change in changes.items() if change)
    return tuple(
        Order(
            instrument_id=item,
            side="buy" if is_purchase else "sell",
            quantity=abs(change),
            purpose="rebalance",
            algorithm=choose_algorithm(settings.algorithm, liquidity[item]),
            decided_at=decided_at,
            decision_price=liquidity[item].price,
            source_key=portfolio_key,
        )
        for is_purchase, item, change in ordered
    )


def _require_usable(
    weights: Mapping[int, float],
    account: AccountValue,
    liquidity: Mapping[int, Liquidity],
    decided_at: datetime,
) -> None:
    if not all(0 <= weight <= 1 for weight in weights.values()):
        raise ValueError("every weight must be between 0 and 1")
    if math.fsum(weights.values()) > 1 + _SUM_TOLERANCE:
        raise ValueError("the weights sum to more than one, which would need borrowed cash")
    if account.session != decided_at:
        raise ValueError(
            f"the account was last valued at {utc_text(account.session)}, but the orders are "
            f"decided at {utc_text(decided_at)}; run `python -m execution_engine settle` first"
        )
    wanted = {item for item, weight in weights.items() if weight > 0}
    unknown = sorted((wanted | account.books.positions.keys()) - liquidity.keys())
    if unknown:
        raise ValueError(f"no price is known for the instruments {unknown}")


def _target_shares(
    weights: Mapping[int, float],
    account: AccountValue,
    liquidity: Mapping[int, Liquidity],
    cash_buffer: float,
) -> dict[int, int]:
    """Whole shares to hold of each instrument with a weight.

    Prices are rounded as in the account's value, so both sides of the division agree. A number is
    read as it is printed: 0.3 means three tenths, not the float just below it.
    """

    shares = {item: Fraction(str(float(weight))) for item, weight in weights.items() if weight > 0}
    # Rounding can bring the sum just above one. That excess must not be spent.
    total = max(Fraction(1), sum(shares.values(), Fraction(0)))
    invested = (1 - Fraction(str(cash_buffer))) * Fraction(account.value) / total
    return {
        item: math.floor(share * invested / Fraction(to_money(liquidity[item].price)))
        for item, share in shares.items()
    }
