"""Dollar risk and the check of a risk-reducing sale, with numbers worked out by hand."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from config import load_settings
from monte_carlo.calibration import ReturnPanel
from monte_carlo.contracts import FloatArray
from risk_engine.account import Exposure
from risk_engine.exposure import check_reduction, dollar_exposure
from risk_engine.metrics import portfolio_returns, rescaled_returns, scaled_historical_measure

START = datetime(2026, 1, 5, 21, tzinfo=UTC)
SETTINGS = load_settings("dev", environ={}).risk_engine
STOCK, BOND = 7, 3
PRICES = {STOCK: 100.0, BOND: 50.0}


def _panel(simple_returns: FloatArray, instrument_ids: tuple[int, ...]) -> ReturnPanel:
    sessions = tuple(START + timedelta(days=day) for day in range(len(simple_returns)))
    return ReturnPanel(instrument_ids, sessions, np.log1p(simple_returns), sessions[-1])


def _opposite() -> ReturnPanel:
    """The stock moves by 2% every day, up and down in turn, and the bond by 1% against it."""

    moves = np.tile([1.0, -1.0], 200)
    return _panel(np.column_stack([0.02 * moves, -0.01 * moves]), (STOCK, BOND))


def _measured(positions: Mapping[int, float]) -> Exposure:
    return dollar_exposure(positions, _opposite(), SETTINGS)


def _fail(findings: object) -> list[str]:
    assert isinstance(findings, tuple)
    return [finding.reason for finding in findings if not finding.passed]


def test_the_risk_of_a_hedge_is_subtracted_in_dollars() -> None:
    """2% of $10,000 is $200, less 1% of $5,000 in bonds, is $150 on every losing day."""

    exposure = _measured({STOCK: 10_000.0, BOND: 5_000.0})
    assert exposure.gross == 15_000
    assert exposure.var == pytest.approx(150) and exposure.cvar == pytest.approx(150)
    assert _measured({STOCK: 10_000.0}).var == pytest.approx(200)


def test_nothing_held_is_no_risk_and_an_unknown_instrument_is_refused() -> None:
    assert _measured({}) == _measured({STOCK: 0.0}) == Exposure(0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match=r"no returns to measure the risk of instruments \[9\]"):
        _measured({STOCK: 100.0, 9: 1.0})
    for value in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite dollars and not negative"):
            _measured({STOCK: value})


def test_selling_the_stock_passes_and_selling_its_hedge_does_not() -> None:
    """100 stocks are $10,000 and 100 bonds $5,000, so the risk is $150, or $200 without bonds."""

    held = {STOCK: 100, BOND: 100}

    def check(item: int, quantity: int) -> list[str]:
        return _fail(
            check_reduction(
                item, quantity, positions=held, open_sales={}, prices=PRICES, measure=_measured
            )
        )

    assert check(STOCK, 75) == []
    assert check(BOND, 100) == [
        f"the one-day {name} would rise from $150.00 to $200.00 if 100 shares of instrument 3 "
        "are sold"
        for name in ("VaR", "CVaR")
    ]


def test_an_open_sale_of_the_stock_can_make_another_one_dangerous() -> None:
    """The bonds lose $50 a day. With 25 stocks left, which lose as much, the risk is zero, and
    selling those too raises it to $50."""

    findings = check_reduction(
        STOCK,
        25,
        positions={STOCK: 100, BOND: 100},
        open_sales={STOCK: 75},
        prices=PRICES,
        measure=_measured,
    )
    assert _fail(findings) == [
        f"the one-day {name} would rise from $0.00 to $50.00 if 25 shares of instrument 7 are "
        "sold after the open sales sold 75 of instrument 7"
        for name in ("VaR", "CVaR")
    ]


def test_shares_that_open_sales_offer_cannot_be_sold_again() -> None:
    def check(quantity: int, open_sales: Mapping[int, int]) -> list[str]:
        return _fail(
            check_reduction(
                STOCK,
                quantity,
                positions={STOCK: 100},
                open_sales=open_sales,
                prices=PRICES,
                measure=_measured,
            )
        )

    assert check(60, {STOCK: 40}) == []
    assert check(61, {STOCK: 40}) == [
        "61 shares of instrument 7 are to be sold, 100 are held and open sales already offer 40 "
        "of these"
    ]
    assert check(1, {BOND: 5}) == [
        "open sales already offer 5 shares of instrument 3, but only 0 are held"
    ]


@pytest.mark.parametrize(
    ("bump", "text"),
    [
        (lambda stock, bond: stock == 50 and bond == 100, "if 50 shares of instrument 7"),
        (lambda stock, bond: stock < 100 and bond == 50, "after the open sales sold 50 of"),
    ],
)
def test_a_risk_that_is_highest_when_half_is_filled_is_found(
    bump: Callable[[float, float], bool], text: str
) -> None:
    """At both ends of every order the risk is lower. Only in between is it higher."""

    def measure(dollars: Mapping[int, float]) -> Exposure:
        stock, bond = dollars.get(STOCK, 0.0) / 100, dollars.get(BOND, 0.0) / 50
        risk = stock + bond + (500 if bump(stock, bond) else 0)
        return Exposure(sum(dollars.values()), risk, risk)

    findings = check_reduction(
        STOCK,
        100,
        positions={STOCK: 100, BOND: 100},
        open_sales={BOND: 100},
        prices=PRICES,
        measure=measure,
    )
    failed = _fail(findings)
    assert len(failed) == 2 and all(text in reason for reason in failed)


def test_only_rounding_is_tolerated() -> None:
    def check(rise: float) -> list[str]:
        def measure(dollars: Mapping[int, float]) -> Exposure:
            risk = 1e6 if dollars[STOCK] == 10_000 else 1e6 * (1 + rise)
            return Exposure(dollars[STOCK], risk, risk)

        return _fail(
            check_reduction(
                STOCK, 1, positions={STOCK: 100}, open_sales={}, prices=PRICES, measure=measure
            )
        )

    assert check(5e-10) == []
    assert len(check(2e-9)) == 2


def test_more_open_sales_than_can_be_checked_are_refused() -> None:
    items = range(1, 7)
    findings = check_reduction(
        6,
        1,
        positions=dict.fromkeys(items, 10),
        open_sales=dict.fromkeys(items, 1),
        prices=dict.fromkeys(items, 10.0),
        measure=lambda _: pytest.fail("a part of the combinations was measured"),
    )
    (reason,) = _fail(findings)
    assert reason.startswith("sales are open in 6 instruments")


def test_a_position_without_a_price_or_a_sale_of_nothing_raises() -> None:
    held = {STOCK: 10, BOND: 10}
    with pytest.raises(ValueError, match=r"no price for the held instruments \[3\]"):
        check_reduction(
            STOCK, 1, positions=held, open_sales={}, prices={STOCK: 1.0}, measure=_measured
        )
    for quantity in (0, -5):
        with pytest.raises(ValueError, match="positive number of whole shares"):
            check_reduction(
                STOCK, quantity, positions=held, open_sales={}, prices=PRICES, measure=_measured
            )


def test_a_passed_sale_never_raises_the_risk_for_random_holdings() -> None:
    """Checked at every single share, not only at the parts that the rule looks at. With returns
    that move by constant amounts VaR has at most one bend, which quarters cannot skip."""

    random = np.random.default_rng(8)
    passed = 0
    for _ in range(60):
        stock, bond, quantity = (int(count) for count in random.integers(1, 40, 3))
        quantity = min(quantity, stock)
        findings = check_reduction(
            STOCK,
            quantity,
            positions={STOCK: stock, BOND: bond},
            open_sales={},
            prices=PRICES,
            measure=_measured,
        )
        if _fail(findings):
            continue
        passed += 1
        dollars = {STOCK: 100.0 * stock, BOND: 50.0 * bond}
        before = _measured(dollars).var
        for sold in range(1, quantity + 1):
            after = _measured(dollars | {STOCK: 100.0 * (stock - sold)}).var
            assert after <= before * (1 + 1e-9)
    assert 0 < passed < 60


def test_risk_can_still_be_reduced_right_after_a_crash() -> None:
    """A calm year of 0.5% a day and then two days of -15%, for two stocks alike.

    A calm loss was 0.5% when 0.5% was expected. After the crash, the expected variance is
    0.94² of 0.5% squared plus 0.06 · 1.94 of 15% squared, a volatility of 5.1%. So the first -15%
    counts as 15% / 0.5% · 5.1%, about 154%. The tail of 192 returns at 99% is that one loss.
    """

    moves = np.append(np.tile([0.005, -0.005], 125), [-0.15, -0.15])
    crashed = _panel(np.column_stack([moves, moves]), (STOCK, BOND))

    def measure(dollars: Mapping[int, float]) -> Exposure:
        return dollar_exposure(dollars, crashed, SETTINGS)

    dollars = {STOCK: 10_000.0, BOND: 5_000.0}
    past = portfolio_returns(np.array([2 / 3, 1 / 3]), crashed.values)
    scaled = rescaled_returns(past, decay=0.94, start_sessions=60)
    assert scaled.min() == pytest.approx(-30 * np.sqrt(0.94**2 * 0.005**2 + 0.1164 * 0.15**2))
    with pytest.raises(ValueError, match="between -1 and 1"):
        scaled_historical_measure(past, 0.99, decay=0.94, start_sessions=60)
    assert measure(dollars) == Exposure(15_000.0, 15_000.0, 15_000.0)

    findings = check_reduction(
        STOCK,
        40,
        positions={STOCK: 100, BOND: 100},
        open_sales={BOND: 50},
        prices=PRICES,
        measure=measure,
    )
    assert _fail(findings) == []
