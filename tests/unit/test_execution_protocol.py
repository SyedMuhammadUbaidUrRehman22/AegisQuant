"""Stage 8 evaluation protocol: its dates, settings and numbers cannot move unnoticed."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from config import load_settings
from data_pipeline.ingestion.calendars import SessionCalendar
from execution_engine.evaluation import protocol
from portfolio_optimization.evaluation import protocol as stage_6
from risk_engine.evaluation import protocol as stage_7


def test_shipped_defaults_are_the_evaluated_settings() -> None:
    """The results will describe the shipped defaults, so a changed default must be noticed."""

    for environment in ("dev", "prod"):
        settings = load_settings(environment, environ={})
        assert settings.execution_engine == protocol.EXECUTION
        assert settings.risk_engine == protocol.RISK


def test_the_limits_are_those_of_stage_7() -> None:
    assert protocol.RISK == stage_7.LIMITS
    assert protocol.RISK.recovery_max_var == 0.0125


def test_dates_and_data_are_those_of_the_earlier_stages() -> None:
    calendar = SessionCalendar(stage_6.CALENDAR_CODE)
    decisions = stage_6.locked_rebalance_dates(calendar)
    early = stage_7.financial_crisis_decisions(stage_6.protocol_sessions(calendar))
    first, last = date(2013, 1, 3), date(2026, 10, 14)
    assert (len(decisions), decisions[0], decisions[-1]) == (166, first, last)
    assert (len(early), early[0]) == (17, date(2008, 1, 3))
    assert protocol.DATA_HASH_PREFIX == "2fd4aa194cb7"
    assert protocol.RECOVERY_AFTER_SESSIONS == 63
    assert protocol.CRISES == {
        "financial_crisis": (date(2008, 1, 3), date(2009, 6, 30)),
        "covid": (date(2020, 2, 19), date(2020, 4, 30)),
        "rate_hikes": (date(2022, 1, 3), date(2022, 12, 30)),
    }


def test_the_numbers_are_those_that_the_protocol_names() -> None:
    assert protocol.TESTED_STRATEGY == "ewma"
    assert protocol.EXECUTION.starting_cash == Decimal(1_000_000)
    assert protocol.HIGHEST_COST == 0.0005
    assert protocol.PUBLISHED_TEMPORARY == 0.142
    assert protocol.PUBLISHED_EXPONENT == 0.6
    assert protocol.PUBLISHED_PERMANENT == 0.314
    assert protocol.LARGER_ACCOUNTS == (Decimal(10_000_000), Decimal(100_000_000))
    assert protocol.ALGORITHMS == ("vwap", "twap", "almgren_chriss")
    assert protocol.RUNS == ("no switch", "hold", "liquidate")
    assert protocol.LARGEST_ORDERS == 10
