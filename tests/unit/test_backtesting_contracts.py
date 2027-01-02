"""The Stage 9 contract: complete records, where two runs differ first, and the settings hash."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import pytest

from backtesting.contracts import (
    STEPS,
    StepRecord,
    first_difference,
    require_complete,
    settings_hash,
)
from config import load_settings
from config.settings import Settings

FIRST = datetime(2020, 2, 6, 21, tzinfo=UTC)
SECOND = datetime(2020, 3, 9, 20, tzinfo=UTC)
RUN = tuple(StepRecord(day, step, "done", "a" * 64) for day in (FIRST, SECOND) for step in STEPS)


def _changed(position: int, **changes: Any) -> tuple[StepRecord, ...]:
    return (*RUN[:position], replace(RUN[position], **changes), *RUN[position + 1 :])


def test_the_steps_follow_the_day() -> None:
    """The account is settled before a portfolio is made, because that starts from what is held."""

    assert STEPS == (
        "prices",
        "features",
        "regimes",
        "account",
        "forecasts",
        "scenarios",
        "portfolio",
        "risk_check",
        "orders",
    )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"as_of": datetime(2020, 3, 9, 20)}, "timezone-aware"),
        ({"step": "settle"}, "unknown step or outcome: 'settle'"),
        ({"outcome": "failed"}, "unknown step or outcome: 'orders', 'failed'"),
        ({"digest": "A" * 64}, "lowercase SHA-256"),
        ({"digest": ""}, "lowercase SHA-256"),
        ({"outcome": "blocked"}, "a reason is needed"),
        ({"reason": "all went well"}, "a reason is needed"),
        ({"outcome": "blocked", "reason": " "}, "must not be empty"),
    ],
)
def test_a_record_refuses_what_it_cannot_mean(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        replace(RUN[-1], **changes)


def test_a_complete_run_has_every_step_of_every_date() -> None:
    require_complete(RUN, (FIRST, SECOND))
    require_complete((), ())


@pytest.mark.parametrize(
    ("records", "message"),
    [
        (RUN[:-1], "no record of orders for 2020-03-09"),
        (RUN[:9], "no record of prices for 2020-03-09"),
        ((*RUN[:4], *RUN[5:]), "no record of forecasts for 2020-02-06"),
        ((RUN[1], RUN[0], *RUN[2:]), "no record of prices for 2020-02-06"),
        ((RUN[0], *RUN), "no record of features for 2020-02-06"),
        ((*RUN, RUN[-1]), "1 records too many"),
        ((), "no record of prices for 2020-02-06"),
    ],
)
def test_a_gap_a_repetition_or_a_wrong_order_is_refused(
    records: tuple[StepRecord, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        require_complete(records, (FIRST, SECOND))


def test_the_first_difference_is_where_a_leak_comes_in() -> None:
    assert first_difference(RUN, RUN) is None
    assert first_difference(RUN, _changed(10, digest="b" * 64)) == (SECOND, "features")
    blocked = _changed(8, outcome="blocked", reason="trading is halted")
    assert first_difference(RUN, blocked) == (FIRST, "orders")
    # A later one is only what followed from the first.
    both = (*blocked[:10], *_changed(10, digest="b" * 64)[10:])
    assert first_difference(RUN, both) == (FIRST, "orders")


def test_only_runs_over_the_same_dates_are_compared() -> None:
    with pytest.raises(ValueError):
        first_difference(RUN, RUN[:-1])
    with pytest.raises(ValueError, match="the same dates"):
        first_difference(RUN[:9], RUN[9:])


@pytest.mark.parametrize(
    ("section", "changes"),
    [
        ("regime_detection", {"seed": 1}),
        ("representation_learning", {"sequence_length": 21}),
        ("monte_carlo", {"n_paths": 20_000}),
        ("portfolio_optimization", {"risk_aversion": 4.0}),
        ("risk_engine", {"max_drawdown": 0.2}),
        ("execution_engine", {"half_spread": 0.0003}),
        ("backtesting", {"recovery_after_sessions": 21}),
    ],
)
def test_a_setting_that_can_change_a_result_changes_the_hash(
    section: str, changes: dict[str, object]
) -> None:
    settings = load_settings("dev", environ={})
    assert settings_hash(_with(settings, section, changes)) != settings_hash(settings)


def test_places_and_connections_do_not_change_the_hash() -> None:
    settings = load_settings("dev", environ={})
    moved = settings
    for section, changes in (
        ("app", {"port": 9000}),
        ("database", {"host": "elsewhere", "password": "secret"}),
        ("data_pipeline", {"raw_data_dir": "elsewhere"}),
        ("representation_learning", {"checkpoint_dir": "data/elsewhere"}),
        ("monte_carlo", {"output_dir": "data/elsewhere"}),
        ("backtesting", {"database_name": "elsewhere"}),
    ):
        moved = _with(moved, section, changes)
        assert moved != settings
        assert settings_hash(moved) == settings_hash(settings)


def _with(settings: Settings, section: str, changes: dict[str, object]) -> Settings:
    payload = settings.model_dump()
    payload[section] |= changes
    return Settings.model_validate(payload)
