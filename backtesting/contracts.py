"""Shared Stage 9 contract: the steps of a walk-forward run, what is recorded, and what a leak is.

Run. The decision dates are worked through in order. On each, nine steps do what a person with the
commands of Stages 1 to 8 would do after the close. Between two dates the account is settled after
every close, as on any other day.

Timing. Whatever a step uses was known at the close of its date. A model is trained on earlier
sessions only, and approved by results that were known when it was trained. Orders trade from the
next session on.

Records. Every step leaves one ``StepRecord`` for every date, also when it was not allowed to do
anything. An interrupted run goes on after its last record.

Leak. A step leaks if what it stored for a date depends on something that was only known later. Two
runs with the same prices up to a date must therefore have the same records up to that date,
whatever follows. The first record that differs shows where a leak comes in.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, get_args

from config.settings import Settings
from execution_engine.contracts import content_key, require_key

# In the order of a date:
# - ``prices``, ``features`` and ``regimes`` of the sessions since the date before.
# - ``account``: the same sessions settled, with fills, dividends, values and the trading state, and
#   what the rule did that stands in for a person after a trip of the kill switch.
# - ``forecasts`` of volatility, ``scenarios`` and the ``portfolio``: its target weights.
# - ``risk_check``: the decision of the risk engine on these weights.
# - ``orders``: what was sent to the simulated broker.
Step = Literal[
    "prices",
    "features",
    "regimes",
    "account",
    "forecasts",
    "scenarios",
    "portfolio",
    "risk_check",
    "orders",
]
# - ``done``: the step worked as intended, whatever it found. A veto is also a result.
# - ``fallback``: it worked without something that it normally uses, such as an approved forecast.
# - ``blocked``: a rule did not allow it, such as an order while trading is halted.
Outcome = Literal["done", "fallback", "blocked"]

STEPS: tuple[Step, ...] = get_args(Step)

# Settings that cannot change a result: connections, places, and the data source. What the source
# delivered has a hash of its own.
_WITHOUT_EFFECT: Mapping[str, bool | set[str]] = {
    "app": True,
    "database": True,
    "data_pipeline": True,
    "representation_learning": {"checkpoint_dir"},
    "monte_carlo": {"output_dir"},
    "backtesting": {"database_name"},
}


@dataclass(frozen=True)
class StepRecord:
    """What one step did for the decision date ``as_of``.

    ``digest`` is the SHA-256 of every value that the step stored since the date before. Row numbers
    and the time of storage are left out, because they differ between runs that did the same.
    ``reason`` says why the outcome is not ``done``.
    """

    as_of: datetime
    step: Step
    outcome: Outcome
    digest: str
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.as_of.utcoffset() is None:
            raise ValueError("as_of must be timezone-aware")
        if self.step not in STEPS or self.outcome not in get_args(Outcome):
            raise ValueError(f"unknown step or outcome: {self.step!r}, {self.outcome!r}")
        require_key("digest", self.digest)
        if (self.outcome == "done") != (self.reason is None):
            raise ValueError("a reason is needed exactly when the outcome is not done")
        if self.reason is not None and not self.reason.strip():
            raise ValueError("a reason must not be empty")


def require_complete(records: Sequence[StepRecord], dates: Sequence[datetime]) -> None:
    """Raise ``ValueError`` unless every step has one record for every date, in this order."""

    expected = [(day, step) for day in dates for step in STEPS]
    found = [(record.as_of, record.step) for record in records]
    for position, (day, step) in enumerate(expected):
        if found[position : position + 1] != [(day, step)]:
            raise ValueError(f"the run has no record of {step} for {day.isoformat()} in its place")
    if len(found) > len(expected):
        raise ValueError(f"the run has {len(found) - len(expected)} records too many")


def first_difference(
    one: Sequence[StepRecord], other: Sequence[StepRecord]
) -> tuple[datetime, Step] | None:
    """The date and step of the first record that differs, None if the runs did the same.

    Both must be complete for the same dates.
    """

    for left, right in zip(one, other, strict=True):
        if (left.as_of, left.step) != (right.as_of, right.step):
            raise ValueError("only runs over the same dates can be compared")
        if left != right:
            return left.as_of, left.step
    return None


def settings_hash(settings: Settings) -> str:
    """SHA-256 of every setting that can change a result, so a report can name what it used."""

    return content_key(settings.model_dump(mode="json", exclude=_WITHOUT_EFFECT))
