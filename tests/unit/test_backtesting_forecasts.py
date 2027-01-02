"""The approval of a forecast model by what the earlier models forecast at the time."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

pytest.importorskip("torch")

from backtesting.harness.forecasts import judge_earlier_models
from config.settings import RepresentationLearningSettings
from representation_learning.artifacts import utc_datetimes
from representation_learning.contracts import FloatArray, WindowedDataset
from tests.unit.test_representation_harness import panel

# The first test year has the sessions 60 to 109, the second one 110 to 159, and so on.
SETTINGS = RepresentationLearningSettings.model_construct(
    initial_training_sessions=40, validation_sessions=20, test_sessions=50
)
FIRST, YEAR = 60, 50
# Ridge has a mean squared error of about 0.09 on these samples, persistence of about 1.3.
DATASET = panel(sessions=220)
SESSION = (DATASET.origins - DATASET.origins[0]) // np.timedelta64(1, "D")


def _judge(errors: FloatArray, trained_at: int) -> Any:
    """The verdict at the close of a session, if the models were wrong by ``errors``."""

    known = DATASET.take(np.flatnonzero(SESSION + 5 <= trained_at))
    made = np.flatnonzero((SESSION >= FIRST) & (SESSION <= trained_at))
    rows = [
        {"instrument_id": instrument_id, "bar_end_at": time, "forecast": forecast}
        for instrument_id, time, forecast in zip(
            DATASET.instrument_ids[made].tolist(),
            utc_datetimes(DATASET.origins[made]),
            (DATASET.targets + errors)[made].tolist(),
            strict=True,
        )
    ]
    return judge_earlier_models(known, rows, SETTINGS)


def _by_year(*errors: float) -> FloatArray:
    year = np.clip((SESSION - FIRST) // YEAR, 0, len(errors) - 1)
    return np.array(errors, dtype=np.float64)[year]


@pytest.mark.parametrize(
    ("errors", "approved"),
    [
        # Good, then bad: hindsight would not have used the forecasts of the second year.
        ((0.0, 3.0, 0.0), (True, False, False)),
        # Not good enough, then perfect: hindsight would have used all of them.
        ((0.35, 0.0, 0.0), (False, True, True)),
    ],
)
def test_a_model_is_approved_by_the_years_before_it(
    errors: tuple[float, ...], approved: tuple[bool, ...]
) -> None:
    assert _judge(_by_year(*errors), FIRST - 1) is None  # There is no model yet.
    reports = [_judge(_by_year(*errors), FIRST + year * YEAR - 1) for year in (1, 2, 3)]
    assert tuple(item.promotions[0].promoted for item in reports) == approved
    assert [len(item.folds) for item in reports] == [1, 2, 3]


def test_only_forecasts_whose_five_sessions_are_over_count() -> None:
    """Models 0 and 1 have worked until session 159. Labels up to session 154 are known."""

    errors = np.where(SESSION < 155, 0.1, 100.0)
    report = _judge(errors, 159)
    assert [fold.test_samples for fold in report.folds] == [50 * 3, 45 * 3]
    assert report.promotions[0].promoted
    own = report.result("lstm")
    assert [item.mse for item in own.folds] == pytest.approx([0.01, 0.01])
    assert own.pooled.mse == pytest.approx(0.01)
    # One more session, and the first bad forecast is known.
    assert _judge(errors, 160).result("lstm").folds[1].mse == pytest.approx(
        (45 * 0.01 + 100.0**2) / 46
    )


def test_the_baselines_are_those_of_stage_4() -> None:
    """Persistence as it was known, and ridge fitted again on the samples of each year's model."""

    report = _judge(_by_year(0.1), 159)
    for number, (first, last) in enumerate(((60, 109), (110, 154))):
        test = (SESSION >= first) & (SESSION <= last)
        naive = np.mean((DATASET.persistence[test] - DATASET.targets[test]) ** 2)
        assert report.result("persistence").folds[number].mse == pytest.approx(naive)
        assert report.folds[number].train_samples == (first - 20 - 5) * 3
        assert report.folds[number].validation_samples == (20 - 5) * 3
    assert 0.06 < report.result("ridge").pooled.mse < 0.13


def test_a_missing_forecast_is_an_error() -> None:
    known = DATASET.take(np.flatnonzero(SESSION + 5 <= 109))
    with pytest.raises(KeyError):
        judge_earlier_models(known, _rows_without_one(known), SETTINGS)


def _rows_without_one(known: WindowedDataset) -> list[dict[str, Any]]:
    return [
        {"instrument_id": instrument_id, "bar_end_at": time, "forecast": 0.0}
        for instrument_id, time in zip(
            known.instrument_ids.tolist(), utc_datetimes(known.origins), strict=True
        )
    ][:-1]
