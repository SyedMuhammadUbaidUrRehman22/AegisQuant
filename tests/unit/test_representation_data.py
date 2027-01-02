"""Windowed dataset construction from Stage 2-shaped rows."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pytest

from representation_learning.data import (
    DEFAULT_SEQUENCE_FEATURES,
    RETURN_FEATURE,
    build_windowed_dataset,
    dataset_sha256,
)

START = datetime(2020, 1, 1, 21, tzinfo=UTC)
FEATURES = (RETURN_FEATURE, "momentum_20d")
LAST = 39


def stamp(session: int) -> datetime:
    return START + timedelta(days=session)


def feature_rows(
    sessions: int = LAST + 1, instruments: Sequence[int] = (1, 2), *, warmup: int = 4, seed: int = 0
) -> list[dict[str, Any]]:
    """Returns start at session 1 and momentum at ``warmup``, as Stage 2 warmup would leave them."""

    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((len(instruments), sessions, len(FEATURES))) * 0.01
    return [
        {
            "instrument_id": instrument_id,
            "feature_name": name,
            "bar_end_at": stamp(session),
            "feature_as_of": stamp(session),
            "value": None if session < first else float(noise[i, session, j]),
            "missing_reason": "insufficient_history" if session < first else None,
        }
        for i, instrument_id in enumerate(instruments)
        for session in range(sessions)
        for j, (name, first) in enumerate(zip(FEATURES, (1, warmup), strict=True))
    ]


def build(
    rows: list[dict[str, Any]], last: int = LAST, length: int = 3, *, labelled: bool = True
) -> Any:
    return build_windowed_dataset(
        rows, stamp(last), feature_names=FEATURES, sequence_length=length, labelled=labelled
    )


def edit(
    rows: list[dict[str, Any]], instrument_id: int, name: str, session: int, **changes: Any
) -> None:
    for row in rows:
        if (row["instrument_id"], row["feature_name"], row["bar_end_at"]) == (
            instrument_id,
            name,
            stamp(session),
        ):
            row.update(changes)
            return
    raise AssertionError("row not found")


def test_target_persistence_and_window_match_hand_computation() -> None:
    returns = [None, 0.01, -0.02, 0.03, 0.0, 0.01, 0.02, -0.01, 0.0, 0.04, -0.03]
    rows = [
        {
            "instrument_id": 7,
            "feature_name": RETURN_FEATURE,
            "bar_end_at": stamp(session),
            "feature_as_of": stamp(session),
            "value": value,
        }
        for session, value in enumerate(returns)
    ]
    dataset = build_windowed_dataset(
        rows, stamp(10), feature_names=(RETURN_FEATURE,), sequence_length=2
    )

    # One origin has five trailing and five following returns: session 5.
    assert len(dataset) == 1
    np.testing.assert_array_equal(dataset.windows, [[[0.0], [0.01]]])
    assert dataset.origins[0] == np.datetime64("2020-01-06T21:00")
    assert dataset.label_ends[0] == np.datetime64("2020-01-11T21:00")
    # Squares: trailing 1+4+9+0+1 = 15, following 4+1+0+16+9 = 30, both times 1e-4 / 5.
    assert dataset.persistence[0] == pytest.approx(math.log(math.sqrt(252 * 15e-4 / 5)))
    assert dataset.targets[0] == pytest.approx(math.log(math.sqrt(252 * 30e-4 / 5)))


def test_pooling_order_warmup_and_label_completeness() -> None:
    dataset = build(feature_rows())

    # First complete row 4, so a 3-row window first ends at 6; the last label ends at session 39.
    origins = [np.datetime64(stamp(s).replace(tzinfo=None), "ns") for s in range(6, 35)]
    assert dataset.origins.tolist() == np.repeat(np.array(origins), 2).tolist()
    assert dataset.instrument_ids.tolist() == [1, 2] * len(origins)
    assert np.all(dataset.label_ends - dataset.origins == np.timedelta64(5, "D"))
    assert dataset.feature_names == FEATURES


def test_defaults_cover_all_stage_2_features() -> None:
    assert len(DEFAULT_SEQUENCE_FEATURES) == 5
    assert RETURN_FEATURE in DEFAULT_SEQUENCE_FEATURES


def test_input_order_does_not_matter_and_hash_is_sensitive() -> None:
    rows = feature_rows()
    dataset = build(rows)
    digest = dataset_sha256(dataset)
    assert dataset_sha256(build(rows[::-1])) == digest
    targets = dataset.targets.copy()
    targets[0] = np.nextafter(targets[0], np.inf)
    assert dataset_sha256(replace(dataset, targets=targets)) != digest
    assert dataset_sha256(replace(dataset, feature_names=("a", "b"))) != digest
    assert (
        dataset_sha256(replace(dataset, origins=dataset.origins - np.timedelta64(1, "ns")))
        != digest
    )


def test_future_changes_never_alter_earlier_samples() -> None:
    rows, cutoff = feature_rows(), 25
    original = build(rows)
    for row in rows:
        if row["bar_end_at"] > stamp(cutoff):
            row["value"] = row["value"] * -7 + 0.5
    mutated = build(rows)

    boundary = np.datetime64(stamp(cutoff).replace(tzinfo=None))
    seen, labelled = original.origins <= boundary, original.label_ends <= boundary
    np.testing.assert_array_equal(mutated.origins, original.origins)
    np.testing.assert_array_equal(mutated.windows[seen], original.windows[seen])
    np.testing.assert_array_equal(mutated.persistence[seen], original.persistence[seen])
    np.testing.assert_array_equal(mutated.targets[labelled], original.targets[labelled])
    assert np.all(mutated.targets[~labelled] != original.targets[~labelled])


def test_as_of_replay_equals_truncated_history() -> None:
    rows = feature_rows()
    truncated = [row for row in rows if row["bar_end_at"] <= stamp(25)]
    replay = build(rows, last=25)
    assert dataset_sha256(replay) == dataset_sha256(build(truncated))
    assert replay.label_ends.max() == np.datetime64(stamp(25).replace(tzinfo=None))


def test_windows_without_labels_reach_the_last_session() -> None:
    rows, today = feature_rows(), 25
    live, later = build(rows, last=today, labelled=False), build(rows)
    # The same samples that will have a label once their five sessions are over.
    known = later.take(np.flatnonzero(later.origins <= np.datetime64("2020-01-26T21:00")))
    assert live.origins.max() == np.datetime64(stamp(today).replace(tzinfo=None))
    for name in ("windows", "persistence", "instrument_ids", "origins"):
        np.testing.assert_array_equal(getattr(live, name), getattr(known, name))
    # The labels are placeholders, for every sample.
    assert not live.targets.any()
    assert np.all(live.label_ends - live.origins == np.timedelta64(1, "ns"))


def test_values_known_only_after_as_of_are_not_used() -> None:
    rows = feature_rows()
    edit(rows, 1, FEATURES[1], 20, feature_as_of=stamp(LAST + 1))
    with pytest.raises(ValueError, match="after warmup"):
        build(rows)


@pytest.mark.parametrize("name", FEATURES)
def test_interior_missing_value_raises(name: str) -> None:
    rows = feature_rows()
    edit(rows, 2, name, 20, value=None)
    with pytest.raises(ValueError, match="instrument 2 has missing feature values after warmup"):
        build(rows)


def test_return_gap_raises_even_when_returns_are_not_a_window_feature() -> None:
    rows = feature_rows()
    edit(rows, 1, RETURN_FEATURE, 20, value=None)
    with pytest.raises(ValueError, match="after warmup"):
        build_windowed_dataset(rows, stamp(LAST), feature_names=FEATURES[1:], sequence_length=3)


def test_session_missing_for_one_instrument_raises() -> None:
    rows = [
        row for row in feature_rows() if (row["instrument_id"], row["bar_end_at"]) != (2, stamp(20))
    ]
    with pytest.raises(ValueError, match="instrument 2 has no row for session"):
        build(rows)


def test_leading_missing_input_is_not_treated_as_warmup() -> None:
    rows = feature_rows()
    edit(rows, 1, FEATURES[1], 2, missing_reason="missing_input")
    with pytest.raises(ValueError, match="non-warmup missing value"):
        build(rows)


def test_late_listing_contributes_only_its_own_history() -> None:
    late = [row for row in feature_rows() if row["instrument_id"] == 1]
    for row in feature_rows(instruments=(2,), sessions=20):
        moved = row["bar_end_at"] + timedelta(days=20)
        late.append({**row, "bar_end_at": moved, "feature_as_of": moved})
    dataset = build(late)
    assert dataset.origins[dataset.instrument_ids == 2].min() == np.datetime64("2020-01-27T21:00")
    # Before it has one labelled sample the new instrument is absent rather than fatal.
    assert set(build(late, last=25).instrument_ids.tolist()) == {1}


def test_zero_rms_raises_but_isolated_zero_returns_do_not() -> None:
    rows = feature_rows()
    for session in range(20, 24):
        edit(rows, 1, RETURN_FEATURE, session, value=0.0)
    assert np.all(np.isfinite(build(rows).targets))
    edit(rows, 1, RETURN_FEATURE, 24, value=0.0)
    with pytest.raises(ValueError, match="instrument 1 has 5 consecutive zero returns"):
        build(rows)


def test_invalid_inputs_raise() -> None:
    rows = feature_rows()
    with pytest.raises(ValueError, match="duplicate feature rows"):
        build([*rows, rows[0]])
    with pytest.raises(ValueError, match="timezone-aware"):
        build_windowed_dataset(rows, datetime(2020, 2, 1), feature_names=FEATURES)
    with pytest.raises(ValueError, match="nonempty and unique"):
        build_windowed_dataset(rows, stamp(LAST), feature_names=(FEATURES[0], FEATURES[0]))
    with pytest.raises(ValueError, match="sequence_length"):
        build(rows, length=0)
    with pytest.raises(ValueError, match="features absent for instrument 1"):
        build([row for row in rows if row["feature_name"] == RETURN_FEATURE])
    with pytest.raises(ValueError, match="enough history"):
        build(rows, last=8)
    with pytest.raises(ValueError, match="no feature rows"):
        build(rows, last=-1)
    edit(rows, 1, FEATURES[1], 20, value=math.inf)
    with pytest.raises(ValueError, match="infinite"):
        build(rows)
