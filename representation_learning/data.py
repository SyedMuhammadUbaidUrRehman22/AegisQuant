"""Build pooled, windowed Stage 4 samples from persisted Stage 2 rows (no database access).

Every sample is local in time: its window and persistence value use sessions up to its origin, and
its target uses exactly the next ``TARGET_HORIZON_SESSIONS`` sessions. Nothing is filled or scaled.

``rolling_correlation_spy_60d`` is 1 up to rounding for SPY itself. It is kept so that the pooled
panel has one layout, where the column still varies across instruments; in a SPY-only dataset it is
constant, so a forecaster that standardizes must tolerate a zero-variance column.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from feature_engineering.registry import DEFAULT_FEATURES
from representation_learning.contracts import (
    TARGET_HORIZON_SESSIONS,
    TARGET_NAME,
    FloatArray,
    TimeArray,
    WindowedDataset,
)

RETURN_FEATURE = "adjusted_log_return_1d"
DEFAULT_SEQUENCE_FEATURES: tuple[str, ...] = tuple(item.name for item in DEFAULT_FEATURES)
DEFAULT_SEQUENCE_LENGTH = 20
SESSIONS_PER_YEAR = 252
_WARMUP_REASON = "insufficient_history"
_HASH_SCHEMA = "windowed-dataset-v1"


def _wide_frame(
    rows: Sequence[Mapping[str, Any]], as_of: datetime, names: tuple[str, ...]
) -> pd.DataFrame:
    """One row per (instrument, session) with a column per feature; validates the inputs."""

    if as_of.utcoffset() is None:
        raise ValueError("as_of must be timezone-aware")
    records = []
    for row in rows:
        if row["feature_name"] not in names:
            continue
        if row["bar_end_at"].utcoffset() is None:
            raise ValueError("bar_end_at must be timezone-aware")
        if row["bar_end_at"] > as_of or row["feature_as_of"] > as_of:
            continue
        records.append(
            (
                row["instrument_id"],
                row["bar_end_at"],
                row["feature_name"],
                row["value"],
                row.get("missing_reason"),
            )
        )
    if not records:
        raise ValueError("no feature rows for the requested features at as_of")
    frame = pd.DataFrame(
        records, columns=["instrument_id", "bar_end_at", "feature_name", "value", "reason"]
    )
    frame["bar_end_at"] = pd.to_datetime(frame["bar_end_at"], utc=True)
    if frame.duplicated(["instrument_id", "bar_end_at", "feature_name"]).any():
        raise ValueError("duplicate feature rows; select a single feature version first")
    null = frame["value"].isna()
    unexplained = null & frame["reason"].notna() & (frame["reason"] != _WARMUP_REASON)
    if unexplained.any():
        first = frame[unexplained].iloc[0]
        raise ValueError(
            f"instrument {first['instrument_id']} has a non-warmup missing value "
            f"({first['feature_name']}: {first['reason']}) at {first['bar_end_at']}"
        )
    present = frame.groupby("instrument_id")["feature_name"].agg(set)
    for instrument_id, available in present.items():
        absent = [name for name in names if name not in available]
        if absent:
            raise ValueError(f"features absent for instrument {instrument_id}: {absent}")
    wide = frame.pivot(
        index=["instrument_id", "bar_end_at"], columns="feature_name", values="value"
    )
    return wide[list(names)].astype("float64").sort_index()


def _first_complete(complete: np.ndarray[Any, np.dtype[np.bool_]], instrument_id: int) -> int:
    """Index after the leading warmup (length if all warmup); raise on any later gap."""

    if not complete.any():
        return int(complete.size)
    first = int(np.argmax(complete))
    if not complete[first:].all():
        raise ValueError(
            f"instrument {instrument_id} has missing feature values after warmup; "
            "refusing to bridge the gap"
        )
    return first


def _log_rms(returns: FloatArray) -> FloatArray:
    """``log(sqrt(252 * mean(r^2)))`` of each run of H returns; ``-inf`` where every one is zero."""

    # Each run is averaged on its own (no cumulative sum), so later data cannot perturb it.
    squares = sliding_window_view(returns**2, TARGET_HORIZON_SESSIONS)
    with np.errstate(divide="ignore"):
        return np.asarray(0.5 * np.log(SESSIONS_PER_YEAR * squares.mean(axis=1)), dtype=np.float64)


def build_windowed_dataset(
    rows: Sequence[Mapping[str, Any]],
    as_of: datetime,
    *,
    feature_names: Sequence[str] = DEFAULT_SEQUENCE_FEATURES,
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
    labelled: bool = True,
) -> WindowedDataset:
    """Pool ``FeatureRepository.read_as_of`` rows into samples sorted by origin, then instrument.

    Rows later than ``as_of`` are ignored, so the last origin of each instrument is ``H`` sessions
    before its last visible session and no label is partial. Only leading warmup is dropped. A
    missing value after it, or a session that other instruments have but this one skips, raises:
    bridging it would change what "one session" means. An instrument still too short for a single
    sample contributes none. Five consecutive zero returns make the log RMS undefined; that raises
    rather than being floored, because a floor would inject an arbitrary extreme value into an MSE
    on logs, and a week of identical adjusted closes usually means stale prices.

    ``labelled=False`` is for forecasts at the latest sessions, whose labels are not known yet. It
    includes every origin up to ``as_of``. All labels are then placeholders, so never fit or score
    on them.
    """

    names = tuple(feature_names)
    if not names or len(set(names)) != len(names):
        raise ValueError("feature_names must be nonempty and unique")
    if sequence_length < 1:
        raise ValueError("sequence_length must be positive")
    horizon = TARGET_HORIZON_SESSIONS
    wide = _wide_frame(rows, as_of, tuple(dict.fromkeys((*names, RETURN_FEATURE))))
    calendar = wide.index.get_level_values("bar_end_at").unique().sort_values()

    windows: list[FloatArray] = []
    targets: list[FloatArray] = []
    persistence: list[FloatArray] = []
    instruments: list[np.ndarray[Any, np.dtype[np.int64]]] = []
    origins: list[TimeArray] = []
    label_ends: list[TimeArray] = []
    for key, group in wide.groupby(level="instrument_id", sort=True):
        instrument_id = int(str(key))
        stamps = pd.DatetimeIndex(group.index.get_level_values("bar_end_at"))
        expected = calendar[(calendar >= stamps[0]) & (calendar <= stamps[-1])]
        if len(expected) != len(stamps):
            skipped = expected.difference(stamps)[0]
            raise ValueError(f"instrument {instrument_id} has no row for session {skipped}")
        values = group[list(names)].to_numpy(dtype=np.float64)
        returns = group[RETURN_FEATURE].to_numpy(dtype=np.float64)
        if np.isinf(values).any() or np.isinf(returns).any():
            raise ValueError(f"instrument {instrument_id} has infinite feature values")
        first_row = _first_complete(~np.isnan(values).any(axis=1), instrument_id)
        first_return = _first_complete(~np.isnan(returns), instrument_id)
        start = max(first_row + sequence_length - 1, first_return + horizon - 1)
        # Exclusive: the last origin, or the last one with a complete label.
        stop = len(stamps) - horizon if labelled else len(stamps)
        if start >= stop:
            continue
        log_rms = _log_rms(returns)  # Entry i covers returns i..i+H-1.
        trailing = log_rms[start - horizon + 1 : stop - horizon + 1]
        future = log_rms[start + 1 : stop + 1] if labelled else np.zeros(stop - start)
        undefined = np.isneginf(trailing) | np.isneginf(future)
        if undefined.any():
            raise ValueError(
                f"instrument {instrument_id} has {horizon} consecutive zero returns near "
                f"{stamps[start + int(np.argmax(undefined))]}; log RMS volatility is undefined"
            )
        times: TimeArray = stamps.tz_localize(None).to_numpy().astype("datetime64[ns]")
        rolled = sliding_window_view(values, sequence_length, axis=0).transpose(0, 2, 1)
        windows.append(rolled[start - sequence_length + 1 : stop - sequence_length + 1])
        targets.append(future)
        persistence.append(trailing)
        instruments.append(np.full(stop - start, instrument_id, dtype=np.int64))
        origins.append(times[start:stop])
        label_ends.append(
            times[start + horizon : stop + horizon]
            if labelled
            else times[start:stop] + np.timedelta64(1, "ns")
        )
    if not windows:
        raise ValueError("no instrument has enough history for one sample")

    all_instruments, all_origins = np.concatenate(instruments), np.concatenate(origins)
    order = np.lexsort((all_instruments, all_origins))
    return WindowedDataset(
        windows=np.ascontiguousarray(np.concatenate(windows)[order]),
        targets=np.concatenate(targets)[order],
        persistence=np.concatenate(persistence)[order],
        instrument_ids=all_instruments[order],
        origins=all_origins[order],
        label_ends=np.concatenate(label_ends)[order],
        feature_names=names,
    )


def dataset_sha256(dataset: WindowedDataset) -> str:
    """Platform-independent SHA-256 of the layout, target definition and every sample value."""

    header = {
        "schema": _HASH_SCHEMA,
        "target": TARGET_NAME,
        "horizon": TARGET_HORIZON_SESSIONS,
        "features": dataset.feature_names,
        "shape": dataset.windows.shape,
    }
    digest = hashlib.sha256(json.dumps(header, sort_keys=True).encode("utf-8"))
    for floats in (dataset.windows, dataset.targets, dataset.persistence):
        digest.update(np.ascontiguousarray(floats, dtype="<f8").tobytes())
    digest.update(np.ascontiguousarray(dataset.instrument_ids, dtype="<i8").tobytes())
    for times in (dataset.origins, dataset.label_ends):
        nanoseconds = times.astype("datetime64[ns]").astype(np.int64)
        digest.update(np.ascontiguousarray(nanoseconds, dtype="<i8").tobytes())
    return digest.hexdigest()
