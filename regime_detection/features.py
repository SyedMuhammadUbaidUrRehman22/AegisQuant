"""Build HMM emission matrices from persisted Stage 2 feature rows (no database access)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

DEFAULT_EMISSION_FEATURES = ("rolling_annualized_volatility_20d", "adjusted_log_return_1d")


@dataclass(frozen=True)
class EmissionMatrix:
    """Aligned, fully observed emission rows for one instrument.

    ``values`` columns follow ``feature_names``; column 0 should be volatility-like because the
    HMM orders states by that column's variance.
    """

    instrument_id: int
    feature_names: tuple[str, ...]
    timestamps: tuple[pd.Timestamp, ...]
    values: NDArray[np.float64]
    warmup_rows_dropped: int


def build_emission_matrix(
    rows: Sequence[Mapping[str, Any]],
    instrument_id: int,
    feature_names: Sequence[str] = DEFAULT_EMISSION_FEATURES,
) -> EmissionMatrix:
    """Pivot feature rows into a matrix, dropping only the leading warmup period.

    Missing values are never filled. A missing value after the first fully observed row would
    silently stretch the time step the HMM assumes, so it raises instead.
    """

    names = tuple(feature_names)
    if not names or len(set(names)) != len(names):
        raise ValueError("feature_names must be nonempty and unique")
    frame = pd.DataFrame(
        [
            {
                "bar_end_at": row["bar_end_at"],
                "feature_name": row["feature_name"],
                "value": row["value"],
            }
            for row in rows
            if row["instrument_id"] == instrument_id and row["feature_name"] in names
        ],
        columns=["bar_end_at", "feature_name", "value"],
    )
    if frame.empty:
        raise ValueError("no feature rows for the requested instrument and features")
    if frame.duplicated(["bar_end_at", "feature_name"]).any():
        raise ValueError("duplicate feature rows; select a single feature version first")
    wide = frame.pivot(index="bar_end_at", columns="feature_name", values="value")
    absent = [name for name in names if name not in wide.columns]
    if absent:
        raise ValueError(f"features absent from input: {absent}")
    wide = wide[list(names)].astype("float64").sort_index()
    complete = wide.notna().all(axis=1).to_numpy()
    if not complete.any():
        raise ValueError("no timestamp has every requested feature observed")
    first = int(np.argmax(complete))
    usable = wide.iloc[first:]
    if usable.isna().to_numpy().any():
        raise ValueError("missing feature values after warmup; refusing to bridge the gap")
    return EmissionMatrix(
        instrument_id=instrument_id,
        feature_names=names,
        timestamps=tuple(pd.Timestamp(value) for value in usable.index),
        values=usable.to_numpy(dtype=np.float64),
        warmup_rows_dropped=first,
    )
