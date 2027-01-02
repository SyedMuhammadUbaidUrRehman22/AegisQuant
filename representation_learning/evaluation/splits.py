"""Purged expanding rolling-origin folds by session date, shared by all instruments.

No embargo is applied. An embargo protects training samples that come *after* an evaluation
period; here training always precedes validation, which always precedes test. Purging already
removes every label that reaches the next period, so no training label shares a return with a
validation or test label. What remains is ordinary volatility persistence, which is known at each
origin and is the signal being forecast, not leakage.
"""

from __future__ import annotations

import numpy as np

from representation_learning.contracts import Fold, WindowedDataset

DEFAULT_INITIAL_TRAIN_SESSIONS = 1260
DEFAULT_VALIDATION_SESSIONS = 252
DEFAULT_TEST_SESSIONS = 252


def rolling_origin_folds(
    dataset: WindowedDataset,
    *,
    initial_train_sessions: int = DEFAULT_INITIAL_TRAIN_SESSIONS,
    validation_sessions: int = DEFAULT_VALIDATION_SESSIONS,
    test_sessions: int = DEFAULT_TEST_SESSIONS,
    keep_incomplete: bool = False,
) -> tuple[Fold, ...]:
    """Consecutive test periods, each preceded by a validation period and all earlier training.

    Periods count distinct origin sessions, so every instrument observed on a date falls on the
    same side of each boundary. A sample is purged when its ``label_ends`` is on or after the first
    origin of the next period. The training window grows by ``test_sessions`` per fold; test
    periods never overlap, and an incomplete final test period is dropped unless
    ``keep_incomplete`` is set.
    """

    if min(initial_train_sessions, validation_sessions, test_sessions) < 1:
        raise ValueError("fold sizes must be positive")
    sessions, session_of = np.unique(dataset.origins, return_inverse=True)
    folds: list[Fold] = []
    train_end = initial_train_sessions
    fewest = 1 if keep_incomplete else test_sessions
    while train_end + validation_sessions + fewest <= sessions.size:
        test_start = train_end + validation_sessions
        in_train = session_of < train_end
        in_validation = (session_of >= train_end) & (session_of < test_start)
        in_test = (session_of >= test_start) & (session_of < test_start + test_sessions)
        fold = Fold(
            number=len(folds),
            train=np.flatnonzero(in_train & (dataset.label_ends < sessions[train_end])),
            validation=np.flatnonzero(in_validation & (dataset.label_ends < sessions[test_start])),
            test=np.flatnonzero(in_test),
        )
        check_fold(dataset, fold)
        folds.append(fold)
        train_end += test_sessions
    if not folds:
        raise ValueError("dataset too short for one train/validation/test fold")
    return tuple(folds)


def check_fold(dataset: WindowedDataset, fold: Fold) -> None:
    """Raise unless all periods are nonempty and each one's labels end before the next begins."""

    if not (fold.train.size and fold.validation.size and fold.test.size):
        raise ValueError(f"fold {fold.number} has an empty period after purging")
    pairs = ((fold.train, fold.validation), (fold.validation, fold.test))
    for earlier, later in pairs:
        if dataset.label_ends[earlier].max() >= dataset.origins[later].min():
            raise ValueError(f"fold {fold.number} has labels that reach the following period")
