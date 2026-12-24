"""Joint circular block bootstrap of historical log returns."""

from __future__ import annotations

import numpy as np

from monte_carlo.contracts import FloatArray, ScenarioSet, SimulationConfig
from monte_carlo.simulators._engine import BLOCK_STREAM, path_chunks, random_stream


def simulate_block_bootstrap(
    instrument_ids: tuple[int, ...],
    historical_log_returns: FloatArray,
    config: SimulationConfig,
    *,
    block_length: int,
) -> ScenarioSet:
    """Resample whole historical sessions in blocks of ``block_length`` consecutive sessions.

    ``historical_log_returns`` is ``(sessions, assets)`` in time order. A session is always copied
    for all assets together, so cross-asset dependence, fat tails and skew are kept without a
    distributional assumption. Serial dependence is kept within blocks and broken between them.
    Blocks start anywhere and wrap from the last session to the first, which gives every session
    equal weight: the expected session return is the sample mean. The last block is cut to fit
    ``n_steps``. No simulated session can be more extreme than the history.

    ``antithetic=True`` is rejected. Resampled sessions have no mirror image: negating returns
    would invent sessions that never happened and change the mean and skew.
    """

    if config.antithetic:
        raise ValueError("the block bootstrap has no antithetic form; set antithetic=False")
    history = np.asarray(historical_log_returns, dtype=np.float64)
    assets = len(instrument_ids)
    if assets == 0 or len(set(instrument_ids)) != assets:
        raise ValueError("instrument_ids must be nonempty and unique")
    if history.ndim != 2 or history.shape[0] == 0 or history.shape[1] != assets:
        raise ValueError("historical_log_returns must be (sessions, assets)")
    if not np.all(np.isfinite(history)):
        raise ValueError("historical_log_returns must be finite")
    sessions = history.shape[0]
    if not 1 <= block_length <= sessions:
        raise ValueError("block_length must be between 1 and the number of sessions")

    blocks = -(-config.n_steps // block_length)
    offsets = np.arange(block_length)
    starts = random_stream(config.seed, BLOCK_STREAM)
    log_returns = np.empty((config.n_paths, config.n_steps, assets), dtype=np.float64)
    for chunk in path_chunks(config.n_paths, config.n_steps * assets):
        paths = chunk.stop - chunk.start
        first = starts.integers(0, sessions, size=(paths, blocks, 1))
        index = (first + offsets).reshape(paths, -1)[:, : config.n_steps]
        # "wrap" makes the history circular and lets take write straight into the output.
        np.take(history, index, axis=0, out=log_returns[chunk], mode="wrap")
    return ScenarioSet(instrument_ids, log_returns, config)
