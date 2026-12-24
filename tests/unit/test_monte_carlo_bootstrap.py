import numpy as np
import pytest

from monte_carlo.contracts import SimulationConfig
from monte_carlo.simulators import simulate_block_bootstrap


def _history(sessions: int = 300) -> np.ndarray:
    rng = np.random.default_rng(5)
    common = rng.standard_t(4, size=(sessions, 1))
    return np.asarray(0.01 * (common + 0.5 * rng.standard_normal((sessions, 3))) + 0.0005)


def _session_index(history: np.ndarray, returns: np.ndarray) -> np.ndarray:
    """Find the historical session behind each simulated one, requiring whole-row copies."""

    order = np.argsort(history[:, 0])
    index = order[np.searchsorted(history[order, 0], returns[..., 0])]
    assert np.array_equal(history[index], returns)
    return np.asarray(index)


def test_blocks_are_consecutive_whole_sessions() -> None:
    history = _history()
    config = SimulationConfig(20_000, 23, 1, antithetic=False)
    scenarios = simulate_block_bootstrap((1, 2, 3), history, config, block_length=5)
    index = _session_index(history, scenarios.log_returns)
    steps = np.diff(index, axis=1) % len(history)
    inside_block = np.arange(1, 23) % 5 != 0
    assert np.all(steps[:, inside_block] == 1)
    # Blocks are independent, so continuing the previous block is only a chance event.
    assert np.mean(steps[:, ~inside_block] == 1) < 0.01
    assert np.any(np.diff(index, axis=1) == 1 - len(history))  # blocks wrap around the end


def test_every_session_is_equally_likely_and_moments_match_history() -> None:
    history = _history()
    paths = 60_000
    config = SimulationConfig(paths, 4, 2, antithetic=False)
    returns = simulate_block_bootstrap((1, 2, 3), history, config, block_length=4).log_returns
    for step in (0, 3):
        counts = np.bincount(_session_index(history, returns)[:, step], minlength=len(history))
        expected = paths / len(history)
        chi_square = np.sum((counts - expected) ** 2 / expected)
        degrees = len(history) - 1
        assert abs(chi_square - degrees) < 4 * np.sqrt(2 * degrees)
        sample = returns[:, step]
        error = history.std(axis=0) / np.sqrt(paths)
        assert np.all(np.abs(sample.mean(axis=0) - history.mean(axis=0)) < 4 * error)
        assert np.allclose(np.corrcoef(sample.T), np.corrcoef(history.T), atol=0.02)


def test_full_length_block_replays_history() -> None:
    history = _history(10)
    config = SimulationConfig(50, 10, 0, antithetic=False)
    returns = simulate_block_bootstrap((1, 2, 3), history, config, block_length=10).log_returns
    assert np.allclose(returns.sum(axis=1), history.sum(axis=0))


def test_seed_determines_bytes_without_global_state() -> None:
    config = SimulationConfig(5_000, 100, 7, antithetic=False)
    first = simulate_block_bootstrap((1, 2, 3), _history(), config, block_length=8)
    np.random.seed(0)
    second = simulate_block_bootstrap((1, 2, 3), _history(), config, block_length=8)
    assert first.log_returns.tobytes() == second.log_returns.tobytes()
    assert first.regimes is None


def test_antithetic_sampling_is_rejected() -> None:
    with pytest.raises(ValueError, match="antithetic=False"):
        simulate_block_bootstrap((1, 2, 3), _history(), SimulationConfig(10, 5, 0), block_length=2)


@pytest.mark.parametrize("block_length", [0, 301])
def test_block_length_must_fit_history(block_length: int) -> None:
    config = SimulationConfig(10, 5, 0, antithetic=False)
    with pytest.raises(ValueError, match="block_length"):
        simulate_block_bootstrap((1, 2, 3), _history(), config, block_length=block_length)


def test_invalid_history_is_rejected() -> None:
    config = SimulationConfig(10, 5, 0, antithetic=False)
    missing = _history()
    missing[4, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        simulate_block_bootstrap((1, 2, 3), missing, config, block_length=2)
    for shape in ((0, 3), (10, 2), (10,)):
        with pytest.raises(ValueError, match="sessions, assets"):
            simulate_block_bootstrap((1, 2, 3), np.zeros(shape), config, block_length=1)
    with pytest.raises(ValueError, match="unique"):
        simulate_block_bootstrap((1, 1, 3), _history(), config, block_length=2)
