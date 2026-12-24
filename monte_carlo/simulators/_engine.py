"""Shared pieces of the simulators: covariance factors, random streams and chunking.

Determinism rules used by every simulator:

- Randomness comes only from ``SimulationConfig.seed``. Independent streams are spawned from one
  ``SeedSequence``, so NumPy's global state is neither read nor changed.
- Each stream is consumed in path order. The chunk size is a fixed function of the scenario shape,
  never a caller option, so equal inputs give equal bytes on one NumPy/BLAS build.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from monte_carlo.contracts import FloatArray, SimulationConfig

# Scratch values per chunk (8 MiB of float64): bounds working memory and stays cache friendly.
CHUNK_VALUES = 2**20

# Correlation eigenvalues below this are a real violation of positive semidefiniteness, not noise.
_NEGATIVE_EIGENVALUE_LIMIT = -1e-8

SHOCK_STREAM = 0
STATE_STREAM = 1
BLOCK_STREAM = 2
_STREAM_COUNT = 3


def random_stream(seed: int, stream: int) -> np.random.Generator:
    """Return one of the independent generators derived from ``seed``."""

    child = np.random.SeedSequence(seed).spawn(_STREAM_COUNT)[stream]
    return np.random.Generator(np.random.PCG64(child))


def path_chunks(n_paths: int, values_per_path: int) -> Iterator[slice]:
    """Split paths into fixed chunks of about ``CHUNK_VALUES`` values, at least one path each."""

    size = max(1, CHUNK_VALUES // values_per_path)
    for start in range(0, n_paths, size):
        yield slice(start, min(start + size, n_paths))


def drawn_paths(config: SimulationConfig) -> int:
    """Number of paths with their own random draws; antithetic partners reuse them."""

    return config.n_paths // 2 if config.antithetic else config.n_paths


def covariance_factor(covariance: FloatArray) -> FloatArray:
    """Return ``F`` with ``F @ F.T == covariance`` up to rounding, without adding jitter.

    The matrix is first scaled to correlations, so assets with very different volatilities are
    treated alike. Zero-variance assets get an exactly zero row. The lower Cholesky factor is used
    when every pivot is clearly positive. A singular matrix (perfectly correlated assets, or fewer
    observations than assets) instead uses the eigenvector factor ``V * sqrt(w)``, with eigenvalues
    at rounding level set to zero. Redundant assets then stay exactly redundant, whereas a Cholesky
    pivot of size ``eps`` would add idiosyncratic noise of size ``sqrt(eps)``.

    ``MarketParameters`` measures semidefiniteness against the largest variance, so it can accept
    impossible correlations between low-variance assets. Those raise ``ValueError`` here.
    """

    count = covariance.shape[0]
    volatility = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    active = np.flatnonzero(volatility > 0)
    scale = volatility[active]
    correlation = covariance[np.ix_(active, active)] / scale[:, None] / scale[None, :]
    correlation = (correlation + correlation.T) / 2
    noise = 10 * active.size * np.finfo(np.float64).eps

    try:
        root = np.linalg.cholesky(correlation)
        singular = bool(np.min(np.diag(root)) ** 2 <= noise)
    except np.linalg.LinAlgError:
        singular = True
    if singular:
        values, vectors = np.linalg.eigh(correlation)
        if values[0] < _NEGATIVE_EIGENVALUE_LIMIT:
            raise ValueError("covariance implies correlations that are not positive semidefinite")
        root = vectors * np.sqrt(np.where(values > noise * values[-1], values, 0.0))

    factor = np.zeros((count, count), dtype=np.float64)
    factor[np.ix_(active, active)] = scale[:, None] * root
    return factor
