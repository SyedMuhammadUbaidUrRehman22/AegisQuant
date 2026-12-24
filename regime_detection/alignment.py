"""Match states across successive refits to detect label switching (pure numpy, no I/O).

Each fit orders its states canonically by the variance of emission feature 0, but nothing forces
that order to mean the same regime from one refit to the next. ``align_states`` finds the matching
of new states to previous states with the smallest total emission distance and reports whether it
disagrees with the canonical order.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise, permutations

import numpy as np

from regime_detection.hmm.gaussian import FloatArray, GaussianHMM

# Brute force enumerates up to K! matchings; 8! = 40,320 stays well under a second.
MAX_ALIGNABLE_STATES = 8


@dataclass(frozen=True)
class StateAlignment:
    """Best matching of a new model's states to its predecessor's.

    ``mapping`` holds ``(new_state, previous_state)`` pairs in new-state order. When the state
    counts differ, only ``min(n_states, previous_n_states)`` states are matched. ``cost`` is the
    total squared 2-Wasserstein distance of the best matching and ``canonical_cost`` that of the
    best order-preserving matching, both in the previous model's standardized units.
    ``label_switch`` is true when no order-preserving matching is as close as the best one, i.e.
    the same canonical label now names a different regime.
    """

    n_states: int
    previous_n_states: int
    mapping: tuple[tuple[int, int], ...]
    cost: float
    canonical_cost: float
    label_switch: bool

    @property
    def state_count_changed(self) -> bool:
        return self.n_states != self.previous_n_states


def emission_moments(
    model: GaussianHMM, standardization_mean: FloatArray, standardization_std: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Per-state emission means and standard deviations in original feature units."""

    mean = np.asarray(standardization_mean, dtype=np.float64)
    std = np.asarray(standardization_std, dtype=np.float64)
    return model.means * std + mean, np.sqrt(model.variances) * std


def _pairs(
    sources: tuple[int, ...], targets: tuple[int, ...], new_is_source: bool
) -> tuple[tuple[int, int], ...]:
    new_states, previous_states = (sources, targets) if new_is_source else (targets, sources)
    return tuple(sorted(zip(new_states, previous_states, strict=True)))


def align_states(
    new: GaussianHMM,
    new_mean: FloatArray,
    new_std: FloatArray,
    previous: GaussianHMM,
    previous_mean: FloatArray,
    previous_std: FloatArray,
) -> StateAlignment:
    """Match states by minimal emission distance over all injective assignments.

    The pairwise cost is the squared 2-Wasserstein distance between diagonal Gaussians,
    ``sum_d ((m_new - m_prev)^2 + (s_new - s_prev)^2) / scale_d^2``, computed in original units and
    scaled by the previous model's training standard deviation so features are comparable. Ties
    between an order-preserving and a reordering matching resolve to "no switch".
    """

    if new.n_features != previous.n_features:
        raise ValueError("models must share the same emission features")
    if max(new.n_states, previous.n_states) > MAX_ALIGNABLE_STATES:
        raise ValueError(f"alignment supports at most {MAX_ALIGNABLE_STATES} states")
    new_means, new_scales = emission_moments(new, new_mean, new_std)
    old_means, old_scales = emission_moments(previous, previous_mean, previous_std)
    unit = np.asarray(previous_std, dtype=np.float64)
    cost = (
        ((new_means[:, None, :] - old_means[None, :, :]) / unit) ** 2
        + ((new_scales[:, None, :] - old_scales[None, :, :]) / unit) ** 2
    ).sum(axis=2)
    if not np.all(np.isfinite(cost)):
        raise ValueError("emission distances must be finite")
    new_is_source = new.n_states <= previous.n_states
    n_sources, n_targets = (
        (new.n_states, previous.n_states) if new_is_source else (previous.n_states, new.n_states)
    )
    best: tuple[float, bool, tuple[tuple[int, int], ...]] | None = None
    canonical = np.inf
    for targets in permutations(range(n_targets), n_sources):
        pairs = _pairs(tuple(range(n_sources)), targets, new_is_source)
        total = float(sum(cost[i, j] for i, j in pairs))
        monotone = all(first[1] < second[1] for first, second in pairwise(pairs))
        if monotone:
            canonical = min(canonical, total)
        # Prefer lower cost, then order-preserving matchings, then lexicographic for determinism.
        key = (total, not monotone, pairs)
        if best is None or key < best:
            best = key
    assert best is not None
    total, reordered, mapping = best
    return StateAlignment(
        n_states=new.n_states,
        previous_n_states=previous.n_states,
        mapping=mapping,
        cost=total,
        canonical_cost=float(canonical),
        label_switch=reordered,
    )
