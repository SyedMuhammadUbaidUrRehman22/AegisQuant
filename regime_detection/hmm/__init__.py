"""Hidden Markov model implementations.

The package-level ``score``/``filtered_proba``/``smoothed_proba``/``viterbi``/
``select_n_states_by_bic`` are the Gaussian ones. The Student-t family mirrors them under the same
names in ``regime_detection.hmm.student_t``, so callers swap families by swapping the module.
"""

from regime_detection.hmm.gaussian import (
    GaussianHMM,
    filtered_proba,
    fit_gaussian_hmm,
    score,
    select_n_states_by_bic,
    smoothed_proba,
    viterbi,
)
from regime_detection.hmm.student_t import StudentTHMM, fit_student_t_hmm

__all__ = [
    "GaussianHMM",
    "StudentTHMM",
    "filtered_proba",
    "fit_gaussian_hmm",
    "fit_student_t_hmm",
    "score",
    "select_n_states_by_bic",
    "smoothed_proba",
    "viterbi",
]
