"""Held-out evaluation and restart-stability diagnostics for regime models.

The database-backed evaluation report lives in ``regime_detection.evaluation.report`` and is not
imported here: worker processes import this package, and keeping it numpy-only keeps them light.
"""

from regime_detection.evaluation.rolling import (
    EMISSION_FAMILIES,
    EmissionFamily,
    EmissionFamilyComparison,
    FamilyComparisonRow,
    FoldResult,
    RollingEvaluation,
    compare_emission_families,
    rolling_origin_evaluate,
)
from regime_detection.evaluation.stability import (
    DEFAULT_STABILITY_SEEDS,
    FoldFit,
    RestartStability,
    StateCountAgreement,
    bic_agreement_across_seeds,
    fit_fold_models,
    fit_seed_grid,
    fold_schedule,
    fold_state_count_agreement,
    restart_stability,
    select_by_bic,
    summarize_restarts,
)

__all__ = [
    "DEFAULT_STABILITY_SEEDS",
    "EMISSION_FAMILIES",
    "EmissionFamily",
    "EmissionFamilyComparison",
    "FamilyComparisonRow",
    "FoldFit",
    "FoldResult",
    "RestartStability",
    "RollingEvaluation",
    "StateCountAgreement",
    "bic_agreement_across_seeds",
    "compare_emission_families",
    "fit_fold_models",
    "fit_seed_grid",
    "fold_schedule",
    "fold_state_count_agreement",
    "restart_stability",
    "rolling_origin_evaluate",
    "select_by_bic",
    "summarize_restarts",
]
