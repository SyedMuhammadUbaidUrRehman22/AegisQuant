"""Purged rolling-origin folds and the Stage 4 evaluation harness."""

from representation_learning.evaluation.harness import (
    BootstrapConfig,
    Comparison,
    EvaluationReport,
    FoldSummary,
    ForecasterFactory,
    ForecasterResult,
    Metrics,
    PromotionDecision,
    evaluate_forecasters,
)
from representation_learning.evaluation.splits import check_fold, rolling_origin_folds

__all__ = [
    "BootstrapConfig",
    "Comparison",
    "EvaluationReport",
    "FoldSummary",
    "ForecasterFactory",
    "ForecasterResult",
    "Metrics",
    "PromotionDecision",
    "check_fold",
    "evaluate_forecasters",
    "rolling_origin_folds",
]
