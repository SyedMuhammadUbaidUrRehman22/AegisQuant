"""Score forecasters on purged rolling-origin folds and apply the predeclared promotion rule.

The three baselines always run alongside the candidates. The promotion rule is the contract's: a
candidate is promoted only if its MSE, pooled over all held-out test samples, is strictly lower
than that of both persistence and ridge. The bootstrap interval does not enter the rule; it says
how much weight the pooled difference can bear.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import numpy as np

from representation_learning.contracts import (
    TARGET_HORIZON_SESSIONS,
    TARGET_NAME,
    FloatArray,
    Fold,
    Forecaster,
    TimeArray,
    WindowedDataset,
)
from representation_learning.data import dataset_sha256
from representation_learning.evaluation.splits import check_fold
from representation_learning.models.baselines import (
    PersistenceForecaster,
    RidgeForecaster,
    TrainingMeanForecaster,
)

ForecasterFactory = Callable[[], Forecaster]

BASELINE_FACTORIES: tuple[ForecasterFactory, ...] = (
    PersistenceForecaster,
    TrainingMeanForecaster,
    RidgeForecaster,
)
BASELINE_NAMES = (
    PersistenceForecaster.name,
    TrainingMeanForecaster.name,
    RidgeForecaster.name,
)
PROMOTION_BASELINES = (PersistenceForecaster.name, RidgeForecaster.name)


@dataclass(frozen=True)
class BootstrapConfig:
    """Circular block bootstrap over origin sessions.

    Whole sessions are resampled, which keeps the cross-section of instruments together. Blocks
    must be at least ``H`` sessions because labels of nearby origins share returns; the default of
    about one month also covers loss differences that stay correlated for longer than that.
    """

    block_sessions: int = 21
    replications: int = 2000
    confidence: float = 0.95
    seed: int = 0

    def __post_init__(self) -> None:
        if self.block_sessions < TARGET_HORIZON_SESSIONS:
            raise ValueError(f"block_sessions must be at least {TARGET_HORIZON_SESSIONS}")
        if self.replications < 1 or not 0 < self.confidence < 1:
            raise ValueError("replications must be positive and confidence in (0, 1)")


@dataclass(frozen=True)
class Metrics:
    """Errors on the log-volatility target; ``directional_accuracy`` is null when undefined."""

    samples: int
    mse: float
    mae: float
    directional_accuracy: float | None


@dataclass(frozen=True)
class FoldSummary:
    number: int
    train_samples: int
    validation_samples: int
    test_samples: int
    test_start: str
    test_end: str


@dataclass(frozen=True)
class ForecasterResult:
    name: str
    folds: tuple[Metrics, ...]
    pooled: Metrics


@dataclass(frozen=True)
class Comparison:
    """``mse_difference`` is forecaster minus baseline, so negative favours the forecaster."""

    forecaster: str
    baseline: str
    mse_difference: float
    ci_low: float
    ci_high: float
    folds_won: float

    @property
    def interval_excludes_zero(self) -> bool:
        return self.ci_low > 0 or self.ci_high < 0


@dataclass(frozen=True)
class PromotionDecision:
    forecaster: str
    promoted: bool
    beats_persistence: bool
    beats_linear: bool


@dataclass(frozen=True)
class EvaluationReport:
    """Results in run order: baselines first, then candidates."""

    target: str
    horizon_sessions: int
    dataset_sha256: str
    bootstrap: BootstrapConfig
    folds: tuple[FoldSummary, ...]
    results: tuple[ForecasterResult, ...]
    comparisons: tuple[Comparison, ...]
    promotions: tuple[PromotionDecision, ...]

    def result(self, name: str) -> ForecasterResult:
        for item in self.results:
            if item.name == name:
                return item
        raise KeyError(f"unknown forecaster: {name}")

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True, allow_nan=False)

    def to_markdown(self) -> str:
        def direction(value: float | None) -> str:
            return "n/a" if value is None else f"{value:.1%}"

        level = f"{self.bootstrap.confidence:.0%}"
        lines = [
            f"Target `{self.target}`, horizon {self.horizon_sessions} sessions, "
            f"dataset `{self.dataset_sha256[:12]}`.",
            "",
            "| Forecaster | Samples | MSE | MAE | Directional accuracy |",
            "|---|---:|---:|---:|---:|",
        ]
        lines += [
            f"| {item.name} | {item.pooled.samples} | {item.pooled.mse:.4f} | "
            f"{item.pooled.mae:.4f} | {direction(item.pooled.directional_accuracy)} |"
            for item in self.results
        ]
        names = [item.name for item in self.results]
        lines += [
            "",
            f"| Fold | Test period | Samples | {' | '.join(f'{n} MSE' for n in names)} |",
            f"|---:|---|---:|{'---:|' * len(names)}",
        ]
        for position, fold in enumerate(self.folds):
            scores = " | ".join(f"{item.folds[position].mse:.4f}" for item in self.results)
            lines.append(
                f"| {fold.number} | {fold.test_start} to {fold.test_end} | "
                f"{fold.test_samples} | {scores} |"
            )
        lines += [
            "",
            f"| Forecaster | Versus | MSE difference | {level} interval | Folds won |",
            "|---|---|---:|---:|---:|",
        ]
        lines += [
            f"| {item.forecaster} | {item.baseline} | {item.mse_difference:+.4f} | "
            f"[{item.ci_low:+.4f}, {item.ci_high:+.4f}] | {item.folds_won:.0%} |"
            for item in self.comparisons
        ]
        if self.promotions:
            lines += [
                "",
                "| Candidate | Beats persistence | Beats ridge | Promoted |",
                "|---|---|---|---|",
            ]
            lines += [
                f"| {item.forecaster} | {'yes' if item.beats_persistence else 'no'} | "
                f"{'yes' if item.beats_linear else 'no'} | {'yes' if item.promoted else 'no'} |"
                for item in self.promotions
            ]
        return "\n".join(lines) + "\n"


def compute_metrics(
    predictions: FloatArray, targets: FloatArray, persistence: FloatArray
) -> Metrics:
    """MSE, MAE and the share of samples whose change versus persistence has the right sign.

    Samples whose target equals persistence have no direction and are left out of the directional
    denominator. Predicting no change when a change occurred counts as wrong. Directional accuracy
    is undefined (``None``) if no sample has a direction or the forecaster never predicts a change,
    as for persistence itself.
    """

    if not targets.size:
        raise ValueError("cannot score zero samples")
    errors = predictions - targets
    predicted, actual = np.sign(predictions - persistence), np.sign(targets - persistence)
    moved = actual != 0
    direction = (
        float(np.mean(predicted[moved] == actual[moved]))
        if moved.any() and predicted.any()
        else None
    )
    return Metrics(
        samples=int(targets.size),
        mse=float(np.mean(errors**2)),
        mae=float(np.mean(np.abs(errors))),
        directional_accuracy=direction,
    )


def bootstrap_mean_interval(
    differences: FloatArray, origins: TimeArray, config: BootstrapConfig
) -> tuple[float, float]:
    """Percentile interval for the pooled mean of per-sample values, resampling session blocks."""

    sessions, session_of = np.unique(origins, return_inverse=True)
    block = config.block_sessions
    if sessions.size < 2 * block:
        raise ValueError(f"bootstrap needs at least {2 * block} test sessions")
    sums = np.bincount(session_of, weights=differences)
    counts = np.bincount(session_of).astype(np.float64)
    members = (np.arange(sessions.size)[:, None] + np.arange(block)) % sessions.size
    block_sums, block_counts = sums[members].sum(axis=1), counts[members].sum(axis=1)
    rng = np.random.default_rng(config.seed)
    blocks_needed = -(-sessions.size // block)
    chosen = rng.integers(sessions.size, size=(config.replications, blocks_needed))
    means = block_sums[chosen].sum(axis=1) / block_counts[chosen].sum(axis=1)
    tail = (1 - config.confidence) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(low), float(high)


def decide_promotion(
    forecaster: str, mse: float, persistence_mse: float, linear_mse: float
) -> PromotionDecision:
    """The contract's rule on pooled test MSE; a tie does not beat a baseline."""

    beats_persistence, beats_linear = mse < persistence_mse, mse < linear_mse
    return PromotionDecision(
        forecaster=forecaster,
        promoted=beats_persistence and beats_linear,
        beats_persistence=beats_persistence,
        beats_linear=beats_linear,
    )


def _without_labels(dataset: WindowedDataset) -> WindowedDataset:
    """The same samples with placeholder labels, so ``predict`` cannot read the answers."""

    return WindowedDataset(
        windows=dataset.windows,
        targets=np.zeros(len(dataset), dtype=np.float64),
        persistence=dataset.persistence,
        instrument_ids=dataset.instrument_ids,
        origins=dataset.origins,
        label_ends=dataset.origins + np.timedelta64(1, "ns"),
        feature_names=dataset.feature_names,
    )


def evaluate_forecasters(
    dataset: WindowedDataset,
    folds: Sequence[Fold],
    candidates: Sequence[ForecasterFactory] = (),
    *,
    references: Sequence[ForecasterFactory] = (),
    bootstrap: BootstrapConfig | None = None,
) -> EvaluationReport:
    """Fit a fresh instance of every baseline and candidate per fold and score its test period.

    ``references`` are scored and every candidate is compared with them, but they neither receive a
    promotion decision nor take part in one.
    """

    settings = bootstrap or BootstrapConfig()
    if not folds:
        raise ValueError("at least one fold is required")
    for fold in folds:
        check_fold(dataset, fold)
    test_rows = np.concatenate([fold.test for fold in folds])
    if np.unique(test_rows).size != test_rows.size:
        raise ValueError("test periods must not overlap; pooled metrics would double count")

    factories = (*BASELINE_FACTORIES, *references, *candidates)
    names: list[str] = []
    per_fold: list[list[FloatArray]] = [[] for _ in factories]
    for fold in folds:
        train, validation = dataset.take(fold.train), dataset.take(fold.validation)
        test = _without_labels(dataset.take(fold.test))
        fold_names: list[str] = []
        for position, factory in enumerate(factories):
            model = factory()
            fold_names.append(model.name)
            model.fit(train, validation)
            predictions = np.asarray(model.predict(test), dtype=np.float64)
            if predictions.shape != (len(test),):
                raise ValueError(f"{model.name} returned a wrong shape on fold {fold.number}")
            if not np.all(np.isfinite(predictions)):
                raise ValueError(
                    f"{model.name} returned non-finite predictions on fold {fold.number}"
                )
            per_fold[position].append(predictions)
        if len(set(fold_names)) != len(fold_names):
            raise ValueError("forecaster names must be unique and differ from the baselines")
        if names and fold_names != names:
            raise ValueError("a factory must produce the same forecaster name on every fold")
        names = fold_names

    targets, persistence = dataset.targets[test_rows], dataset.persistence[test_rows]
    pooled = {name: np.concatenate(per_fold[i]) for i, name in enumerate(names)}
    results = tuple(
        ForecasterResult(
            name=name,
            folds=tuple(
                compute_metrics(
                    predictions, dataset.targets[fold.test], dataset.persistence[fold.test]
                )
                for fold, predictions in zip(folds, per_fold[position], strict=True)
            ),
            pooled=compute_metrics(pooled[name], targets, persistence),
        )
        for position, name in enumerate(names)
    )
    by_name = {item.name: item for item in results}

    reference_names = names[len(BASELINE_NAMES) : len(BASELINE_NAMES) + len(references)]
    candidate_names = names[len(BASELINE_NAMES) + len(references) :]
    comparisons = []
    for name in names:
        extra = reference_names if name in candidate_names else []
        for baseline in (*PROMOTION_BASELINES, *extra):
            if name == baseline or (name, baseline) == PROMOTION_BASELINES:
                continue  # Skip self-comparison and the mirror image of ridge versus persistence.
            losses = (pooled[name] - targets) ** 2 - (pooled[baseline] - targets) ** 2
            low, high = bootstrap_mean_interval(losses, dataset.origins[test_rows], settings)
            wins = [
                mine.mse < other.mse
                for mine, other in zip(by_name[name].folds, by_name[baseline].folds, strict=True)
            ]
            comparisons.append(
                Comparison(name, baseline, float(losses.mean()), low, high, float(np.mean(wins)))
            )
    linear = by_name[RidgeForecaster.name].pooled.mse
    naive = by_name[PersistenceForecaster.name].pooled.mse
    return EvaluationReport(
        target=TARGET_NAME,
        horizon_sessions=TARGET_HORIZON_SESSIONS,
        dataset_sha256=dataset_sha256(dataset),
        bootstrap=settings,
        folds=tuple(
            FoldSummary(
                number=fold.number,
                train_samples=int(fold.train.size),
                validation_samples=int(fold.validation.size),
                test_samples=int(fold.test.size),
                test_start=str(dataset.origins[fold.test].min().astype("datetime64[D]")),
                test_end=str(dataset.origins[fold.test].max().astype("datetime64[D]")),
            )
            for fold in folds
        ),
        results=results,
        comparisons=tuple(comparisons),
        promotions=tuple(
            decide_promotion(name, by_name[name].pooled.mse, naive, linear)
            for name in candidate_names
        ),
    )
