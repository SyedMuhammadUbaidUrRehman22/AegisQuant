"""The shuffle test on a finished run, and what is written down about it.

The database is only read. The rules are in the protocol, and the calculation is in ``shuffle.py``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

from sqlalchemy import Engine

from backtesting.contracts import settings_hash
from backtesting.evaluation import protocol
from backtesting.evaluation.shuffle import ShuffleResult, read_inputs, shuffle_signal
from config.settings import Settings
from data_pipeline.ingestion.service import code_state
from monte_carlo.calibration import RegimeSource, ReturnPanel
from monte_carlo.service import resolve_instruments
from portfolio_optimization.evaluation.report import CASH_SYMBOL, StoredRegimes
from portfolio_optimization.service import Strategy
from regime_detection.persistence import RegimeRepository
from regime_detection.service import model_family


@dataclass(frozen=True)
class ShuffleReport:
    """``code`` made this report. ``sessions`` is the length of the signal."""

    code: str
    uncommitted: bool
    data_hash: str
    settings_hash: str
    decisions: int
    sessions: int
    result: ShuffleResult

    def to_json(self) -> str:
        result = self.result
        found = {
            "conclusion": result.conclusion,
            "p_value": result.p_value,
            "as_good": result.as_good,
        }
        return json.dumps(asdict(self) | found, indent=2, allow_nan=False) + "\n"

    def to_markdown(self) -> str:
        result, as_good = self.result, self.result.as_good
        real, shifted = result.real, result.shifted
        sharpe_ratio = median(run.sharpe_ratio for run in shifted)
        volatility = median(run.volatility for run in shifted)
        risk_error = median(run.risk_error for run in shifted)
        count = f"{len(shifted):,}"
        lines = [
            "# The regime signal on the wrong days",
            "",
            f"**{result.conclusion}.** {as_good['sharpe_ratio']:,} of {count} shifted runs had at "
            f"least the Sharpe ratio of the real one. The p-value is {result.p_value:.3f}, and the "
            f"days would have mattered up to {protocol.SIGNIFICANCE:.2f}.",
            "",
            "| After costs, per year | Real signal | Median of the shifted | At least as good |",
            "| --- | --- | --- | --- |",
            f"| **Sharpe ratio**, which decides | {real.sharpe_ratio:.3f} | {sharpe_ratio:.3f} "
            f"| {as_good['sharpe_ratio']:,} of {count} |",
            f"| Volatility | {real.volatility:.2%} | {volatility:.2%} "
            f"| {as_good['volatility']:,} of {count} |",
            f"| Error of the risk estimate | {real.risk_error:.4f} | {risk_error:.4f} "
            f"| {as_good['risk_error']:,} of {count} |",
            "",
            "The last two are not tests, and their counts are not p-values.",
            "",
            f"- {self.decisions} decisions, and a signal of {self.sessions:,} sessions. On "
            f"{result.sessions_without_signal:,} of them the regimes were unusable.",
            f"- Code of this report: `{self.code}`"
            + (", with changes that are not committed" if self.uncommitted else ""),
            f"- Returns: `{self.data_hash}`",
            f"- Settings: `{self.settings_hash}`",
        ]
        return "\n".join(lines) + "\n"


def read_regimes(engine: Engine, strategy: Strategy, as_of: datetime) -> RegimeSource:
    """All regimes that the run stored by ``as_of``, with the limits of ``strategy``.

    They are read once. What was known on an earlier session is found in them, see
    ``StoredRegimes``.
    """

    symbol = strategy.regime_symbol
    family = model_family(strategy.regime_config, resolve_instruments(engine, (symbol,))[symbol])
    repository = RegimeRepository(engine)
    stored = StoredRegimes(
        repository.read_point_in_time(family, as_of), repository.family_models(family)
    )
    return RegimeSource(
        stored, family, symbol, strategy.min_state_sessions, strategy.max_label_drift
    )


def shuffle_run(
    engine: Engine,
    settings: Settings,
    *,
    strategy: Strategy,
    returns: ReturnPanel,
    dates: Sequence[datetime],
    shifts: Sequence[int],
    workers: int,
) -> ShuffleReport:
    """The shuffle test on the finished run over ``dates``, which are closes."""

    inputs = read_inputs(
        returns,
        read_regimes(engine, strategy, dates[-1]),
        decisions=[close.astimezone(UTC).date() for close in dates],
        lookback_sessions=strategy.lookback_sessions,
        cash_column=list(strategy.symbols).index(CASH_SYMBOL),
    )
    code, uncommitted = code_state()
    return ShuffleReport(
        code=code,
        uncommitted=uncommitted,
        data_hash=returns.data_hash,
        settings_hash=settings_hash(settings),
        decisions=len(dates),
        sessions=len(inputs.signal),
        result=shuffle_signal(inputs, shifts, workers=workers),
    )


def write_shuffle(report: ShuffleReport, output_dir: Path) -> dict[str, str]:
    """Write the report as Markdown and as JSON with every run. Returns where they are."""

    files = {"shuffle.md": report.to_markdown(), "shuffle.json": report.to_json()}
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (output_dir / name).write_text(text, encoding="utf-8", newline="\n")
    return {name: str(output_dir / name) for name in files}
