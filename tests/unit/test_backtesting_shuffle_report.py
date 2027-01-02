"""What is written down about the shuffle test: every run, the counts and the conclusion."""

from __future__ import annotations

import json
from pathlib import Path

from backtesting.evaluation.shuffle import ShiftedRun, ShuffleResult
from backtesting.evaluation.shuffle_report import ShuffleReport, write_shuffle


def _report(better: int, *, uncommitted: bool = False) -> ShuffleReport:
    """1,000 shifted runs, of which the first ``better`` have a higher Sharpe ratio."""

    return ShuffleReport(
        code="git:abc",
        uncommitted=uncommitted,
        data_hash="d" * 64,
        settings_hash="e" * 64,
        decisions=166,
        sessions=3466,
        result=ShuffleResult(
            ShiftedRun(0, 0.6494, 0.0871, 0.1929),
            tuple(
                ShiftedRun(252 + item, 0.7 if item < better else 0.5123, 0.0925, 0.15)
                for item in range(1000)
            ),
            sessions_without_signal=17,
        ),
    )


def test_the_report_names_the_conclusion_and_what_it_rests_on() -> None:
    text = _report(49).to_markdown()
    assert "**The days of the signal mattered.** 49 of 1,000 shifted runs had" in text
    assert "The p-value is 0.050" in text
    assert "| **Sharpe ratio**, which decides | 0.649 | 0.512 | 49 of 1,000 |" in text
    assert "| Volatility | 8.71% | 9.25% | 0 of 1,000 |" in text
    assert "| Error of the risk estimate | 0.1929 | 0.1500 | 1,000 of 1,000 |" in text
    assert "a signal of 3,466 sessions. On 17 of them the regimes were unusable." in text
    for named in ("git:abc", "d" * 64, "e" * 64):
        assert named in text
    assert "not committed" not in text


def test_one_more_shifted_run_changes_the_conclusion() -> None:
    text = _report(50, uncommitted=True).to_markdown()
    assert "**No sign that the days of the signal mattered.** 50 of 1,000" in text
    assert "`git:abc`, with changes that are not committed" in text


def test_every_run_is_stored(tmp_path: Path) -> None:
    report = _report(50)
    files = write_shuffle(report, tmp_path / "reports")
    assert list(files) == ["shuffle.md", "shuffle.json"]
    assert Path(files["shuffle.md"]).read_text(encoding="utf-8") == report.to_markdown()
    stored = json.loads(Path(files["shuffle.json"]).read_text(encoding="utf-8"))
    assert stored["p_value"] == 51 / 1001
    assert stored["as_good"] == {"sharpe_ratio": 50, "volatility": 0, "risk_error": 1000}
    assert stored["conclusion"] == "No sign that the days of the signal mattered"
    assert stored["result"]["real"]["sharpe_ratio"] == 0.6494
    assert [run["shift"] for run in stored["result"]["shifted"]] == list(range(252, 1252))
