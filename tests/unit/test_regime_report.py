import json
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from regime_detection.artifacts import FeatureIdentity, emission_data_hash
from regime_detection.evaluation import report as report_module
from regime_detection.evaluation.report import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_STRESS_WINDOWS,
    EvaluationReport,
    ReportConfig,
    StressWindow,
    build_parser,
    build_report,
    config_from_arguments,
    emission_registry,
    load_emissions,
    markdown_table,
    parse_stress_window,
    render_markdown,
    report_tables,
    report_to_json,
    stitch_walk_forward,
    stress_window_diagnostics,
    write_report,
)
from regime_detection.evaluation.stability import FoldFit
from regime_detection.features import DEFAULT_EMISSION_FEATURES, EmissionMatrix

AS_OF = datetime(2021, 6, 30, 21, tzinfo=UTC)
FEATURES = ("vol", "ret")
IDENTITIES = (FeatureIdentity("vol", 1, "a" * 64), FeatureIdentity("ret", 2, "b" * 64))
STRESS = StressWindow("stress", date(2020, 6, 1), date(2020, 7, 10))
CONFIG = ReportConfig(
    feature_names=FEATURES,
    state_counts=(1, 2),
    initial_train=120,
    test_size=60,
    n_restarts=2,
    stability_seeds=(0, 1),
    max_iter=15,
    stress_windows=(STRESS, StressWindow("empty", date(2001, 1, 1), date(2001, 1, 2))),
)


def _matrix(steps: int = 240) -> EmissionMatrix:
    rng = np.random.default_rng(11)
    start = pd.Timestamp("2020-01-01 21:00", tz="UTC")
    stamps = tuple(start + pd.Timedelta(days=i) for i in range(steps))
    stressed = np.array([STRESS.start <= stamp.date() <= STRESS.end for stamp in stamps])
    states = ((np.arange(steps) // 40) % 2 == 1) | stressed
    sigma = np.where(states, 0.04, 0.01)
    vol = np.where(states, 0.35, 0.12) + 0.25 * sigma * rng.standard_normal(steps)
    values = np.column_stack([vol, sigma * rng.standard_normal(steps)])
    return EmissionMatrix(7, FEATURES, stamps, values, warmup_rows_dropped=3)


@pytest.fixture(scope="module")
def report() -> EvaluationReport:
    return build_report(
        _matrix(), as_of=AS_OF, feature_identities=IDENTITIES, config=CONFIG, symbol="SYN"
    )


def test_report_covers_every_validation_table(report: EvaluationReport) -> None:
    tables = report_tables(report)
    assert set(tables) == {
        "bic_sweep",
        "seed_bic_selection",
        "state_count_stability",
        "heldout_summary",
        "heldout_folds",
        "occupancy",
        "fold_occupancy",
        "restart_stability",
        "restart_log_likelihoods",
        "state_parameters",
        "stress_windows",
    }
    assert [row["n_states"] for row in tables["bic_sweep"]] == [1, 2]
    assert sum(bool(row["selected"]) for row in tables["bic_sweep"]) == 1
    assert report.bic_selected == 2
    assert [(row["n_states"], row["restarts"]) for row in tables["restart_stability"]] == [
        (2, 1),
        (2, 2),
    ]
    assert len(tables["restart_log_likelihoods"]) == 4
    assert [row["seed"] for row in tables["seed_bic_selection"]] == [0, 1]
    assert [row["fold"] for row in tables["heldout_folds"]] == [1, 2]
    assert tables["heldout_folds"][0]["train_through"] == "2020-04-29"
    assert tables["heldout_folds"][0]["test_from"] == "2020-04-30"
    summary = tables["heldout_summary"][0]
    assert summary["mean_gain_per_obs"] == report.mean_gain(2)
    assert summary["improved_folds"] == round(report.improved_fraction(2) * 2)
    occupancy = [row for row in tables["occupancy"] if row["n_states"] == 2]
    assert sum(float(str(row["mean_test_occupancy"])) for row in occupancy) == pytest.approx(1.0)
    criteria = [row["criterion"] for row in tables["state_count_stability"]]
    assert len(criteria) == 3


def test_regime_data_beats_one_state_and_is_stable(report: EvaluationReport) -> None:
    assert report.mean_gain(2) > 0
    assert report.improved_fraction(2) == 1.0
    multi = next(item for item in report.stability if item.n_restarts == 2)
    assert multi.fraction_at_best == 1.0
    assert not multi.ordering_ambiguous
    assert report.seed_agreement.agreement == 1.0


def test_stress_diagnostics_use_walk_forward_rows(report: EvaluationReport) -> None:
    walk = report.walk_forward
    assert walk.row_indices == tuple(range(120, 240))
    assert walk.timestamps[0] == report.timestamps[120]
    assert walk.probabilities[2].shape == (120, 2)
    stress, empty = report.stress
    assert stress.window == STRESS and stress.n_states == 2 and stress.state == 1
    assert stress.rows_inside == 40 and stress.rows_outside == 80
    assert stress.mean_inside is not None and stress.mean_outside is not None
    assert stress.difference == pytest.approx(stress.mean_inside - stress.mean_outside)
    assert stress.mean_inside > stress.mean_outside
    assert empty.rows_inside == 0 and empty.mean_inside is None and empty.difference is None


def test_json_is_finite_reproducible_and_carries_provenance(report: EvaluationReport) -> None:
    payload = report_to_json(report)
    text = json.dumps(payload, allow_nan=False)
    assert json.loads(text) == payload
    assert payload["report"] == "stage_3_regime_evaluation"
    assert payload["as_of"] == "2021-06-30T21:00:00+00:00"
    assert payload["instrument"] == {"instrument_id": 7, "symbol": "SYN"}
    assert payload["data"]["data_hash"] == emission_data_hash(_matrix())
    assert payload["data"]["warmup_rows_dropped"] == 3
    assert payload["data"]["feature_identities"][1] == {
        "name": "ret",
        "version": 2,
        "definition_hash": "b" * 64,
    }
    assert payload["config"]["initial_train"] == 120
    assert payload["config"]["step"] == 60
    assert payload["config_hash"] == CONFIG.config_hash
    assert payload["summary"]["bic_selected_n_states"] == 2
    assert "not labelled ground truth" in payload["qualitative_note"]
    rebuilt = build_report(
        _matrix(), as_of=AS_OF, feature_identities=IDENTITIES, config=CONFIG, symbol="SYN"
    )
    assert json.dumps(report_to_json(rebuilt), allow_nan=False) == text


def test_markdown_states_provenance_and_qualitative_label(report: EvaluationReport) -> None:
    text = render_markdown(report)
    assert text.startswith("# Stage 3 regime evaluation: SYN\n")
    assert report.data_hash in text
    assert CONFIG.config_hash in text
    assert "BIC selects **2** states" in text
    assert "## Stress-window diagnostics (qualitative only)" in text
    assert "not labelled ground truth" in text
    assert "| n_states | log_likelihood |" in text
    assert "`vol` v1 `aaaaaaaaaaaa`" in text


def test_markdown_table_formats_cells() -> None:
    table = markdown_table([{"a": 1, "b": 0.5, "c": None, "d": True, "e": 12345.678, "f": 1e-6}])
    assert table.splitlines() == [
        "| a | b | c | d | e | f |",
        "|---|---|---|---|---|---|",
        "| 1 | 0.5000 | n/a | yes | 12345.7 | 1.00e-06 |",
    ]
    assert markdown_table([]) == "_No rows._\n"


def test_write_report_names_files_by_symbol_and_as_of(
    report: EvaluationReport, tmp_path: Path
) -> None:
    json_path, markdown_path = write_report(report, tmp_path / "nested")
    assert json_path.name == "syn_20210630T210000Z.json"
    assert markdown_path.name == "syn_20210630T210000Z.md"
    assert (
        json.loads(json_path.read_text(encoding="utf-8"))["data"]["data_hash"] == report.data_hash
    )
    assert markdown_path.read_text(encoding="utf-8") == render_markdown(report)


def test_stress_window_logic_matches_utc_session_dates() -> None:
    window = StressWindow("w", date(2020, 3, 2), date(2020, 3, 3))
    stamps = [
        pd.Timestamp("2020-03-01 21:00", tz="UTC"),
        pd.Timestamp("2020-03-02 21:00", tz="UTC"),
        pd.Timestamp("2020-03-03 16:00", tz="America/New_York"),  # 21:00 UTC, inside
        pd.Timestamp("2020-03-03 20:00", tz="America/New_York"),  # 01:00 UTC on the 4th, outside
    ]
    probabilities = np.array([[0.9, 0.1], [0.2, 0.8], [0.4, 0.6], [0.7, 0.3]])
    (result,) = stress_window_diagnostics(stamps, probabilities, [window])
    assert result.state == 1
    assert (result.rows_inside, result.rows_outside) == (2, 2)
    assert result.mean_inside == pytest.approx(0.7)
    assert result.mean_outside == pytest.approx(0.2)
    (everything,) = stress_window_diagnostics(
        stamps[1:3], probabilities[1:3], [StressWindow("all", date(2020, 1, 1), date(2020, 12, 31))]
    )
    assert everything.mean_outside is None and everything.difference is None
    with pytest.raises(ValueError, match="timezone-aware"):
        stress_window_diagnostics([pd.Timestamp("2020-03-02")], probabilities[:1], [window])
    with pytest.raises(ValueError, match="one row per timestamp"):
        stress_window_diagnostics(stamps, probabilities[:3], [window])


def test_stitching_overlapping_folds_keeps_the_latest_model() -> None:
    def fold(train_end: int, test_end: int, value: float) -> FoldFit:
        rows = test_end - train_end
        filtered = {2: np.column_stack([np.full(rows, 1 - value), np.full(rows, value)])}
        return FoldFit(train_end, test_end, np.zeros(1), np.ones(1), {}, filtered, {})

    stamps = [pd.Timestamp("2020-01-01", tz="UTC") + pd.Timedelta(days=i) for i in range(12)]
    walk = stitch_walk_forward([fold(4, 8, 0.1), fold(6, 10, 0.9)], stamps)
    assert walk.row_indices == (4, 5, 6, 7, 8, 9)
    assert walk.timestamps == tuple(stamps[4:10])
    assert walk.probabilities[2][:, 1].tolist() == [0.1, 0.1, 0.9, 0.9, 0.9, 0.9]
    gapped = stitch_walk_forward([fold(2, 4, 0.1), fold(6, 8, 0.9)], stamps)
    assert gapped.row_indices == (2, 3, 6, 7)


def test_config_validation_and_hash() -> None:
    assert ReportConfig().stress_windows == DEFAULT_STRESS_WINDOWS
    assert ReportConfig().feature_names == DEFAULT_EMISSION_FEATURES
    assert ReportConfig().restart_settings == (1, 5)
    assert ReportConfig(n_restarts=1).restart_settings == (1,)
    assert ReportConfig().config_hash == ReportConfig().config_hash
    assert ReportConfig(seed=1).config_hash != ReportConfig().config_hash
    invalid: list[dict[str, Any]] = [
        {"state_counts": (2, 3)},
        {"state_counts": (1,)},
        {"state_counts": (1, 3, 2)},
        {"state_counts": (1, 11)},
        {"initial_train": 9},
        {"test_size": 0},
        {"step": 0},
        {"n_restarts": 0},
        {"tol": 0.0},
        {"stability_seeds": (1, 1)},
        {"feature_names": ("a", "a")},
        {"ordering_gap": 1.0},
        {"stress_windows": (STRESS, STRESS)},
    ]
    for overrides in invalid:
        with pytest.raises(ValueError):
            ReportConfig(**overrides)
    with pytest.raises(ValueError, match="start"):
        StressWindow("w", date(2020, 2, 1), date(2020, 1, 1))


def test_build_report_rejects_inconsistent_inputs() -> None:
    matrix = _matrix()
    options: dict[str, Any] = {"feature_identities": IDENTITIES, "config": CONFIG}
    with pytest.raises(ValueError, match="timezone-aware"):
        build_report(matrix, as_of=datetime(2021, 6, 30), **options)
    with pytest.raises(ValueError, match="end at or before as_of"):
        build_report(matrix, as_of=datetime(2020, 2, 1, tzinfo=UTC), **options)
    with pytest.raises(ValueError, match="column order"):
        build_report(matrix, as_of=AS_OF, feature_identities=IDENTITIES[::-1], config=CONFIG)
    with pytest.raises(ValueError, match="configuration"):
        build_report(matrix, as_of=AS_OF, feature_identities=IDENTITIES)
    with pytest.raises(ValueError, match="too short"):
        build_report(
            EmissionMatrix(7, FEATURES, matrix.timestamps[:150], matrix.values[:150], 0),
            as_of=AS_OF,
            **options,
        )


def test_emission_registry_keeps_full_registry_identities() -> None:
    from feature_engineering.registry import FeatureRegistry

    subset = emission_registry(DEFAULT_EMISSION_FEATURES)
    full = FeatureRegistry()
    assert {item.name for item in subset.all()} == set(DEFAULT_EMISSION_FEATURES)
    for name in DEFAULT_EMISSION_FEATURES:
        assert subset.get(name).definition_hash == full.get(name).definition_hash
    with pytest.raises(KeyError):
        emission_registry(("not_a_feature",))


def test_load_emissions_reads_point_in_time_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}

    class Instrument:
        instrument_id = 3

    class MarketData:
        def __init__(self, engine: object) -> None:
            calls["market_engine"] = engine

        def get_instrument(self, symbol: str) -> Instrument:
            calls["symbol"] = symbol
            return Instrument()

    class Features:
        def __init__(self, engine: object) -> None:
            calls["feature_engine"] = engine

        def read_as_of(self, as_of: datetime, *, registry: Any) -> tuple[dict[str, Any], ...]:
            calls["as_of"] = as_of
            calls["registry"] = {item.name for item in registry.all()}
            stamp = datetime(2020, 1, 2, 21, tzinfo=UTC)
            return tuple(
                {
                    "instrument_id": instrument,
                    "feature_name": name,
                    "bar_end_at": stamp,
                    "value": 1.0,
                }
                for instrument in (3, 4)
                for name in DEFAULT_EMISSION_FEATURES
            )

    monkeypatch.setattr(report_module, "MarketDataRepository", MarketData)
    monkeypatch.setattr(report_module, "FeatureRepository", Features)
    engine = object()
    matrix, identities = load_emissions(engine, "SPY", AS_OF, DEFAULT_EMISSION_FEATURES)
    assert calls["symbol"] == "SPY" and calls["as_of"] == AS_OF
    assert calls["market_engine"] is engine and calls["feature_engine"] is engine
    assert calls["registry"] == set(DEFAULT_EMISSION_FEATURES)
    assert matrix.instrument_id == 3 and matrix.values.shape == (1, 2)
    assert tuple(item.name for item in identities) == DEFAULT_EMISSION_FEATURES
    with pytest.raises(ValueError, match="timezone-aware"):
        load_emissions(engine, "SPY", datetime(2021, 1, 1), DEFAULT_EMISSION_FEATURES)


def test_cli_parses_defaults_and_overrides() -> None:
    arguments = build_parser().parse_args(["--symbol", "SPY", "--as-of", "2026-12-04T21:00:00Z"])
    assert arguments.symbol == ["SPY"]
    assert arguments.as_of == datetime(2026, 12, 4, 21, tzinfo=UTC)
    assert arguments.output_dir == DEFAULT_OUTPUT_DIR
    assert arguments.workers == 1
    assert config_from_arguments(arguments) == ReportConfig()
    custom = build_parser().parse_args(
        [
            "--symbol",
            "SPY",
            "QQQ",
            "--as-of",
            "2026-12-04T16:00:00-05:00",
            "--state-counts",
            "1,2,3",
            "--stability-seeds",
            "4,5",
            "--features",
            "a, b",
            "--step",
            "21",
            "--stress-window",
            "gfc:2008-09-01:2009-03-31",
        ]
    )
    config = config_from_arguments(custom)
    assert custom.symbol == ["SPY", "QQQ"]
    assert custom.as_of.utcoffset() == timedelta(hours=-5)
    assert config.state_counts == (1, 2, 3)
    assert config.stability_seeds == (4, 5)
    assert config.feature_names == ("a", "b")
    assert config.step == 21
    assert config.stress_windows == (StressWindow("gfc", date(2008, 9, 1), date(2009, 3, 31)),)


@pytest.mark.parametrize(
    "arguments",
    [
        ["--symbol", "SPY", "--as-of", "2026-12-04T21:00:00"],
        ["--symbol", "SPY", "--as-of", "yesterday"],
        ["--as-of", "2026-12-04T21:00:00Z"],
        ["--symbol", "SPY", "--as-of", "2026-12-04T21:00:00Z", "--workers", "0"],
        ["--symbol", "SPY", "--as-of", "2026-12-04T21:00:00Z", "--state-counts", "1,x"],
        ["--symbol", "SPY", "--as-of", "2026-12-04T21:00:00Z", "--stress-window", "bad"],
        ["--symbol", "SPY", "--as-of", "2026-12-04T21:00:00Z", "--state-counts", "2,3"],
    ],
)
def test_cli_rejects_invalid_arguments_before_touching_the_database(
    arguments: Sequence[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden() -> None:
        raise AssertionError("settings must not load for invalid arguments")

    monkeypatch.setattr(report_module, "load_settings", forbidden)
    with pytest.raises(SystemExit) as error:
        report_module.main(arguments)
    assert error.value.code == 2


def test_parse_stress_window() -> None:
    assert parse_stress_window("x:2020-01-01:2020-01-31") == StressWindow(
        "x", date(2020, 1, 1), date(2020, 1, 31)
    )
    with pytest.raises(ValueError):
        parse_stress_window("x:2020-01-01")
    with pytest.raises(ValueError):
        parse_stress_window("x:2020-13-01:2020-01-31")


def test_cli_runs_each_symbol_read_only_and_disposes_engine(
    report: EvaluationReport,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class Database:
        def sqlalchemy_url(self) -> str:
            return "postgresql+psycopg://test"

    class Settings:
        database = Database()

    class Engine:
        disposed = False

        def dispose(self) -> None:
            self.disposed = True

    engine = Engine()
    created: dict[str, Any] = {}
    seen: list[tuple[str, datetime, ReportConfig, int]] = []

    def create(url: str, **kwargs: Any) -> Engine:
        created.update(url=url, **kwargs)
        return engine

    def run(
        engine_argument: object, symbol: str, as_of: datetime, *, config: ReportConfig, workers: int
    ) -> EvaluationReport:
        assert engine_argument is engine
        seen.append((symbol, as_of, config, workers))
        return report

    monkeypatch.setattr(report_module, "load_settings", lambda: Settings())
    monkeypatch.setattr(report_module, "create_engine", create)
    monkeypatch.setattr(report_module, "run_report", run)
    code = report_module.main(
        [
            "--symbol",
            "SPY",
            "QQQ",
            "--as-of",
            "2026-12-04T21:00:00+00:00",
            "--output-dir",
            str(tmp_path),
            "--workers",
            "3",
        ]
    )
    assert code == 0
    assert engine.disposed
    assert created["connect_args"] == {"options": "-c default_transaction_read_only=on"}
    as_of = datetime(2026, 12, 4, 21, tzinfo=UTC)
    assert [(symbol, stamp, workers) for symbol, stamp, _, workers in seen] == [
        ("SPY", as_of, 3),
        ("QQQ", as_of, 3),
    ]
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [line["symbol"] for line in lines] == ["SPY", "QQQ"]
    assert lines[0]["data_hash"] == report.data_hash
    assert Path(lines[0]["json"]).is_file()


def test_cli_disposes_engine_when_a_report_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    class Database:
        def sqlalchemy_url(self) -> str:
            return "postgresql+psycopg://test"

    class Settings:
        database = Database()

    class Engine:
        disposed = False

        def dispose(self) -> None:
            self.disposed = True

    engine = Engine()

    def fail(*args: object, **kwargs: object) -> EvaluationReport:
        raise RuntimeError("read failed")

    monkeypatch.setattr(report_module, "load_settings", lambda: Settings())
    monkeypatch.setattr(report_module, "create_engine", lambda *args, **kwargs: engine)
    monkeypatch.setattr(report_module, "run_report", fail)
    with pytest.raises(RuntimeError, match="read failed"):
        report_module.main(["--symbol", "SPY", "--as-of", "2026-12-04T21:00:00Z"])
    assert engine.disposed
