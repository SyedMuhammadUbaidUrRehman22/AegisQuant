"""Unit tests for layered Stage 0 configuration."""

from pathlib import Path

import pytest
from pydantic import ValidationError
from sqlalchemy import make_url

from config.settings import (
    MonteCarloSettings,
    PortfolioOptimizationSettings,
    RegimeDetectionSettings,
    RepresentationLearningSettings,
    Settings,
    load_settings,
)
from data_pipeline.universe import STAGE_1_UNIVERSE
from feature_engineering.registry import FeatureRegistry


def test_development_configuration_layers_over_base() -> None:
    """Development settings should inherit base values and override only differences."""

    settings = load_settings("dev", environ={})

    assert settings.app.name == "AegisQuant"
    assert settings.app.environment == "development"
    assert settings.app.log_level == "DEBUG"
    assert settings.database.host == "127.0.0.1"
    assert settings.database.password is None


def test_production_configuration_layers_over_base() -> None:
    """Production settings should select the production environment overrides."""

    settings = load_settings("prod", environ={})

    assert settings.app.environment == "production"
    assert settings.app.log_level == "WARNING"


def test_explicit_environment_values_override_yaml() -> None:
    """Runtime values should override non-secret YAML and inject the database secret."""

    settings = load_settings(
        "dev",
        environ={
            "AEGISQUANT_APP_PORT": "9000",
            "AEGISQUANT_DATABASE_HOST": "database",
            "AEGISQUANT_DATABASE_PASSWORD": "p@ss:word",
            "AEGISQUANT_RAW_DATA_DIR": "var/provider-snapshots",
            "AEGISQUANT_INGESTION_MAX_ATTEMPTS": "4",
        },
    )

    assert settings.app.port == 9000
    assert settings.database.host == "database"
    assert settings.data_pipeline.raw_data_dir == Path("var/provider-snapshots")
    assert settings.data_pipeline.max_attempts == 4
    url = make_url(settings.database.sqlalchemy_url())
    assert url.password == "p@ss:word"
    assert url.query["connect_timeout"] == "5"


def test_database_url_requires_runtime_password() -> None:
    """Database access should fail loudly when no secret was injected."""

    settings = load_settings("dev", environ={})

    with pytest.raises(RuntimeError, match="AEGISQUANT_DATABASE_PASSWORD"):
        settings.database.sqlalchemy_url()


def test_unknown_environment_is_rejected() -> None:
    """Only the two checked-in environment layers should be selectable."""

    with pytest.raises(ValueError, match="either 'dev' or 'prod'"):
        load_settings("staging", environ={})


def test_missing_configuration_directory_fails_loudly(tmp_path: Path) -> None:
    """A missing config file must not silently fall back to hardcoded values."""

    with pytest.raises(FileNotFoundError, match=r"base\.yaml"):
        load_settings("dev", environ={}, config_dir=tmp_path)


def test_regime_detection_defaults_are_loaded_from_base() -> None:
    """Stage 3 settings come from base.yaml and are shared by both environments."""

    regime = load_settings("dev", environ={}).regime_detection

    assert regime == load_settings("prod", environ={}).regime_detection
    assert regime.instruments == ("SPY",)
    assert regime.emission_features[0] == "rolling_annualized_volatility_20d"
    assert (regime.min_states, regime.max_states) == (2, 2)
    assert regime.min_training_sessions == 504
    assert regime.refit_interval_sessions == 63


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"min_states": 4, "max_states": 3}, "min_states must not exceed max_states"),
        ({"min_training_sessions": 3}, "at least twice max_states"),
        ({"instruments": ("SPY", "SPY")}, "nonempty and unique"),
        ({"instruments": ("spy",)}, "uppercase"),
        ({"emission_features": ()}, "at least 1 item"),
        ({"tol": float("nan")}, "finite number"),
        ({"max_states": 9}, "less than or equal to 8"),
        ({"unexpected": 1}, "Extra inputs are not permitted"),
    ],
)
def test_regime_detection_settings_reject_invalid_values(
    override: dict[str, object], message: str
) -> None:
    """Invalid regime settings must fail validation instead of reaching the service."""

    payload = load_settings("dev", environ={}).regime_detection.model_dump() | override

    with pytest.raises(ValidationError, match=message):
        RegimeDetectionSettings.model_validate(payload)


def test_representation_learning_defaults_cover_the_universe_and_stage_2_features() -> None:
    """Stage 4 trains on every universe instrument and all five Stage 2 features by default."""

    settings = load_settings("dev", environ={}).representation_learning

    assert settings == load_settings("prod", environ={}).representation_learning
    assert settings.instruments == tuple(item.canonical_symbol for item in STAGE_1_UNIVERSE)
    assert set(settings.features) == {item.name for item in FeatureRegistry().all()}
    assert settings.sequence_length == 20
    assert settings.checkpoint_dir.parts[0] == "data"
    # About 4,690 usable origins in 2008-2026 after the 60-session warm-up, window and horizon.
    blocks = (
        settings.initial_training_sessions + settings.validation_sessions + settings.test_sessions
    )
    assert (4690 - blocks) // settings.test_sessions + 1 == 11


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"instruments": ("SPY", "SPY")}, "nonempty and unique"),
        ({"instruments": ("spy",)}, "uppercase"),
        ({"features": ()}, "at least 1 item"),
        ({"sequence_length": 1}, "greater than or equal to 2"),
        ({"validation_sessions": 5}, "greater than or equal to 21"),
        ({"seed": 2**32}, "less than or equal to"),
        ({"horizon_sessions": 10}, "Extra inputs are not permitted"),
    ],
)
def test_representation_learning_settings_reject_invalid_values(
    override: dict[str, object], message: str
) -> None:
    """Invalid settings fail validation, and the predeclared horizon cannot be configured."""

    payload = load_settings("dev", environ={}).representation_learning.model_dump() | override

    with pytest.raises(ValidationError, match=message):
        RepresentationLearningSettings.model_validate(payload)


def test_monte_carlo_defaults_cover_the_universe_without_drift() -> None:
    """Stage 5 simulates every universe instrument with zero drift unless told otherwise."""

    settings = load_settings("dev", environ={}).monte_carlo

    assert settings == load_settings("prod", environ={}).monte_carlo
    assert settings.instruments == tuple(item.canonical_symbol for item in STAGE_1_UNIVERSE)
    assert settings.drift_policy == "zero"
    assert (settings.n_paths, settings.n_steps, settings.antithetic) == (10_000, 21, True)
    assert settings.summary_horizons[-1] == settings.n_steps
    assert settings.output_dir == Path("data/scenarios/stage_5")


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"instruments": ("SPY", "SPY")}, "nonempty and unique"),
        ({"instruments": ("spy",)}, "uppercase"),
        ({"lookback_sessions": 20}, "exceed the number of instruments"),
        ({"drift_policy": "optimistic"}, "'historical' or 'zero'"),
        ({"n_paths": 9_999}, "even n_paths"),
        ({"seed": 2**63}, "less than or equal to"),
        ({"summary_horizons": (1, 22)}, "must not exceed n_steps"),
        ({"summary_horizons": (0, 5)}, "positive and strictly increasing"),
        ({"summary_horizons": (5, 1)}, "positive and strictly increasing"),
        ({"quantiles": (0.0, 0.5)}, "strictly between 0 and 1"),
        ({"quantiles": (float("nan"),)}, "strictly between 0 and 1"),
        ({"quantiles": (0.5, 0.1)}, "strictly increasing"),
        ({"output_dir": Path("artifacts/x")}, "under data/"),
        ({"output_dir": Path("data/../x")}, "under data/"),
        ({"output_dir": Path("C:/data/x")}, "under data/"),
        ({"unexpected": 1}, "Extra inputs are not permitted"),
    ],
)
def test_monte_carlo_settings_reject_invalid_values(
    override: dict[str, object], message: str
) -> None:
    """Invalid settings fail validation instead of reaching a simulation."""

    payload = load_settings("dev", environ={}).monte_carlo.model_dump() | override

    with pytest.raises(ValidationError, match=message):
        MonteCarloSettings.model_validate(payload)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"expected_returns": "forecast"}, "'equal_weight', 'historical' or 'zero'"),
        ({"regime_effect": "always"}, "'covariance', 'risk_aversion', 'both' or 'none'"),
        ({"stressed_risk_multiplier": 0.5}, "greater than or equal to 1"),
        ({"risk_aversion": 0}, "greater than 0"),
        ({"risk_aversion": float("nan")}, "finite number"),
        ({"max_weight": 0}, "greater than 0"),
        ({"max_weight": 25}, "less than or equal to 1"),
        ({"cost_per_side": 0.05}, "less than or equal to 0.01"),
        ({"cost_per_side": -0.0005}, "greater than or equal to 0"),
        ({"holding_sessions": 0}, "greater than or equal to 1"),
        ({"lookback_sessions": 252}, "Extra inputs are not permitted"),
    ],
)
def test_portfolio_optimization_settings_reject_invalid_values(
    override: dict[str, object], message: str
) -> None:
    """Invalid settings fail validation, and the lookback cannot differ from Stage 5's."""

    payload = load_settings("dev", environ={}).portfolio_optimization.model_dump() | override

    with pytest.raises(ValidationError, match=message):
        PortfolioOptimizationSettings.model_validate(payload)


def test_weight_limit_must_allow_full_investment() -> None:
    """A limit that cannot reach 100% across the 20 instruments is rejected when loading."""

    payload = load_settings("dev", environ={}).model_dump()
    payload["portfolio_optimization"]["max_weight"] = 0.05
    assert Settings.model_validate(payload).portfolio_optimization.max_weight == 0.05

    payload["portfolio_optimization"]["max_weight"] = 0.049
    with pytest.raises(ValidationError, match="cannot reach 100% with the 20"):
        Settings.model_validate(payload)
