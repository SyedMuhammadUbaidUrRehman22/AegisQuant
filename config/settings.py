"""Load validated settings from layered YAML and explicit environment overrides."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping
from datetime import date
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from sqlalchemy import URL

EnvironmentName = Literal["dev", "prod"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class AppSettings(BaseModel):
    """Settings owned by the Stage 0 health service."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    environment: Literal["development", "production"]
    host: str = Field(min_length=1)
    port: int = Field(ge=1, le=65535)
    log_level: LogLevel


class DatabaseSettings(BaseModel):
    """Database connection settings without any schema assumptions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    host: str = Field(min_length=1)
    port: int = Field(ge=1, le=65535)
    name: str = Field(min_length=1)
    user: str = Field(min_length=1)
    password: SecretStr | None = None
    connect_timeout_seconds: int = Field(ge=1, le=60)

    def sqlalchemy_url(self) -> str:
        """Return a psycopg SQLAlchemy URL, requiring a runtime password."""

        if self.password is None:
            raise RuntimeError("AEGISQUANT_DATABASE_PASSWORD is required for database access")

        url = URL.create(
            drivername="postgresql+psycopg",
            username=self.user,
            password=self.password.get_secret_value(),
            host=self.host,
            port=self.port,
            database=self.name,
            query={"connect_timeout": str(self.connect_timeout_seconds)},
        )
        return url.render_as_string(hide_password=False)


class DataPipelineSettings(BaseModel):
    """Validated settings for the Stage 1 historical ingestion pipeline."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_name: Literal["yahoo_finance"]
    interval_code: Literal["1d"]
    historical_start: date
    raw_data_dir: Path
    request_timeout_seconds: int = Field(ge=1, le=300)
    max_attempts: int = Field(ge=1, le=10)
    backoff_base_seconds: float = Field(gt=0, le=60)
    backoff_cap_seconds: float = Field(gt=0, le=900)
    stale_run_after_seconds: int = Field(ge=60, le=86400)
    price_jump_warning_fraction: float = Field(gt=0)
    repeated_ohlc_warning_sessions: int = Field(ge=2, le=20)
    volume_spike_warning_multiple: float = Field(gt=1)
    volume_window_sessions: int = Field(ge=5, le=252)


class RegimeDetectionSettings(BaseModel):
    """Validated settings for Stage 3 walk-forward regime materialization."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_name: str = Field(min_length=1, max_length=64)
    model_version: int = Field(ge=1)
    instruments: tuple[str, ...] = Field(min_length=1)
    emission_features: tuple[str, ...] = Field(min_length=1)
    min_states: int = Field(ge=1, le=8)
    max_states: int = Field(ge=1, le=8)
    n_restarts: int = Field(ge=1, le=100)
    seed: int = Field(ge=0)
    max_iter: int = Field(ge=1, le=10_000)
    tol: float = Field(gt=0, allow_inf_nan=False)
    min_state_sessions: float = Field(ge=0, allow_inf_nan=False)
    refit_interval_sessions: int = Field(ge=1)
    min_training_sessions: int = Field(ge=2)

    @field_validator("instruments", "emission_features")
    @classmethod
    def _unique_nonempty(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(not value for value in values) or len(set(values)) != len(values):
            raise ValueError("entries must be nonempty and unique")
        return values

    @field_validator("instruments")
    @classmethod
    def _canonical_symbols(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(value != value.upper() for value in values):
            raise ValueError("instrument symbols must be uppercase canonical symbols")
        return values

    @model_validator(mode="after")
    def _consistent_ranges(self) -> RegimeDetectionSettings:
        if self.min_states > self.max_states:
            raise ValueError("min_states must not exceed max_states")
        if self.min_training_sessions < 2 * self.max_states:
            raise ValueError("min_training_sessions must be at least twice max_states")
        return self


class RepresentationLearningSettings(BaseModel):
    """Validated settings for Stage 4 forecasting; the target and horizon are fixed in code."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    instruments: tuple[str, ...] = Field(min_length=1)
    features: tuple[str, ...] = Field(min_length=1)
    sequence_length: int = Field(ge=2, le=252)
    # Blocks must be much longer than the five-session label horizon that purging removes.
    initial_training_sessions: int = Field(ge=252)
    validation_sessions: int = Field(ge=21)
    test_sessions: int = Field(ge=21)
    seed: int = Field(ge=0, le=2**32 - 1)
    checkpoint_dir: Path

    @field_validator("instruments", "features")
    @classmethod
    def _unique_nonempty(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(not value for value in values) or len(set(values)) != len(values):
            raise ValueError("entries must be nonempty and unique")
        return values

    @field_validator("instruments")
    @classmethod
    def _canonical_symbols(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(value != value.upper() for value in values):
            raise ValueError("instrument symbols must be uppercase canonical symbols")
        return values


class MonteCarloSettings(BaseModel):
    """Validated settings for Stage 5 scenario runs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    instruments: tuple[str, ...] = Field(min_length=1)
    lookback_sessions: int = Field(ge=2)
    drift_policy: Literal["historical", "zero"]
    regime_conditioning: bool
    n_paths: int = Field(ge=1, le=1_000_000)
    n_steps: int = Field(ge=1, le=2520)
    antithetic: bool
    seed: int = Field(ge=0, le=2**63 - 1)
    summary_horizons: tuple[int, ...] = Field(min_length=1)
    quantiles: tuple[float, ...] = Field(min_length=1)
    store_paths: bool
    output_dir: Path

    @field_validator("instruments")
    @classmethod
    def _canonical_symbols(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(not value for value in values) or len(set(values)) != len(values):
            raise ValueError("entries must be nonempty and unique")
        if any(value != value.upper() for value in values):
            raise ValueError("instrument symbols must be uppercase canonical symbols")
        return values

    @field_validator("output_dir")
    @classmethod
    def _inside_data(cls, value: Path) -> Path:
        # data/ is git-ignored; path files can exceed a gigabyte.
        if value.parts[:1] != ("data",) or ".." in value.parts:
            raise ValueError("output_dir must be a relative path under data/")
        return value

    @model_validator(mode="after")
    def _consistent_ranges(self) -> MonteCarloSettings:
        # With fewer observations a sample covariance is necessarily singular.
        if self.lookback_sessions <= len(self.instruments):
            raise ValueError("lookback_sessions must exceed the number of instruments")
        if self.antithetic and self.n_paths % 2:
            raise ValueError("antithetic sampling needs an even n_paths")
        horizons, quantiles = self.summary_horizons, self.quantiles
        if tuple(sorted(set(horizons))) != horizons or not 1 <= horizons[0]:
            raise ValueError("summary_horizons must be positive and strictly increasing")
        if horizons[-1] > self.n_steps:
            raise ValueError("summary_horizons must not exceed n_steps")
        if not all(0 < level < 1 for level in quantiles):
            raise ValueError("quantiles must lie strictly between 0 and 1")
        if tuple(sorted(set(quantiles))) != quantiles:
            raise ValueError("quantiles must be strictly increasing")
        return self


class PortfolioOptimizationSettings(BaseModel):
    """Validated settings for Stage 6; instruments and lookback come from ``monte_carlo``."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    expected_returns: Literal["equal_weight", "historical", "zero"]
    regime_effect: Literal["covariance", "risk_aversion", "both", "none"]
    stressed_risk_multiplier: float = Field(ge=1, le=100)
    risk_aversion: float = Field(gt=0, le=1000)
    max_weight: float = Field(gt=0, le=1)
    # Above 1% per side, a percentage was almost certainly typed instead of a decimal.
    cost_per_side: float = Field(ge=0, le=0.01)
    holding_sessions: int = Field(ge=1, le=252)


class InstrumentGroup(BaseModel):
    """Instruments that tend to fall together, and the largest share they may have in total."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    max_weight: float = Field(gt=0, le=1)
    instruments: tuple[str, ...] = Field(min_length=1)


class RiskEngineSettings(BaseModel):
    """Validated limits for Stage 7. A limit is the largest value that is still allowed.

    Instruments and lookback come from ``monte_carlo``, the trading cost from
    ``portfolio_optimization``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    confidence: float = Field(ge=0.9, lt=1)
    # Above 20% in one day, a percentage was almost certainly typed instead of a decimal.
    max_var: float = Field(gt=0, le=0.2)
    max_weight: float = Field(gt=0, le=1)
    groups: dict[str, InstrumentGroup]
    warn_drawdown: float = Field(gt=0, lt=1)
    max_drawdown: float = Field(gt=0, lt=1)
    max_signal_age_sessions: int = Field(ge=0)
    max_missed_refits: int = Field(ge=0)
    volatility_decay: float = Field(gt=0, lt=1)
    volatility_start_sessions: int = Field(ge=1)
    # The only default here: Stage 7's locked evaluation was made without this limit.
    recovery_max_var: float = Field(default=0.0125, gt=0, le=0.2)

    @model_validator(mode="after")
    def _consistent_limits(self) -> RiskEngineSettings:
        if self.warn_drawdown >= self.max_drawdown:
            raise ValueError("warn_drawdown must be below max_drawdown")
        if self.recovery_max_var > self.max_var:
            raise ValueError("recovery_max_var must not be above max_var")
        groups = self.groups.values()
        symbols = [symbol for group in groups for symbol in group.instruments]
        if len(set(symbols)) != len(symbols):
            raise ValueError("an instrument can be in one group only")
        room = sum(min(item.max_weight, self.max_weight * len(item.instruments)) for item in groups)
        if room < 1 - 1e-12:
            raise ValueError(
                f"the weight limits have room for {room:.0%} of a portfolio, so all are vetoed"
            )
        return self


class LiquidationSettings(BaseModel):
    """How an emergency liquidation sells."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    fraction: float = Field(gt=0, le=1)
    max_participation: float = Field(gt=0, le=1)
    max_sessions: int = Field(ge=1, le=63)


class ExecutionEngineSettings(BaseModel):
    """Validated settings for Stage 8: the simulated account, its orders and their costs."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    starting_cash: Decimal = Field(gt=0, max_digits=16, decimal_places=2)
    algorithm: Literal["vwap", "twap", "almgren_chriss"]
    volume_curve: tuple[float, ...] = Field(min_length=1)
    max_participation: float = Field(gt=0, le=1)
    cash_buffer: float = Field(ge=0, le=0.1)
    # Above 1%, a percentage was almost certainly typed instead of a decimal.
    half_spread: float = Field(ge=0, le=0.01)
    temporary_impact: float = Field(ge=0, le=10)
    permanent_impact: float = Field(ge=0, le=10)
    risk_aversion: float = Field(gt=0, le=1)
    liquidity_sessions: int = Field(ge=2, le=252)
    liquidation: LiquidationSettings

    @field_validator("volume_curve")
    @classmethod
    def _curve_is_a_whole_session(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        if min(value) <= 0 or abs(math.fsum(value) - 1) > 1e-9:
            raise ValueError("volume_curve must have positive shares that sum to 1")
        return value


class BacktestingSettings(BaseModel):
    """Validated settings for Stage 9: where a walk-forward run is stored, and its stand-in rule."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    database_name: str = Field(min_length=1)
    recovery_after_sessions: int = Field(ge=1, le=252)
    # At 1 or above, the next price move could put a position over its limit again.
    sell_down_to: float = Field(gt=0, lt=1)


class Settings(BaseModel):
    """Complete validated application settings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    app: AppSettings
    database: DatabaseSettings
    data_pipeline: DataPipelineSettings
    regime_detection: RegimeDetectionSettings
    representation_learning: RepresentationLearningSettings
    monte_carlo: MonteCarloSettings
    portfolio_optimization: PortfolioOptimizationSettings
    risk_engine: RiskEngineSettings
    execution_engine: ExecutionEngineSettings
    backtesting: BacktestingSettings

    @model_validator(mode="after")
    def _backtest_has_its_own_database(self) -> Settings:
        if self.backtesting.database_name == self.database.name:
            raise ValueError(
                f"backtesting.database_name must not be {self.database.name!r}, which holds the "
                "account of the daily commands"
            )
        return self

    @model_validator(mode="after")
    def _weights_can_reach_one(self) -> Settings:
        limit, count = self.portfolio_optimization.max_weight, len(self.monte_carlo.instruments)
        if limit * count < 1 - 1e-12:
            raise ValueError(
                f"portfolio_optimization.max_weight {limit:g} cannot reach 100% with the "
                f"{count} monte_carlo.instruments"
            )
        return self

    @model_validator(mode="after")
    def _risk_limits_fit_the_data(self) -> Settings:
        risk = self.risk_engine
        grouped = {symbol for group in risk.groups.values() for symbol in group.instruments}
        misplaced = grouped.symmetric_difference(self.monte_carlo.instruments)
        if misplaced:
            raise ValueError(
                "risk_engine.groups must hold exactly the monte_carlo.instruments; "
                f"missing or unknown: {sorted(misplaced)}"
            )
        days = self.monte_carlo.lookback_sessions - risk.volatility_start_sessions
        # The VaR is one of the worst past days, see risk_engine/contracts.py.
        if (days + 1) * (1 - risk.confidence) < 1 - 1e-9:
            raise ValueError(f"{days} past days are too few for a VaR at {risk.confidence:g}")
        return self


def _read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML mapping and fail loudly for a missing or invalid configuration."""

    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open(encoding="utf-8") as stream:
        raw: object = yaml.safe_load(stream)

    if not isinstance(raw, dict):
        raise ValueError(f"Configuration file must contain a mapping: {path}")
    return cast(dict[str, Any], raw)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a recursive merge without mutating either input mapping."""

    merged = dict(base)
    for key, value in override.items():
        base_value = merged.get(key)
        if isinstance(base_value, dict) and isinstance(value, dict):
            merged[key] = _deep_merge(cast(dict[str, Any], base_value), cast(dict[str, Any], value))
        else:
            merged[key] = value
    return merged


def _set_nested(payload: dict[str, Any], path: tuple[str, ...], value: object) -> None:
    """Set one validated environment override in a nested settings payload."""

    current = payload
    for key in path[:-1]:
        nested = current.get(key)
        if not isinstance(nested, dict):
            nested = {}
            current[key] = nested
        current = cast(dict[str, Any], nested)
    current[path[-1]] = value


_ENVIRONMENT_OVERRIDES: dict[str, tuple[tuple[str, ...], Callable[[str], object]]] = {
    "AEGISQUANT_APP_HOST": (("app", "host"), str),
    "AEGISQUANT_APP_PORT": (("app", "port"), int),
    "AEGISQUANT_APP_LOG_LEVEL": (("app", "log_level"), str),
    "AEGISQUANT_DATABASE_HOST": (("database", "host"), str),
    "AEGISQUANT_DATABASE_PORT": (("database", "port"), int),
    "AEGISQUANT_DATABASE_NAME": (("database", "name"), str),
    "AEGISQUANT_DATABASE_USER": (("database", "user"), str),
    "AEGISQUANT_DATABASE_PASSWORD": (("database", "password"), str),
    "AEGISQUANT_DATABASE_CONNECT_TIMEOUT_SECONDS": (
        ("database", "connect_timeout_seconds"),
        int,
    ),
    "AEGISQUANT_RAW_DATA_DIR": (("data_pipeline", "raw_data_dir"), Path),
    "AEGISQUANT_INGESTION_REQUEST_TIMEOUT_SECONDS": (
        ("data_pipeline", "request_timeout_seconds"),
        int,
    ),
    "AEGISQUANT_INGESTION_MAX_ATTEMPTS": (("data_pipeline", "max_attempts"), int),
}


def load_settings(
    environment: str | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    config_dir: Path | None = None,
) -> Settings:
    """Load base settings, apply one environment file, then explicit environment values."""

    environment_values = os.environ if environ is None else environ
    selected = environment or environment_values.get("AEGISQUANT_ENV", "dev")
    if selected not in {"dev", "prod"}:
        raise ValueError("AEGISQUANT_ENV must be either 'dev' or 'prod'")

    resolved_config_dir = config_dir or Path(__file__).resolve().parent
    payload = _deep_merge(
        _read_yaml(resolved_config_dir / "base.yaml"),
        _read_yaml(resolved_config_dir / f"{selected}.yaml"),
    )

    for variable, (path, converter) in _ENVIRONMENT_OVERRIDES.items():
        raw_value = environment_values.get(variable)
        if raw_value is not None:
            _set_nested(payload, path, converter(raw_value))

    return Settings.model_validate(payload)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return process-wide immutable settings loaded once at service startup."""

    return load_settings()
